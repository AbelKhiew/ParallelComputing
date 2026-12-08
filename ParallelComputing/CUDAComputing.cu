// Conjugate Gradient Method - CUDA version
// Compile: nvcc -std=c++17 -O2 -arch=sm_60 CUDAComputing.cu -o cg_cuda
// (use sm_60 or higher because atomicAdd(double) is needed)

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>
#include <cuda_runtime.h>

constexpr int datasetSizes[] = {6, 12, 64, 128, 256, 512, 1024, 2048, 4096, 8196};
constexpr int variantsPerSize = 10;
constexpr int datasetCount = static_cast<int>(sizeof(datasetSizes) / sizeof(datasetSizes[0]))
    * variantsPerSize;

// Keep this dataset mapping identical in the sequential and MPI programs.
// Each variant changes the diagonal, preserving symmetry and positive definiteness.
int matrixSizeFor(int datasetId) {
    return datasetSizes[(datasetId - 1) / variantsPerSize];
}

double diagonalFor(int datasetId) {
    return 4.0 + ((datasetId - 1) % variantsPerSize) / 128.0;
}

bool parseDatasetId(std::string_view text, int& id) {
    const auto result = std::from_chars(text.data(), text.data() + text.size(), id);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size()
        && id >= 1 && id <= datasetCount;
}

using Vector = std::vector<double>;

constexpr int BLOCK = 256;  // threads per block (must be a power of 2)

// Stop the program if any CUDA call fails.
#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                           \
            std::cerr << "CUDA error: " << cudaGetErrorString(err)          \
                      << " (line " << __LINE__ << ")\n";                    \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

// ---------------------------------------------------------------- kernels

// y = A * x : one block per matrix row, threads share the dot product.
__global__ void matVecKernel(const double* A, const double* x, double* y, int n) {
    __shared__ double cache[BLOCK];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    double sum = 0.0;
    for (int j = tid; j < n; j += blockDim.x) {
        sum += A[(std::size_t)row * n + j] * x[j];
    }
    cache[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {  // reduction in shared memory
        if (tid < s) cache[tid] += cache[tid + s];
        __syncthreads();
    }
    if (tid == 0) y[row] = cache[0];
}

// result += a . b : each block reduces its part, then adds to the global result.
__global__ void dotKernel(const double* a, const double* b, double* result, int n) {
    __shared__ double cache[BLOCK];
    const int tid = threadIdx.x;

    double sum = 0.0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        sum += a[i] * b[i];
    }
    cache[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) cache[tid] += cache[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(result, cache[0]);
}

// y = y + alpha * x   (used for x += alpha*p and r -= alpha*Ap)
__global__ void axpyKernel(double alpha, const double* x, double* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += alpha * x[i];
}

// p = r + beta * p
__global__ void updateDirectionKernel(const double* r, double* p, double beta, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = r[i] + beta * p[i];
}

// ---------------------------------------------------------- host helpers

int blocksFor(int n) { return (n + BLOCK - 1) / BLOCK; }

// Dot product on GPU, the scalar result is returned to the host.
double gpuDot(const double* d_a, const double* d_b, double* d_tmp, int n) {
    double result = 0.0;
    CUDA_CHECK(cudaMemset(d_tmp, 0, sizeof(double)));
    dotKernel << <blocksFor(n), BLOCK >> > (d_a, d_b, d_tmp, n);
    CUDA_CHECK(cudaMemcpy(&result, d_tmp, sizeof(double), cudaMemcpyDeviceToHost));
    return result;
}

// Flattened (row-major) symmetric positive definite matrix.
Vector makeMatrix(std::size_t n, double diagonal) {
    Vector A(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        A[i * n + i] = diagonal;
        if (i + 1 < n) {
            A[i * n + i + 1] = -1.0;
            A[(i + 1) * n + i] = -1.0;
        }
    }
    return A;
}

// Host matrix-vector multiply (only used for b and the final check).
Vector multiplyHost(const Vector& A, const Vector& x) {
    const std::size_t n = x.size();
    Vector y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            y[i] += A[i * n + j] * x[j];
    return y;
}

double dotHost(const Vector& a, const Vector& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}

// ------------------------------------------------------ CG on the GPU

// d_A, d_b and d_x are already on the device.
bool conjugateGradient(const double* d_A, const double* d_b, double* d_x, int n,
    double tolerance, int maxIterations, int& iterations) {
    const std::size_t bytes = n * sizeof(double);
    double* d_r, * d_p, * d_Ap, * d_tmp;
    CUDA_CHECK(cudaMalloc(&d_r, bytes));
    CUDA_CHECK(cudaMalloc(&d_p, bytes));
    CUDA_CHECK(cudaMalloc(&d_Ap, bytes));
    CUDA_CHECK(cudaMalloc(&d_tmp, sizeof(double)));

    // r = b - A*x
    matVecKernel << <n, BLOCK >> > (d_A, d_x, d_Ap, n);
    CUDA_CHECK(cudaMemcpy(d_r, d_b, bytes, cudaMemcpyDeviceToDevice));
    axpyKernel << <blocksFor(n), BLOCK >> > (-1.0, d_Ap, d_r, n);
    CUDA_CHECK(cudaMemcpy(d_p, d_r, bytes, cudaMemcpyDeviceToDevice));  // p = r

    double rr = gpuDot(d_r, d_r, d_tmp, n);
    const double toleranceSquared = tolerance * tolerance;
    bool failed = false;
    iterations = 0;

    while (iterations < maxIterations && rr > toleranceSquared) {
        matVecKernel << <n, BLOCK >> > (d_A, d_p, d_Ap, n);   // Ap = A * p
        const double pAp = gpuDot(d_p, d_Ap, d_tmp, n);

        if (!(pAp > 0.0) || !std::isfinite(pAp)) { failed = true; break; }

        const double alpha = rr / pAp;
        axpyKernel << <blocksFor(n), BLOCK >> > (alpha, d_p, d_x, n);    // x += alpha*p
        axpyKernel << <blocksFor(n), BLOCK >> > (-alpha, d_Ap, d_r, n);  // r -= alpha*Ap
        ++iterations;

        const double nextRR = gpuDot(d_r, d_r, d_tmp, n);
        if (!std::isfinite(nextRR)) { failed = true; break; }
        if (nextRR <= toleranceSquared) { rr = nextRR; break; }

        const double beta = nextRR / rr;
        updateDirectionKernel << <blocksFor(n), BLOCK >> > (d_r, d_p, beta, n);
        rr = nextRR;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_r); cudaFree(d_p); cudaFree(d_Ap); cudaFree(d_tmp);
    return !failed && rr <= toleranceSquared;
}

int runDataset(int datasetId) {
    constexpr double tolerance = 1e-10;
    constexpr int maxIterations = 100;
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;

    const int n = matrixSizeFor(datasetId);
    const Vector A = makeMatrix(n, diagonalFor(datasetId));
    const Vector expected(n, 1.0);
    const Vector b = multiplyHost(A, expected);
    Vector x(n, 0.0);
    const std::size_t matrixBytes = A.size() * sizeof(double);
    const std::size_t vectorBytes = x.size() * sizeof(double);

    double *d_A, *d_b, *d_x;
    CUDA_CHECK(cudaMalloc(&d_A, matrixBytes));
    CUDA_CHECK(cudaMalloc(&d_b, vectorBytes));
    CUDA_CHECK(cudaMalloc(&d_x, vectorBytes));

    const auto start = Clock::now();
    CUDA_CHECK(cudaMemcpy(d_A, A.data(), matrixBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), vectorBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), vectorBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto solveStart = Clock::now();
    int iterations = 0;
    const bool converged = conjugateGradient(d_A, d_b, d_x, n, tolerance, maxIterations, iterations);
    const auto solveEnd = Clock::now();
    CUDA_CHECK(cudaMemcpy(x.data(), d_x, vectorBytes, cudaMemcpyDeviceToHost));
    const auto end = Clock::now();

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_x));

    Vector residual = multiplyHost(A, x);
    double maxError = 0.0;
    for (int i = 0; i < n; ++i) {
        residual[i] = b[i] - residual[i];
        maxError = std::max(maxError, std::abs(x[i] - expected[i]));
    }

    const double residualNorm = std::sqrt(dotHost(residual, residual));
    const bool passed = converged && residualNorm <= tolerance && maxError <= tolerance;
    std::cout << std::defaultfloat << std::setprecision(8)
              << "Dataset " << datasetId << " | " << n << " x " << n
              << " | Matrix bytes: " << matrixBytes
              << " | Solve: " << Milliseconds(solveEnd - solveStart).count() << " ms"
              << " | Solve and transfers: " << Milliseconds(end - start).count() << " ms"
              << " | Iterations: " << iterations << " | Residual: " << residualNorm
              << " | Max error: " << maxError << " | " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}

int main(int argc, char** argv) {
    const std::string_view option = argc > 1 ? argv[1] : "--suite";
    int first = 1, last = datasetCount;
    if (argc == 3 && option == "--dataset" && parseDatasetId(argv[2], first)) {
        last = first;
    } else if (argc != 1 && (argc != 2 || option != "--suite")) {
        std::cerr << "Usage: cg_cuda [--suite | --dataset 1..100]\n";
        return 1;
    }

    int device = 0;
    cudaDeviceProp properties;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    CUDA_CHECK(cudaFree(0)); // Initialise the CUDA runtime outside the timer.
    std::cout << "CUDA Conjugate Gradient | GPU: " << properties.name
              << " | Threads per block: " << BLOCK << '\n';

    int status = 0;
    for (int id = first; id <= last; ++id) {
        status |= runDataset(id);
    }
    return status;
}
