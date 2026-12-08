#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <new>
#include <vector>
#include <cuda_runtime.h>

using Vector = std::vector<double>;

// test settings
constexpr double TOLERANCE = 1e-10;
constexpr int MAX_ITERATIONS = 100;
constexpr int NUM_SIZES = 100;     // number of different matrix sizes
constexpr int MIN_N = 10;          // smallest matrix: 10x10 = 800 bytes
constexpr int MAX_N_CAP = 12000;   // largest matrix: 12000x12000 ~ 1.1 GB
constexpr int REPEATS = 5;         // runs per setting, time is averaged
const int BLOCK_SIZES[] = { 64, 128, 256, 512, 1024 };  // threads per block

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
// Shared memory size is given at launch time: block * sizeof(double).

// y = A * x : one block per matrix row, threads share the dot product.
__global__ void matVecKernel(const double* A, const double* x, double* y, int n) {
    extern __shared__ double cache[];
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
    extern __shared__ double cache[];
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

int blocksFor(int n, int block) { return (n + block - 1) / block; }

// Dot product on GPU, the scalar result is returned to the host.
double gpuDot(const double* d_a, const double* d_b, double* d_tmp, int n, int block) {
    double result = 0.0;
    CUDA_CHECK(cudaMemset(d_tmp, 0, sizeof(double)));
    dotKernel << <blocksFor(n, block), block, block * sizeof(double) >> > (d_a, d_b, d_tmp, n);
    CUDA_CHECK(cudaMemcpy(&result, d_tmp, sizeof(double), cudaMemcpyDeviceToHost));
    return result;
}

// Flattened (row-major) symmetric positive definite matrix.
Vector makeMatrix(std::size_t n) {
    Vector A(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        A[i * n + i] = 4.0;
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

// n matrix sizes, spaced geometrically from minN to maxN (each one different).
std::vector<int> makeSizes(int count, int minN, int maxN) {
    std::vector<int> sizes;
    const double ratio = std::pow((double)maxN / minN, 1.0 / (count - 1));
    int prev = 0;
    for (int i = 0; i < count; ++i) {
        int n = (int)std::round(minN * std::pow(ratio, i));
        n = std::max(n, prev + 1);
        if (n > maxN) break;
        sizes.push_back(n);
        prev = n;
    }
    return sizes;
}

// Time between two time points, in milliseconds.
double elapsedMs(std::chrono::steady_clock::time_point a,
    std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// ------------------------------------------------------ CG on the GPU

// d_A, d_b and d_x are already on the device.
bool conjugateGradient(const double* d_A, const double* d_b, double* d_x, int n, int block,
    double tolerance, int maxIterations, int& iterations) {
    const std::size_t bytes = n * sizeof(double);
    const std::size_t shared = block * sizeof(double);
    double* d_r, * d_p, * d_Ap, * d_tmp;
    CUDA_CHECK(cudaMalloc(&d_r, bytes));
    CUDA_CHECK(cudaMalloc(&d_p, bytes));
    CUDA_CHECK(cudaMalloc(&d_Ap, bytes));
    CUDA_CHECK(cudaMalloc(&d_tmp, sizeof(double)));

    // r = b - A*x
    matVecKernel << <n, block, shared >> > (d_A, d_x, d_Ap, n);
    CUDA_CHECK(cudaMemcpy(d_r, d_b, bytes, cudaMemcpyDeviceToDevice));
    axpyKernel << <blocksFor(n, block), block >> > (-1.0, d_Ap, d_r, n);
    CUDA_CHECK(cudaMemcpy(d_p, d_r, bytes, cudaMemcpyDeviceToDevice));  // p = r

    double rr = gpuDot(d_r, d_r, d_tmp, n, block);
    const double toleranceSquared = tolerance * tolerance;
    bool failed = false;
    iterations = 0;

    while (iterations < maxIterations && rr > toleranceSquared) {
        matVecKernel << <n, block, shared >> > (d_A, d_p, d_Ap, n);   // Ap = A * p
        const double pAp = gpuDot(d_p, d_Ap, d_tmp, n, block);

        if (!(pAp > 0.0) || !std::isfinite(pAp)) { failed = true; break; }

        const double alpha = rr / pAp;
        axpyKernel << <blocksFor(n, block), block >> > (alpha, d_p, d_x, n);    // x += alpha*p
        axpyKernel << <blocksFor(n, block), block >> > (-alpha, d_Ap, d_r, n);  // r -= alpha*Ap
        ++iterations;

        const double nextRR = gpuDot(d_r, d_r, d_tmp, n, block);
        if (!std::isfinite(nextRR)) { failed = true; break; }
        if (nextRR <= toleranceSquared) { rr = nextRR; break; }

        const double beta = nextRR / rr;
        updateDirectionKernel << <blocksFor(n, block), block >> > (d_r, d_p, beta, n);
        rr = nextRR;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_r); cudaFree(d_p); cudaFree(d_Ap); cudaFree(d_tmp);
    return !failed && rr <= toleranceSquared;
}

// ------------------------------------------------------ one test setting

struct Result {
    double avgMs;      // total = host->device + solve + device->host
    double h2dMs;      // host -> device copy of A, b and x
    double solveMs;    // CG solver on the GPU
    double d2hMs;      // device -> host copy of x
    int iterations;
    bool converged;
    double maxError;
    double residualNorm;
};

// Runs CG `repeats` times for one (n, block) setting and averages the time.
// Total time includes host->device copy, solver and device->host copy.
// The three parts are also timed separately.
Result runTest(const Vector& A, const Vector& b, int n, int block, int repeats,
    double* d_A, double* d_b, double* d_x) {
    Vector x;
    int iterations = 0;
    bool converged = false;
    double totalMs = 0.0, h2dMs = 0.0, solveMs = 0.0, d2hMs = 0.0;

    for (int r = 0; r < repeats; ++r) {
        x.assign(n, 0.0);  // initial guess x = 0

        const auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpy(d_A, A.data(), A.size() * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, b.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, x.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        const auto t1 = std::chrono::steady_clock::now();

        converged = conjugateGradient(d_A, d_b, d_x, n, block, TOLERANCE, MAX_ITERATIONS, iterations);
        const auto t2 = std::chrono::steady_clock::now();

        CUDA_CHECK(cudaMemcpy(x.data(), d_x, n * sizeof(double), cudaMemcpyDeviceToHost));
        const auto t3 = std::chrono::steady_clock::now();

        h2dMs += elapsedMs(t0, t1);
        solveMs += elapsedMs(t1, t2);
        d2hMs += elapsedMs(t2, t3);
        totalMs += elapsedMs(t0, t3);
    }

    // Check the solution of the last run (same check as the sequential version).
    Vector residual = multiplyHost(A, x);
    double maxError = 0.0;
    for (int i = 0; i < n; ++i) {
        residual[i] = b[i] - residual[i];
        maxError = std::max(maxError, std::abs(x[i] - 1.0));  // known answer is all 1
    }

    return { totalMs / repeats, h2dMs / repeats, solveMs / repeats, d2hMs / repeats,
             iterations, converged, maxError,
             std::sqrt(dotHost(residual, residual)) };
}

int main() {
    CUDA_CHECK(cudaFree(0));  // warm-up: create the CUDA context before timing

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // Limit the largest matrix so that it fits in the GPU memory.
    std::size_t freeBytes = 0, totalBytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
    const int maxByGpu = (int)std::sqrt(0.7 * freeBytes / sizeof(double));
    const int maxN = std::min(MAX_N_CAP, maxByGpu);
    const std::vector<int> sizes = makeSizes(NUM_SIZES, MIN_N, maxN);

    std::cout << "Technology = CUDA\n";
    std::cout << "GPU = " << prop.name << '\n';
    std::cout << "Tolerance = " << TOLERANCE << '\n';
    std::cout << "Matrix sizes tested = " << sizes.size() << " (n = " << sizes.front()
        << " to " << sizes.back() << ")\n";
    std::cout << "Repeats per setting = " << REPEATS << "\n\n";

    std::ofstream csv("cg_cuda_results.csv");
    csv << "n,matrix_bytes,threads_per_block,avg_ms,h2d_ms,solve_ms,d2h_ms,iterations,converged,max_error,residual_norm\n";
    csv << std::scientific << std::setprecision(6);

    std::cout << std::left << std::setw(8) << "n" << std::setw(14) << "Matrix (MB)"
        << std::setw(10) << "Threads" << std::setw(14) << "Time (ms)"
        << std::setw(8) << "Iter" << std::setw(11) << "Converged"
        << "Max error\n";

    // Untimed warm-up runs so the first real test is not slower than the others.
    {
        const Vector A = makeMatrix(64);
        const Vector b = multiplyHost(A, Vector(64, 1.0));
        double* d_A, * d_b, * d_x;
        CUDA_CHECK(cudaMalloc(&d_A, A.size() * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_b, 64 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_x, 64 * sizeof(double)));
        for (int block : BLOCK_SIZES) runTest(A, b, 64, block, 1, d_A, d_b, d_x);
        cudaFree(d_A); cudaFree(d_b); cudaFree(d_x);
    }

    for (int n : sizes) {
        Vector A, b;
        try {
            A = makeMatrix(n);
            b = multiplyHost(A, Vector(n, 1.0));  // b = A * [1, 1, ..., 1]
        }
        catch (const std::bad_alloc&) {
            std::cerr << "Not enough host memory for n = " << n << ", stopping.\n";
            break;
        }

        double* d_A, * d_b, * d_x;
        CUDA_CHECK(cudaMalloc(&d_A, A.size() * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(double)));

        const double matrixBytes = (double)n * n * sizeof(double);

        for (int block : BLOCK_SIZES) {
            const Result res = runTest(A, b, n, block, REPEATS, d_A, d_b, d_x);

            std::cout << std::left << std::fixed << std::setprecision(4)
                << std::setw(8) << n
                << std::setw(14) << matrixBytes / (1024.0 * 1024.0)
                << std::setw(10) << block
                << std::setw(14) << res.avgMs
                << std::setw(8) << res.iterations
                << std::setw(11) << (res.converged ? "Yes" : "No")
                << std::scientific << std::setprecision(3) << res.maxError << '\n';

            csv << n << ',' << (long long)matrixBytes << ',' << block << ','
                << res.avgMs << ',' << res.h2dMs << ',' << res.solveMs << ',' << res.d2hMs << ','
                << res.iterations << ','
                << (res.converged ? "Yes" : "No") << ','
                << res.maxError << ',' << res.residualNorm << '\n';
        }

        cudaFree(d_A); cudaFree(d_b); cudaFree(d_x);
    }

    std::cout << "\nResults saved to cg_cuda_results.csv\n";
    return 0;
}
