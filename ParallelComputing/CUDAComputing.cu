// Build for the RTX 4050 Laptop GPU: nvcc -std=c++17 -O2 -arch=sm_89 CUDAComputing.cu -o cg_cuda
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <new>
#include <vector>
#include <cuda_runtime.h>

using Vector = std::vector<double>;

// test settings
constexpr double TOLERANCE = 1e-10;
constexpr int MAX_ITERATIONS = 100;
constexpr int REPEATS = 5;
const int BLOCK_SIZES[] = { 64, 128, 256, 512, 1024 };

constexpr int datasetSizes[] = {6, 12, 64, 128, 256, 512, 1024, 2048, 4096, 8192};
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

// kernels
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

// host helpers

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
Vector makeMatrix(std::size_t n, double diag) {
    Vector A(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        A[i * n + i] = diag;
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

// Time between two time points, in milliseconds.
double elapsedMs(std::chrono::steady_clock::time_point a,
    std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// CG on the GPU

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

struct Benchmark {
    double totalMs = 0.0;
    double uploadMs = 0.0;
    double solveMs = 0.0;
    double downloadMs = 0.0;
    int iterations = 0;
    bool converged = true;
    bool passed = true;
    double maxError = 0.0;
    double residualNorm = 0.0;
};

Benchmark runBenchmark(const Vector& A, const Vector& b, int n, int block, int trials,
    double* d_A, double* d_b, double* d_x) {
    Benchmark result;
    Vector x(n);
    const std::size_t bytes = x.size() * sizeof(double);
    for (int trial = 0; trial < trials; ++trial) {
        std::fill(x.begin(), x.end(), 0.0);
        const auto start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpy(d_A, A.data(), A.size() * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto solveStart = std::chrono::steady_clock::now();
        int iterations = 0;
        const bool converged = conjugateGradient(
            d_A, d_b, d_x, n, block, TOLERANCE, MAX_ITERATIONS, iterations);
        const auto solveEnd = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpy(x.data(), d_x, bytes, cudaMemcpyDeviceToHost));
        const auto end = std::chrono::steady_clock::now();

        result.totalMs += elapsedMs(start, end);
        result.uploadMs += elapsedMs(start, solveStart);
        result.solveMs += elapsedMs(solveStart, solveEnd);
        result.downloadMs += elapsedMs(solveEnd, end);
        result.iterations = std::max(result.iterations, iterations);

        // Check every trial outside the timer against the known all-ones solution.
        Vector residual = multiplyHost(A, x);
        double maxError = 0.0;
        for (int i = 0; i < n; ++i) {
            residual[i] = b[i] - residual[i];
            maxError = std::max(maxError, std::abs(x[i] - 1.0));
        }
        const double norm = std::sqrt(dotHost(residual, residual));
        result.converged = result.converged && converged;
        result.passed = result.passed && converged && norm <= TOLERANCE && maxError <= TOLERANCE;
        result.residualNorm = std::max(result.residualNorm, norm);
        result.maxError = std::max(result.maxError, maxError);
    }
    result.totalMs /= trials;
    result.uploadMs /= trials;
    result.solveMs /= trials;
    result.downloadMs /= trials;
    return result;
}

int main(int argc, char** argv) {
    int first = 1, last = datasetCount;
    int trials = 1;
    bool sweep = false, datasetSelected = false, trialsSelected = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (!sweep && option == "--sweep") {
            sweep = true;
        } else if (!datasetSelected && option == "--suite") {
            datasetSelected = true;
        } else if (!datasetSelected && option == "--dataset" && i + 1 < argc && parseDatasetId(argv[i + 1], first)) {
            last = first;
            ++i;
            datasetSelected = true;
        } else if (!trialsSelected && option == "--trials" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), trials);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()
                || trials < 1 || trials > 100) {
                std::cerr << "Trials must be a whole number from 1 to 100.\n";
                return 1;
            }
            trialsSelected = true;
        } else {
            std::cerr << "Usage: cg_cuda [--suite | --dataset 1..100] [--sweep] [--trials 1..100]\n";
            return 1;
        }
    }
    if (sweep && !trialsSelected) {
        trials = REPEATS;
    }

    int device = 0;
    cudaDeviceProp properties;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    CUDA_CHECK(cudaFree(0));

    const int defaultBlock = 256;
    std::vector<int> blocks;
    if (sweep) {
        for (int block : BLOCK_SIZES) {
            if (block <= properties.maxThreadsPerBlock && block <= properties.maxThreadsDim[0]) {
                blocks.push_back(block);
            } else {
                std::cerr << "Skipping unsupported block size " << block << '\n';
            }
        }
    } else if (defaultBlock <= properties.maxThreadsPerBlock && defaultBlock <= properties.maxThreadsDim[0]) {
        blocks.push_back(defaultBlock);
    }
    if (blocks.empty()) {
        std::cerr << "This device does not support the requested block sizes.\n";
        return 1;
    }

    std::ofstream csv;
    if (sweep) {
        csv.open("cg_cuda_results.csv");
        if (!csv) {
            std::cerr << "Cannot open cg_cuda_results.csv.\n";
            return 1;
        }
        csv << "n,variant,diagonal,matrix_bytes,threads_per_block,avg_ms,h2d_ms,solve_ms,d2h_ms,"
               "iterations,converged,max_error,residual_norm,dataset_id,passed\n";
        csv << std::setprecision(12);
    }
    std::cout << "CUDA Conjugate Gradient | GPU: " << properties.name
              << " | Trials per setting: " << trials << '\n';

    int status = 0;
    for (int id = first; id <= last; ++id) {
        const int n = matrixSizeFor(id);
        const double diagonal = diagonalFor(id);
        const Vector A = makeMatrix(n, diagonal);
        const Vector b = multiplyHost(A, Vector(n, 1.0));
        const std::size_t matrixBytes = A.size() * sizeof(double);
        const std::size_t vectorBytes = b.size() * sizeof(double);
        double *d_A, *d_b, *d_x;
        CUDA_CHECK(cudaMalloc(&d_A, matrixBytes));
        CUDA_CHECK(cudaMalloc(&d_b, vectorBytes));
        CUDA_CHECK(cudaMalloc(&d_x, vectorBytes));

        for (int block : blocks) {
            const Benchmark result = runBenchmark(A, b, n, block, trials, d_A, d_b, d_x);
            const char* verdict = result.passed ? "PASS" : "FAIL";
            status |= result.passed ? 0 : 1;
            std::cout << std::defaultfloat << std::setprecision(8)
                      << "Dataset " << id << " | " << n << " x " << n
                      << " | Matrix bytes: " << matrixBytes
                      << " | Block: " << block << " | Solve: " << result.solveMs << " ms"
                      << " | Solve and transfers: " << result.totalMs << " ms"
                      << " | Iterations: " << result.iterations << " | Residual: " << result.residualNorm
                      << " | Max error: " << result.maxError << " | " << verdict << '\n';
            if (sweep) {
                const int variant = (id - 1) % variantsPerSize + 1;
                csv << n << ',' << variant << ',' << diagonal << ',' << matrixBytes << ',' << block << ','
                    << result.totalMs << ',' << result.uploadMs << ',' << result.solveMs << ','
                    << result.downloadMs << ',' << result.iterations << ','
                    << (result.converged ? "Yes" : "No") << ',' << result.maxError << ','
                    << result.residualNorm << ',' << id << ',' << verdict << '\n';
            }
        }
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_x));
    }

    if (sweep) {
        csv.close();
        if (!csv) {
            std::cerr << "Could not write cg_cuda_results.csv.\n";
            return 1;
        }
        std::cout << "Results saved to cg_cuda_results.csv\n";
    }
    return status;
}
