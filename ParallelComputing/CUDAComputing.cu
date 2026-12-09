// External Matrix Market benchmark. The Python runner passes one CGR1 input file.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>

using Vector = std::vector<double>;
struct Matrix {
    std::vector<int> offsets, columns;
    Vector values, rhs;
};

template<class T>
void read(std::ifstream& input, std::vector<T>& values, int count) {
    values.resize(count);
    if (!input.read(reinterpret_cast<char*>(values.data()), sizeof(T) * values.size()))
        throw std::runtime_error("Incomplete benchmark input");
}

Matrix load(const char* name) {
    std::ifstream file(name, std::ios::binary);
    std::vector<int> dimensions;
    read(file, dimensions, 3);
    if (dimensions[0] != 0x31524743 || dimensions[1] <= 0 ||
        dimensions[1] == std::numeric_limits<int>::max() || dimensions[2] <= 0)
        throw std::runtime_error("Invalid CGR1 input");
    Matrix matrix;
    const int n = dimensions[1], nnz = dimensions[2];
    read(file, matrix.offsets, n + 1);
    read(file, matrix.columns, nnz);
    read(file, matrix.values, nnz);
    read(file, matrix.rhs, n);
    if (matrix.offsets.front() != 0 || matrix.offsets.back() != nnz ||
        !std::is_sorted(matrix.offsets.begin(), matrix.offsets.end()) ||
        std::any_of(matrix.columns.begin(), matrix.columns.end(), [n](int j) { return j < 0 || j >= n; }) ||
        file.peek() != std::ifstream::traits_type::eof())
        throw std::runtime_error("Invalid CSR structure");
    return matrix;
}

void multiply(const Matrix& a, const Vector& x, Vector& y) {
    const int n = static_cast<int>(y.size());
    for (int i = 0; i < n; ++i) {
        double sum = 0;
        for (int j = a.offsets[i]; j < a.offsets[i + 1]; ++j)
            sum += a.values[j] * x[a.columns[j]];
        y[i] = sum;
    }
}

double dot(const Vector& x, const Vector& y) {
    double sum = 0;
    const int n = static_cast<int>(x.size());
    for (int i = 0; i < n; ++i) sum += x[i] * y[i];
    return sum;
}


void cuda_check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
__global__ void matVecKernel(const int* offsets, const int* columns, const double* values, const double* x, double* y) {
    extern __shared__ double cache[];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    double sum = 0.0;
    for (int j = offsets[row] + tid; j < offsets[row + 1]; j += blockDim.x) {
        sum += values[j] * x[columns[j]];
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

int blocksFor(int n, int block) { return (n - 1) / block + 1; }

// Dot product on GPU, the scalar result is returned to the host.
double gpuDot(const double* d_a, const double* d_b, double* d_tmp, int n, int block) {
    double result = 0.0;
    cuda_check(cudaMemset(d_tmp, 0, sizeof(double)));
    dotKernel<<<blocksFor(n, block), block, block * sizeof(double)>>> (d_a, d_b, d_tmp, n);
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemcpy(&result, d_tmp, sizeof(double), cudaMemcpyDeviceToHost));
    return result;
}

template<class V> auto ptr(V& values) { return thrust::raw_pointer_cast(values.data()); }
struct Gpu {
    thrust::device_vector<int> offsets, columns;
    thrust::device_vector<double> values, b, x, r, p, ap, reduction;
    explicit Gpu(const Matrix& a)
        : offsets(a.offsets.begin(), a.offsets.end()), columns(a.columns.begin(), a.columns.end()),
          values(a.values.begin(), a.values.end()), b(a.rhs.begin(), a.rhs.end()),
          x(b.size()), r(b), p(b), ap(b.size()), reduction(1) {}
    int solve(int block) {
        const int n = static_cast<int>(b.size());
        double rr = gpuDot(ptr(r), ptr(r), ptr(reduction), n, block);
        const double stop = rr * 1e-18;
        int iteration = 0;
        for (; iteration < 10000 && rr > stop; ++iteration) {
            matVecKernel<<<n, block, block * sizeof(double)>>>(ptr(offsets), ptr(columns), ptr(values), ptr(p), ptr(ap));
            cuda_check(cudaGetLastError());
            const double denominator = gpuDot(ptr(p), ptr(ap), ptr(reduction), n, block);
            if (!(denominator > 0) || !std::isfinite(denominator)) break;
            axpyKernel<<<blocksFor(n, block), block>>>(rr / denominator, ptr(p), ptr(x), n);
            axpyKernel<<<blocksFor(n, block), block>>>(-rr / denominator, ptr(ap), ptr(r), n);
            const double next = gpuDot(ptr(r), ptr(r), ptr(reduction), n, block);
            if (!std::isfinite(next) || next <= stop) { ++iteration; break; }
            updateDirectionKernel<<<blocksFor(n, block), block>>>(ptr(r), ptr(p), next / rr, n);
            rr = next;
        }
        cuda_check(cudaDeviceSynchronize());
        return iteration;
    }
};

int main(int argc, char** argv) {
    int rank = 0;
    try {
        if (argc < 2 || argc > 3) throw std::runtime_error("Usage: program input.cgr [configuration]");
        Matrix a;
        if (rank == 0) a = load(argv[1]);
        int n = static_cast<int>(a.rhs.size());
        Vector x(n);
        const int block = argc == 3 ? std::stoi(argv[2]) : 256;
        int device;
        cudaDeviceProp properties{};
        cuda_check(cudaGetDevice(&device));
        cuda_check(cudaGetDeviceProperties(&properties, device));
        if (block < 1 || (block & (block - 1)) != 0 || block > properties.maxThreadsPerBlock || block > properties.maxThreadsDim[0])
            throw std::runtime_error("Invalid CUDA block size for this GPU");
        Gpu gpu(a);
        cuda_check(cudaDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        const int iterations = gpu.solve(block);
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        thrust::copy(gpu.x.begin(), gpu.x.end(), x.begin());
        int exit_code = 0;
        if (rank == 0) {
            Vector ax(n);
            multiply(a, x, ax);
            for (int i = 0; i < n; ++i) ax[i] -= a.rhs[i];
            const double b_norm = std::sqrt(dot(a.rhs, a.rhs));
            const double residual = std::sqrt(dot(ax, ax)) / (b_norm == 0 ? 1 : b_norm);
            const bool passed = std::isfinite(residual) && residual <= 1e-8;
            std::cout << std::setprecision(12) << "{\"n\":" << n << ",\"nnz\":" << a.values.size()
                      << ",\"solve_ms\":" << elapsed << ",\"iterations\":" << iterations
                      << ",\"relative_residual\":";
            if (std::isfinite(residual)) std::cout << residual;
            else std::cout << "null";
            std::cout << ",\"passed\":" << (passed ? "true" : "false") << "}\n";
            exit_code = passed ? 0 : 2;
        }
        return exit_code;
    } catch (const std::exception& error) {
        std::cerr << "Rank " << rank << ": " << error.what() << '\n';
        return 1;
    }
}
