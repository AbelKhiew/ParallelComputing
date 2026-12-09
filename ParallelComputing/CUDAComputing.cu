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
#include <thrust/execution_policy.h>
#include <thrust/inner_product.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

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

template<class Multiply, class Dot>
int cg(const Vector& b, Vector& x, Multiply apply, Dot product) {
    Vector r = b, p = b, ap(b.size());
    const int n = static_cast<int>(b.size());
    double rr = product(r, r);
    const double stop = rr * 1e-18;
    int iteration = 0;
    for (; iteration < 10000 && rr > stop; ++iteration) {
        apply(p, ap);
        const double denominator = product(p, ap);
        if (!(denominator > 0) || !std::isfinite(denominator)) break;
        const double alpha = rr / denominator;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        const double next = product(r, r);
        const double beta = next / rr;
        rr = next;
        for (int i = 0; i < n; ++i) p[i] = r[i] + beta * p[i];
    }
    return iteration;
}

void cuda_check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
__global__ void sparse_product(int n, const int* offsets, const int* columns,
                               const double* values, const double* p, double* ap) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    double sum = 0;
    for (int j = offsets[row]; j < offsets[row + 1]; ++j) sum += values[j] * p[columns[j]];
    ap[row] = sum;
}
struct Update {
    double *x, *r;
    const double *p, *ap;
    double alpha;
    __device__ void operator()(int i) const {
        x[i] += alpha * p[i];
        r[i] -= alpha * ap[i];
    }
};
struct Direction {
    double* p;
    const double* r;
    double beta;
    __device__ void operator()(int i) const { p[i] = r[i] + beta * p[i]; }
};
template<class V> auto ptr(V& values) { return thrust::raw_pointer_cast(values.data()); }
struct Gpu {
    thrust::device_vector<int> offsets, columns;
    thrust::device_vector<double> values, b, x, r, p, ap;
    explicit Gpu(const Matrix& a)
        : offsets(a.offsets.begin(), a.offsets.end()), columns(a.columns.begin(), a.columns.end()),
          values(a.values.begin(), a.values.end()), b(a.rhs.begin(), a.rhs.end()),
          x(b.size()), r(b), p(b), ap(b.size()) {}
    int solve(int block) {
        const int n = static_cast<int>(b.size());
        const auto first = thrust::make_counting_iterator(0);
        double rr = thrust::inner_product(r.begin(), r.end(), r.begin(), 0.0);
        const double stop = rr * 1e-18;
        int iteration = 0;
        for (; iteration < 10000 && rr > stop; ++iteration) {
            sparse_product<<<(n - 1) / block + 1, block>>>(n, ptr(offsets), ptr(columns),
                                                          ptr(values), ptr(p), ptr(ap));
            cuda_check(cudaGetLastError());
            const double denominator = thrust::inner_product(p.begin(), p.end(), ap.begin(), 0.0);
            if (!(denominator > 0) || !std::isfinite(denominator)) break;
            thrust::for_each(thrust::device, first, first + n,
                             Update{ptr(x), ptr(r), ptr(p), ptr(ap), rr / denominator});
            const double next = thrust::inner_product(r.begin(), r.end(), r.begin(), 0.0);
            thrust::for_each(thrust::device, first, first + n, Direction{ptr(p), ptr(r), next / rr});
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
        if (block < 1 || block > properties.maxThreadsPerBlock || block > properties.maxThreadsDim[0])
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
