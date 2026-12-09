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
#include <omp.h>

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
#pragma omp parallel for schedule(static)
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
#pragma omp parallel for reduction(+:sum) schedule(static)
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
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        const double next = product(r, r);
        const double beta = next / rr;
        rr = next;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) p[i] = r[i] + beta * p[i];
    }
    return iteration;
}


int main(int argc, char** argv) {
    int rank = 0;
    try {
        if (argc < 2 || argc > 3) throw std::runtime_error("Usage: program input.cgr [configuration]");
        Matrix a;
        if (rank == 0) a = load(argv[1]);
        int n = static_cast<int>(a.rhs.size());
        Vector x(n);
        const int threads = argc == 3 ? std::stoi(argv[2]) : 4;
        if (threads < 1 || threads > 256) throw std::runtime_error("Invalid OpenMP thread count");
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
        const auto start = std::chrono::steady_clock::now();
        const int iterations = cg(a.rhs, x, [&](const Vector& p, Vector& out) { multiply(a, p, out); }, dot);
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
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
