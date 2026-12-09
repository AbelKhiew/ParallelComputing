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

bool conjugateGradientFromZero(const Matrix& A, const Vector& b, Vector& x,
    double tolerance, int maxIterations, int& iterations) {
    // The zero initial solution gives r = b without a matrix-vector multiply.
    Vector r = b;

    Vector p = r;
    double rr = dot(r, r);
    const double toleranceSquared = tolerance * tolerance;
    Vector Ap(b.size());
    iterations = 0;

    while (iterations < maxIterations && rr > toleranceSquared) {
        multiply(A, p, Ap);
        const double pAp = dot(p, Ap);

        if (!(pAp > 0.0) || !std::isfinite(pAp)) {
            return false;
        }

        const double alpha = rr / pAp;

        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        ++iterations;

        const double nextRR = dot(r, r);

        if (!std::isfinite(nextRR)) {
            return false;
        }
        if (nextRR <= toleranceSquared) {
            return true;
        }

        const double beta = nextRR / rr;

        for (std::size_t i = 0; i < p.size(); ++i) {
            p[i] = r[i] + beta * p[i];
        }

        rr = nextRR;
    }

    return rr <= toleranceSquared;
}


int main(int argc, char** argv) {
    int rank = 0;
    try {
        if (argc < 2 || argc > 3) throw std::runtime_error("Usage: program input.cgr [configuration]");
        Matrix a;
        if (rank == 0) a = load(argv[1]);
        int n = static_cast<int>(a.rhs.size());
        Vector x(n);
        const auto start = std::chrono::steady_clock::now();
        int iterations = 0;
        conjugateGradientFromZero(a, a.rhs, x, 1e-9 * std::sqrt(dot(a.rhs, a.rhs)), 10000, iterations);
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
