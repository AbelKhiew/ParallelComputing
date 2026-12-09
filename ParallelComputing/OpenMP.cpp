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

struct Result { int iterations = 0, threads = 0; bool converged = false, breakdown = false; };

struct alignas(64) Partial
{
    double value = 0.0;
};

static Result CGM_Hybrid(const Matrix& problem, Vector& x)
{
    const int n = static_cast<int>(problem.rhs.size());
    const Vector& b = problem.rhs;
    constexpr int maxIterations = 10000;
    const double toleranceSquared = dot(b, b) * 1e-18;
    Vector r(n), p(n), q(n);
    std::vector<Partial> partial(omp_get_max_threads());
    Result result;
    double rr = 0.0, denominator = 0.0;
    double alpha = 0.0, beta = 0.0;
    bool stop = false;

    // One parallel region for initialization and all CG iterations.
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int team = omp_get_num_threads();
        const int begin = static_cast<int>(static_cast<long long>(n) * tid / team);
        const int end = static_cast<int>(static_cast<long long>(n) * (tid + 1) / team);

        // Work sharing: initialize r = b - Ax, p = r and rr = r^T r.
#pragma omp for reduction(+:rr) schedule(static)
        for (int i = 0; i < n; ++i)
        {
            r[i] = b[i];
            p[i] = r[i];
            rr += r[i] * r[i];
        }

#pragma omp single
        {
            result.threads = team;
            result.breakdown = !std::isfinite(rr);
            result.converged = !result.breakdown && rr <= toleranceSquared;
            stop = result.breakdown || result.converged;
        }

        // All threads see the same stop flag after the implicit single barrier.
        for (int k = 0; k < maxIterations; ++k)
        {
            if (stop)
            {
                break;
            }

            // Loop fusion: q = Ap and denominator = p^T q.
            // The work-sharing reduction ends with an implicit barrier.
#pragma omp for reduction(+:denominator) schedule(static)
            for (int i = 0; i < n; ++i)
            {
                double sum = 0.0;

                for (int j = problem.offsets[i]; j < problem.offsets[i + 1]; ++j)
                {
                    sum += problem.values[j] * p[problem.columns[j]];
                }

                q[i] = sum;
                denominator += p[i] * sum;
            }

#pragma omp single
            {
                if (!std::isfinite(denominator) || denominator <= 0.0)
                {
                    result.breakdown = true;
                    stop = true;
                }

                else
                {
                    alpha = rr / denominator;

                    if (!std::isfinite(alpha))
                    {
                        result.breakdown = true;
                        stop = true;
                    }
                }

                // Prepare the shared reduction variable for the next iteration.
                denominator = 0.0;
            }

            if (stop)
            {
                break;
            }

            // Manual SPMD: each thread owns a contiguous range of vector elements.
            // Fuse x update, r update and the local residual squared norm.
            double local = 0.0;

            for (int i = begin; i < end; ++i)
            {
                x[i] += alpha * p[i];
                r[i] -= alpha * q[i];
                local += r[i] * r[i];
            }

            // Accumulate privately, then write once to an aligned partial sum.
            partial[tid].value = local;

#pragma omp barrier
#pragma omp single
            {
                double next = 0.0;

                for (int t = 0; t < team; ++t)
                {
                    next += partial[t].value;
                }

                result.iterations = k + 1;

                if (!std::isfinite(next))
                {
                    result.breakdown = true;
                    stop = true;
                }

                else if (next <= toleranceSquared)
                {
                    result.converged = true;
                    stop = true;
                }

                else
                {
                    beta = next / rr;
                    rr = next;

                    if (!std::isfinite(beta))
                    {
                        result.breakdown = true;
                        stop = true;
                    }
                }
            }

            if (stop)
            {
                break;
            }

            // Manual SPMD: update the search direction p = r + beta*p.
            for (int i = begin; i < end; ++i)
            {
                p[i] = r[i] + beta * p[i];
            }

            // Every p element must be ready before the next matrix-vector product.
#pragma omp barrier
        }
    }

    return result;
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
        const Result result = CGM_Hybrid(a, x);
        const int iterations = result.iterations;
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        int exit_code = 0;
        if (rank == 0) {
            Vector ax(n);
            multiply(a, x, ax);
            for (int i = 0; i < n; ++i) ax[i] -= a.rhs[i];
            const double b_norm = std::sqrt(dot(a.rhs, a.rhs));
            const double residual = std::sqrt(dot(ax, ax)) / (b_norm == 0 ? 1 : b_norm);
            const bool passed = result.threads == threads && std::isfinite(residual) && residual <= 1e-8;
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
