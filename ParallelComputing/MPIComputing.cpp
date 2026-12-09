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
#include <mpi.h>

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

template <typename MatVec, typename Dot>
int solveFromZero(const Vector& b, Vector& x, MatVec multiplyVector, Dot dot) {
    constexpr int maxIterations = 10000;
    Vector product(b.size());
    // The zero initial solution gives r = b without communication or a matrix-vector multiply.
    Vector residual = b;
    Vector direction = residual;
    double squaredResidual = dot(residual, residual);
    const double target = squaredResidual * 1e-18;
    int iterations = 0;

    while (iterations < maxIterations && squaredResidual > target) {
        multiplyVector(direction, product);
        const double curvature = dot(direction, product);
        if (!(curvature > 0.0) || !std::isfinite(curvature)) {
            break;
        }

        const double alpha = squaredResidual / curvature;
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += alpha * direction[i];
            residual[i] -= alpha * product[i];
        }
        ++iterations;

        const double nextSquaredResidual = dot(residual, residual);
        if (!std::isfinite(nextSquaredResidual)) {
            break;
        }
        if (nextSquaredResidual <= target) {
            break;
        }
        const double beta = nextSquaredResidual / squaredResidual;
        for (std::size_t i = 0; i < direction.size(); ++i) {
            direction[i] = residual[i] + beta * direction[i];
        }
        squaredResidual = nextSquaredResidual;
    }
    return iterations;
}


int main(int argc, char** argv) {
    int rank = 0;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try {
        if (argc < 2 || argc > 3) throw std::runtime_error("Usage: program input.cgr [configuration]");
        Matrix a;
        if (rank == 0) a = load(argv[1]);
        int n = static_cast<int>(a.rhs.size());
        int ranks;
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        const std::string mode = argc == 3 ? argv[2] : "spmd";
        if (mode != "spmd" && (mode != "master-worker" || ranks < 2))
            throw std::runtime_error("Choose spmd or master-worker (at least two ranks)");
        const bool master = mode == "master-worker";
        MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
        std::vector<int> counts(ranks), starts(ranks), entries(ranks), entry_starts(ranks);
        const int active = ranks - static_cast<int>(master);
        for (int r = master ? 1 : 0; r < ranks; ++r) {
            const int worker = r - static_cast<int>(master);
            counts[r] = n / active + (worker < n % active);
            starts[r] = worker * (n / active) + std::min(worker, n % active);
            if (rank == 0) {
                entry_starts[r] = a.offsets[starts[r]];
                entries[r] = a.offsets[starts[r] + counts[r]] - entry_starts[r];
            }
        }
        MPI_Bcast(entries.data(), ranks, MPI_INT, 0, MPI_COMM_WORLD);
        const int count = counts[rank];
        Matrix local{std::vector<int>(count + 1), std::vector<int>(entries[rank]),
                     Vector(entries[rank]), Vector(count)};
        std::vector<int> lengths;
        if (rank == 0) {
            lengths.resize(n);
            for (int i = 0; i < n; ++i) lengths[i] = a.offsets[i + 1] - a.offsets[i];
        }
        int empty_int = 0;
        double empty = 0;
        auto integers = [&](std::vector<int>& v) { return v.empty() ? &empty_int : v.data(); };
        auto doubles = [&](Vector& v) { return v.empty() ? &empty : v.data(); };
        MPI_Scatterv(integers(lengths), counts.data(), starts.data(), MPI_INT,
                     local.offsets.data() + (count > 0), count, MPI_INT, 0, MPI_COMM_WORLD);
        std::partial_sum(local.offsets.begin(), local.offsets.end(), local.offsets.begin());
        MPI_Scatterv(integers(a.columns), entries.data(), entry_starts.data(), MPI_INT,
                     integers(local.columns), entries[rank], MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Scatterv(doubles(a.values), entries.data(), entry_starts.data(), MPI_DOUBLE,
                     doubles(local.values), entries[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(doubles(a.rhs), counts.data(), starts.data(), MPI_DOUBLE,
                     doubles(local.rhs), count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        Vector full(n), x(master ? (rank == 0 ? n : 0) : count);
        double elapsed = 0;
        int iterations = 0;
        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();
        if (!master) {
            iterations = solveFromZero(local.rhs, x, [&](const Vector& p, Vector& out) {
                MPI_Allgatherv(p.empty() ? &empty : p.data(), count, MPI_DOUBLE, full.data(),
                               counts.data(), starts.data(), MPI_DOUBLE, MPI_COMM_WORLD);
                multiply(local, full, out);
            }, [&](const Vector& u, const Vector& v) {
                const double partial = dot(u, v);
                double sum;
                MPI_Allreduce(&partial, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                return sum;
            });
        } else if (rank == 0) {
            iterations = solveFromZero(a.rhs, x, [&](const Vector& p, Vector& out) {
                int job = 1;
                MPI_Bcast(&job, 1, MPI_INT, 0, MPI_COMM_WORLD);
                std::copy(p.begin(), p.end(), full.begin());
                MPI_Bcast(full.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                MPI_Gatherv(&empty, 0, MPI_DOUBLE, out.data(), counts.data(), starts.data(),
                            MPI_DOUBLE, 0, MPI_COMM_WORLD);
            }, dot);
            int job = 0;
            MPI_Bcast(&job, 1, MPI_INT, 0, MPI_COMM_WORLD);
        } else {
            Vector output(count);
            int job;
            do {
                MPI_Bcast(&job, 1, MPI_INT, 0, MPI_COMM_WORLD);
                if (!job) break;
                MPI_Bcast(full.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                multiply(local, full, output);
                MPI_Gatherv(doubles(output), count, MPI_DOUBLE, nullptr, counts.data(), starts.data(),
                            MPI_DOUBLE, 0, MPI_COMM_WORLD);
            } while (true);
        }
        const double local_ms = (MPI_Wtime() - start) * 1000;
        MPI_Reduce(&local_ms, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (!master) {
            MPI_Gatherv(doubles(x), count, MPI_DOUBLE, full.data(), counts.data(), starts.data(),
                        MPI_DOUBLE, 0, MPI_COMM_WORLD);
            x.swap(full);
        }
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
        MPI_Bcast(&exit_code, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        return exit_code;
    } catch (const std::exception& error) {
        std::cerr << "Rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
