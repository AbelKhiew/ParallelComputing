#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using Vector = std::vector<double>;

struct Partition {
    std::vector<int> counts;
    std::vector<int> offsets;

    Partition(int n, int ranks) : counts(ranks), offsets(ranks) {
        int offset = 0;
        for (int rank = 0; rank < ranks; ++rank) {
            counts[rank] = n / ranks + (rank < n % ranks);
            offsets[rank] = offset;
            offset += counts[rank];
        }
    }
};

double globalDot(const Vector& a, const Vector& b) {
    double local = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        local += a[i] * b[i];
    }
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return global;
}

void multiply(const std::vector<Vector>& rows, const Vector& input, Vector& output) {
    for (std::size_t row = 0; row < rows.size(); ++row) {
        double sum = 0.0;
        for (std::size_t column = 0; column < input.size(); ++column) {
            sum += rows[row][column] * input[column];
        }
        output[row] = sum;
    }
}

void gather(const Vector& local, Vector& full, const Partition& partition) {
    double emptyBuffer = 0.0;
    MPI_Allgatherv(local.empty() ? &emptyBuffer : local.data(),
        static_cast<int>(local.size()), MPI_DOUBLE,
        full.data(), partition.counts.data(), partition.offsets.data(),
        MPI_DOUBLE, MPI_COMM_WORLD);
}

bool solve(const std::vector<Vector>& rows, const Vector& b, Vector& x,
    const Partition& partition, int n, double tolerance, int& iterations) {
    constexpr int maxIterations = 100;
    const double target = tolerance * tolerance;
    Vector full(n);
    Vector product(b.size());
    gather(x, full, partition);
    multiply(rows, full, product);

    Vector residual(b.size());
    for (std::size_t i = 0; i < b.size(); ++i) {
        residual[i] = b[i] - product[i];
    }
    Vector direction = residual;
    double squaredResidual = globalDot(residual, residual);
    iterations = 0;

    while (iterations < maxIterations && squaredResidual > target) {
        gather(direction, full, partition);
        multiply(rows, full, product);
        const double curvature = globalDot(direction, product);
        if (!(curvature > 0.0) || !std::isfinite(curvature)) {
            return false;
        }

        const double alpha = squaredResidual / curvature;
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += alpha * direction[i];
            residual[i] -= alpha * product[i];
        }
        ++iterations;

        const double nextSquaredResidual = globalDot(residual, residual);
        if (!std::isfinite(nextSquaredResidual)) {
            return false;
        }
        if (nextSquaredResidual <= target) {
            return true;
        }
        const double beta = nextSquaredResidual / squaredResidual;
        for (std::size_t i = 0; i < direction.size(); ++i) {
            direction[i] = residual[i] + beta * direction[i];
        }
        squaredResidual = nextSquaredResidual;
    }
    return squaredResidual <= target;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    int ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    constexpr int n = 2048;  // Match the size in the sequential program.
    constexpr double tolerance = 1e-10;
    const Partition partition(n, ranks);
    const int localCount = partition.counts[rank];
    const int offset = partition.offsets[rank];
    std::vector<Vector> rows(localCount, Vector(n, 0.0));

    for (int i = 0; i < localCount; ++i) {
        const int globalRow = offset + i;
        rows[i][globalRow] = 4.0;
        if (globalRow > 0) {
            rows[i][globalRow - 1] = -1.0;
        }
        if (globalRow + 1 < n) {
            rows[i][globalRow + 1] = -1.0;
        }
    }

    const Vector expected(n, 1.0);
    Vector b(localCount);
    multiply(rows, expected, b);
    Vector x(localCount, 0.0);
    int iterations = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    const bool converged = solve(rows, b, x, partition, n, tolerance, iterations);
    const double localMs = (MPI_Wtime() - start) * 1000.0;
    double elapsedMs = 0.0;
    MPI_Reduce(&localMs, &elapsedMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    Vector full(n);
    gather(x, full, partition);
    Vector residual(localCount);
    multiply(rows, full, residual);
    double localMaxError = 0.0;
    for (int i = 0; i < localCount; ++i) {
        residual[i] = b[i] - residual[i];
        localMaxError = std::max(localMaxError, std::abs(x[i] - expected[offset + i]));
    }
    const double residualNorm = std::sqrt(globalDot(residual, residual));
    double maxError = 0.0;
    MPI_Reduce(&localMaxError, &maxError, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << "Technology = MPI\n";
        std::cout << "MPI ranks = " << ranks << '\n';
        std::cout << "Timing scope = CG solve only (slowest rank, single measurement)\n";
        std::cout << "Speedup and efficiency vs. sequential = N/A without a matching baseline time.\n";
        std::cout << "Matrix size = " << n << " x " << n << '\n';
        std::cout << "Iterations = " << iterations << '\n';
        std::cout << "Converged = " << (converged ? "Yes" : "No") << '\n';
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Time taken = " << elapsedMs << " ms\n";
        for (int i = 0; i < std::min(n, 5); ++i) {
            std::cout << "x" << i + 1 << " = " << full[i] << '\n';
        }
        std::cout << std::scientific;
        std::cout << "Residual norm = " << residualNorm << '\n';
        std::cout << "Maximum solution error = " << maxError << '\n';
    }
    MPI_Finalize();
    return converged ? 0 : 1;
}