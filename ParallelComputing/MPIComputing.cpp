#include <mpi.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string_view>
#include <vector>

constexpr int datasetSizes[] = {6, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192};
constexpr int variantsPerSize = 10;
constexpr int datasetCount = static_cast<int>(sizeof(datasetSizes) / sizeof(datasetSizes[0]))
    * variantsPerSize;

// Keep this dataset mapping identical in the sequential and MPI programs.
// Each variant changes the diagonal, preserving symmetry and positive definiteness.
int matrixSizeFor(int datasetId) {
    return datasetSizes[(datasetId - 1) / variantsPerSize];
}

double diagonalFor(int datasetId) {
    return 4.0 + ((datasetId - 1) % variantsPerSize) * 0.125;
}

bool parseDatasetId(std::string_view text, int& id) {
    const auto result = std::from_chars(text.data(), text.data() + text.size(), id);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size()
        && id >= 1 && id <= datasetCount;
}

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
    const double local = std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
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

template <typename MatVec, typename Dot>
bool solve(const Vector& b, Vector& x, double tolerance, int& iterations,
    MatVec multiplyVector, Dot dot) {
    constexpr int maxIterations = 100;
    const double target = tolerance * tolerance;
    Vector product(b.size());
    multiplyVector(x, product);

    Vector residual(b.size());
    for (std::size_t i = 0; i < b.size(); ++i) {
        residual[i] = b[i] - product[i];
    }
    Vector direction = residual;
    double squaredResidual = dot(residual, residual);
    iterations = 0;

    while (iterations < maxIterations && squaredResidual > target) {
        multiplyVector(direction, product);
        const double curvature = dot(direction, product);
        if (!(curvature > 0.0) || !std::isfinite(curvature)) {
            return false;
        }

        const double alpha = squaredResidual / curvature;
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += alpha * direction[i];
            residual[i] -= alpha * product[i];
        }
        ++iterations;

        const double nextSquaredResidual = dot(residual, residual);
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

constexpr int jobTag = 1;
constexpr int resultTag = 2;

void runWorker(const std::vector<Vector>& rows, int n) {
    Vector input(n);
    Vector product(rows.size());
    double empty = 0.0;
    int hasJob = 0;
    MPI_Recv(&hasJob, 1, MPI_INT, 0, jobTag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    while (hasJob) {
        MPI_Bcast(input.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        multiply(rows, input, product);
        MPI_Send(product.empty() ? &empty : product.data(), static_cast<int>(product.size()),
            MPI_DOUBLE, 0, resultTag, MPI_COMM_WORLD);
        MPI_Recv(&hasJob, 1, MPI_INT, 0, jobTag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
}

void signalWorkers(int ranks, int hasJob) {
    for (int worker = 1; worker < ranks; ++worker) {
        MPI_Send(&hasJob, 1, MPI_INT, worker, jobTag, MPI_COMM_WORLD);
    }
}

int runMpi(int n, int rank, int ranks, bool masterWorker, int datasetId) {
    constexpr double tolerance = 1e-10;
    Partition partition(n, masterWorker ? ranks - 1 : ranks);
    if (masterWorker) {
        partition.counts.insert(partition.counts.begin(), 0);
        partition.offsets.insert(partition.offsets.begin(), 0);
    }
    const int localCount = partition.counts[rank];
    const int offset = partition.offsets[rank];
    std::vector<Vector> rows(localCount, Vector(n, 0.0));

    const double diagonal = datasetId ? diagonalFor(datasetId) : 4.0;
    for (int i = 0; i < localCount; ++i) {
        const int globalRow = offset + i;
        rows[i][globalRow] = diagonal;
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
    Vector x(localCount, 0.0), full(n);
    Vector masterB(masterWorker ? n : 0);
    double empty = 0.0;
    if (masterWorker) {
        MPI_Gatherv(b.empty() ? &empty : b.data(), localCount, MPI_DOUBLE,
            masterB.data(), partition.counts.data(), partition.offsets.data(),
            MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    int iterations = 0;
    int converged = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    if (!masterWorker) {
        converged = solve(b, x, tolerance, iterations,
            [&](const Vector& input, Vector& product) {
                gather(input, full, partition);
                multiply(rows, full, product);
            }, globalDot);
    } else if (rank == 0) {
        // Rank 0 owns the CG state. Workers only compute the requested row products.
        converged = solve(masterB, full, tolerance, iterations,
            [&](Vector& input, Vector& product) {
                signalWorkers(ranks, 1);
                MPI_Bcast(input.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                for (int worker = 1; worker < ranks; ++worker) {
                    const int count = partition.counts[worker];
                    MPI_Recv(count ? product.data() + partition.offsets[worker] : &empty,
                        count, MPI_DOUBLE, worker, resultTag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                }
            }, [](const Vector& a, const Vector& b) {
                return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
            });
        signalWorkers(ranks, 0);
    } else {
        runWorker(rows, n);
    }
    const double localMs = (MPI_Wtime() - start) * 1000.0;
    double elapsedMs = 0.0;
    MPI_Reduce(&localMs, &elapsedMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (masterWorker) {
        MPI_Bcast(&converged, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(full.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    } else {
        gather(x, full, partition);
    }
    Vector residual(localCount);
    multiply(rows, full, residual);
    double localMaxError = 0.0;
    for (int i = 0; i < localCount; ++i) {
        residual[i] = b[i] - residual[i];
        localMaxError = std::max(localMaxError, std::abs(full[offset + i] - expected[offset + i]));
    }
    const double residualNorm = std::sqrt(globalDot(residual, residual));
    double maxError = 0.0;
    MPI_Allreduce(&localMaxError, &maxError, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (datasetId) {
        const bool passed = converged && residualNorm <= tolerance && maxError <= tolerance;
        if (rank == 0) {
            std::cout << std::defaultfloat << std::setprecision(12)
                      << datasetId << ',' << n << ','
                      << static_cast<std::size_t>(n) * n * sizeof(double) << ','
                      << (masterWorker ? "mpi-master-worker" : "mpi-spmd") << ','
                      << ranks << ',' << elapsedMs << ',' << iterations << ','
                      << residualNorm << ',' << maxError << ',' << (passed ? "PASS" : "FAIL") << '\n';
        }
        return passed ? 0 : 1;
    }

    if (rank == 0) {
        std::cout << "Technology = MPI\n";
        std::cout << "MPI model = " << (masterWorker ? "Master-worker" : "SPMD") << '\n';
        std::cout << "MPI ranks = " << ranks << '\n';
        if (masterWorker) {
            std::cout << "Worker ranks = " << ranks - 1 << '\n';
        }
        std::cout << "Timing scope = CG solve only (slowest rank, single measurement)\n";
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
    return converged ? 0 : 1;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    const std::string_view model = argc > 1 ? argv[1] : "spmd";
    const bool masterWorker = model == "master-worker";
    const std::string_view option = argc > 2 ? argv[2] : "";
    int n = 512;
    int first = 0, last = 0;
    bool valid = model == "spmd" || (masterWorker && ranks >= 2);
    if (argc == 3 && option == "--suite") {
        first = 1;
        last = datasetCount;
    } else if (argc == 4 && option == "--dataset") {
        valid = parseDatasetId(argv[3], first) && valid;
        last = first;
    } else if (argc == 3) {
        const auto parsed = std::from_chars(option.data(), option.data() + option.size(), n);
        valid = valid && parsed.ec == std::errc{} && parsed.ptr == option.data() + option.size()
            && n >= 1 && n <= datasetSizes[datasetCount / variantsPerSize - 1];
    } else {
        valid = valid && argc <= 2;
    }
    if (!valid) {
        if (rank == 0) {
            std::cerr << "Usage: ParallelComputing [spmd|master-worker]"
                         " [matrix-size | --suite | --dataset 1..100]\n"
                      << "Master-worker requires at least two MPI ranks.\n";
        }
        MPI_Finalize();
        return 1;
    }

    int status = 0;
    if (first) {
        if (rank == 0) {
            std::cout << "dataset_id,n,matrix_bytes,implementation,ranks,solve_ms,iterations,residual_norm,max_error,passed\n";
        }
        for (int id = first; id <= last; ++id) {
            status |= runMpi(matrixSizeFor(id), rank, ranks, masterWorker, id);
        }
    } else {
        status = runMpi(n, rank, ranks, masterWorker, 0);
    }
    MPI_Finalize();
    return status;
}