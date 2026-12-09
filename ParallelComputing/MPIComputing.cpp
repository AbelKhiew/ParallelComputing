#include <mpi.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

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

using Vector = std::vector<double>;
constexpr double tolerance = 1e-10;

enum class Model { spmd, masterWorker };

const char* modelName(Model model) {
    return model == Model::spmd ? "SPMD" : "Master-worker";
}

struct Result {
    int iterations = 0;
    bool converged = false;
};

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

double localDot(const Vector& a, const Vector& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

double globalDot(const Vector& a, const Vector& b) {
    const double local = localDot(a, b);
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return global;
}

void multiply(const Vector& rows, const Vector& input, Vector& output) {
    const std::size_t n = input.size();
    const std::size_t unrolledEnd = n - n % 4;
    for (std::size_t row = 0; row < output.size(); ++row) {
        const double* coefficients = rows.data() + row * n;
        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
        std::size_t col = 0;
        for (; col < unrolledEnd; col += 4) {
            sum0 += coefficients[col] * input[col];
            sum1 += coefficients[col + 1] * input[col + 1];
            sum2 += coefficients[col + 2] * input[col + 2];
            sum3 += coefficients[col + 3] * input[col + 3];
        }
        double sum = (sum0 + sum1) + (sum2 + sum3);
        for (; col < n; ++col) {
            sum += coefficients[col] * input[col];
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
bool solveFromZero(const Vector& b, Vector& x, double tolerance, int& iterations,
    MatVec multiplyVector, Dot dot) {
    constexpr int maxIterations = 100;
    const double target = tolerance * tolerance;
    Vector product(b.size());
    // The zero initial solution gives r = b without communication or a matrix-vector multiply.
    Vector residual = b;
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

void runWorker(const Vector& rows, int n, int localCount, const Partition& partition) {
    Vector input(n), product(localCount);
    double empty = 0.0;
    int hasJob = 0;
    MPI_Bcast(&hasJob, 1, MPI_INT, 0, MPI_COMM_WORLD);
    while (hasJob) {
        MPI_Bcast(input.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        multiply(rows, input, product);
        MPI_Gatherv(product.empty() ? &empty : product.data(), localCount, MPI_DOUBLE,
            nullptr, partition.counts.data(), partition.offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(&hasJob, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
}

struct Problem {
    int size;
    Partition partition;
    Vector rows;
    Vector localRhs;
    Vector masterRhs;
};

Problem makeProblem(int datasetId, int rank, int ranks, Model model) {
    const int n = matrixSizeFor(datasetId);
    const bool masterWorker = model == Model::masterWorker;
    Partition partition(n, masterWorker ? ranks - 1 : ranks);
    if (masterWorker) {
        // The coordinator owns the solver state. Matrix rows belong to workers.
        partition.counts.insert(partition.counts.begin(), 0);
        partition.offsets.insert(partition.offsets.begin(), 0);
    }

    const int count = partition.counts[rank];
    if (count < 0) {
        throw std::logic_error("MPI partition has a negative row count");
    }
    const int offset = partition.offsets[rank];
    Vector rows(static_cast<std::size_t>(count) * n, 0.0);
    const double diagonal = diagonalFor(datasetId);
    for (int i = 0; i < count; ++i) {
        const int globalRow = offset + i;
        double* row = rows.data() + static_cast<std::size_t>(i) * n;
        row[globalRow] = diagonal;
        if (globalRow > 0) {
            row[globalRow - 1] = -1.0;
        }
        if (globalRow + 1 < n) {
            row[globalRow + 1] = -1.0;
        }
    }

    Vector localRhs(count);
    multiply(rows, Vector(n, 1.0), localRhs);
    Vector masterRhs(masterWorker && rank == 0 ? n : 0);
    if (masterWorker) {
        double empty = 0.0;
        MPI_Gatherv(count ? localRhs.data() : &empty, count, MPI_DOUBLE,
            masterRhs.data(), partition.counts.data(), partition.offsets.data(),
            MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
    return {n, std::move(partition), std::move(rows), std::move(localRhs), std::move(masterRhs)};
}

Result solveSpmd(const Problem& problem, int ranks, Vector& local, Vector& full) {
    Result result;
    if (ranks == 1) {
        result.converged = solveFromZero(problem.localRhs, local, tolerance, result.iterations,
            [&](const Vector& input, Vector& product) { multiply(problem.rows, input, product); },
            localDot);
    } else {
        // Every rank advances its local part of CG and participates in the reductions.
        result.converged = solveFromZero(problem.localRhs, local, tolerance, result.iterations,
            [&](const Vector& input, Vector& product) {
                gather(input, full, problem.partition);
                multiply(problem.rows, full, product);
            }, globalDot);
    }
    return result;
}

Result solveMasterWorker(const Problem& problem, int rank, Vector& full) {
    if (rank != 0) {
        runWorker(problem.rows, problem.size, problem.partition.counts[rank], problem.partition);
        return {};
    }

    // Only rank 0 advances CG. Workers receive vectors and return row products.
    Result result;
    double empty = 0.0;
    result.converged = solveFromZero(problem.masterRhs, full, tolerance, result.iterations,
        [&](Vector& input, Vector& product) {
            int hasJob = 1;
            MPI_Bcast(&hasJob, 1, MPI_INT, 0, MPI_COMM_WORLD);
            MPI_Bcast(input.data(), problem.size, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(&empty, 0, MPI_DOUBLE, product.data(), problem.partition.counts.data(),
                problem.partition.offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }, localDot);
    int hasJob = 0;
    MPI_Bcast(&hasJob, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return result;
}

struct Accuracy {
    double residualNorm;
    double maxError;
};

Accuracy verify(const Problem& problem, int rank, const Vector& solution) {
    Vector residual(problem.localRhs.size());
    multiply(problem.rows, solution, residual);
    double localMaxError = 0.0;
    const int offset = problem.partition.offsets[rank];
    for (std::size_t i = 0; i < residual.size(); ++i) {
        residual[i] = problem.localRhs[i] - residual[i];
        localMaxError = std::max(localMaxError, std::abs(solution[offset + i] - 1.0));
    }
    const double norm = std::sqrt(globalDot(residual, residual));
    double maxError = 0.0;
    MPI_Allreduce(&localMaxError, &maxError, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return {norm, maxError};
}

struct Trial {
    Result solver;
    Accuracy accuracy;
    double milliseconds;

    bool passed() const {
        return solver.converged && accuracy.residualNorm <= tolerance && accuracy.maxError <= tolerance;
    }
};

Trial measure(const Problem& problem, int rank, int ranks, Model model) {
    Vector local(problem.localRhs.size(), 0.0), full(problem.size, 0.0);
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    Result result = model == Model::spmd
        ? solveSpmd(problem, ranks, local, full) : solveMasterWorker(problem, rank, full);
    const double localMs = (MPI_Wtime() - start) * 1000.0;
    double elapsedMs = 0.0;
    MPI_Reduce(&localMs, &elapsedMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Reconstruct and check the solution outside the timed region.
    if (model == Model::masterWorker) {
        int converged = result.converged;
        MPI_Bcast(&converged, 1, MPI_INT, 0, MPI_COMM_WORLD);
        result.converged = converged != 0;
        MPI_Bcast(full.data(), problem.size, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    } else if (ranks == 1) {
        full.swap(local);
    } else {
        gather(local, full, problem.partition);
    }
    return {result, verify(problem, rank, full), elapsedMs};
}

struct Benchmark {
    double medianMs = 0.0;
    double minMs = 0.0;
    double maxMs = 0.0;
    int iterations = 0;
    double worstResidual = 0.0;
    double worstError = 0.0;
    bool passed = true;
};

Benchmark benchmark(int datasetId, int rank, int ranks, Model model, int repeats) {
    const Problem problem = makeProblem(datasetId, rank, ranks, model);
    Benchmark summary;
    if (repeats > 1) {
        summary.passed = measure(problem, rank, ranks, model).passed(); // Untimed warm-up.
    }

    Vector timings;
    for (int trial = 0; trial < repeats; ++trial) {
        const Trial run = measure(problem, rank, ranks, model);
        if (rank == 0) {
            timings.push_back(run.milliseconds);
        }
        summary.passed = run.passed() && summary.passed;
        summary.iterations = std::max(summary.iterations, run.solver.iterations);
        summary.worstResidual = std::max(summary.worstResidual, run.accuracy.residualNorm);
        summary.worstError = std::max(summary.worstError, run.accuracy.maxError);
    }
    if (rank == 0) {
        std::sort(timings.begin(), timings.end());
        const auto middle = timings.size() / 2;
        summary.medianMs = timings.size() % 2
            ? timings[middle] : (timings[middle - 1] + timings[middle]) / 2.0;
        summary.minMs = timings.front();
        summary.maxMs = timings.back();
    }
    return summary;
}

void printResult(int datasetId, Model model, const Benchmark& result, int repeats) {
    const int n = matrixSizeFor(datasetId);
    std::cout << std::defaultfloat << std::setprecision(8)
              << "Dataset " << datasetId << " | " << n << " x " << n
              << " | Matrix bytes: " << static_cast<std::size_t>(n) * n * sizeof(double)
              << " | Solve: " << result.medianMs << " ms";
    if (repeats > 1) {
        std::cout << " median [" << result.minMs << ", " << result.maxMs << "] ms";
    }
    std::cout << " | " << modelName(model)
              << " | Iterations: " << result.iterations << " | Residual: " << result.worstResidual
              << " | Max error: " << result.worstError << " | " << (result.passed ? "PASS" : "FAIL") << '\n';
}

struct Options {
    Model model = Model::spmd;
    bool compare = false;
    int first = 1;
    int last = datasetCount;
    int repeats = 1;
};

bool parseOptions(int argc, char** argv, Options& options) {
    int next = 1;
    if (next < argc) {
        const std::string_view mode = argv[next];
        if (mode == "spmd" || mode == "master-worker" || mode == "compare") {
            options.model = mode == "master-worker" ? Model::masterWorker : Model::spmd;
            options.compare = mode == "compare";
            options.repeats = options.compare ? 5 : 1;
            ++next;
        }
    }

    bool datasetSelected = false, repeatsSelected = false;
    for (; next < argc; ++next) {
        const std::string_view arg = argv[next];
        if (!datasetSelected && arg == "--suite") {
            datasetSelected = true;
        } else if (!datasetSelected && arg == "--dataset" && next + 1 < argc) {
            if (!parseDatasetId(argv[++next], options.first)) {
                return false;
            }
            options.last = options.first;
            datasetSelected = true;
        } else if (!repeatsSelected && arg == "--trials" && next + 1 < argc) {
            const std::string_view value = argv[++next];
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), options.repeats);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()
                || options.repeats < 1 || options.repeats > 100) {
                return false;
            }
            repeatsSelected = true;
        } else {
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    Options options;
    if (!parseOptions(argc, argv, options)
        || (ranks < 2 && (options.compare || options.model == Model::masterWorker))) {
        if (rank == 0) {
            std::cerr << "Usage: ParallelComputing [spmd|master-worker|compare]"
                         " [--suite | --dataset 1..100] [--trials 1..100]\n"
                      << "Master-worker and compare require at least two MPI ranks.\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        std::cout << "MPI Conjugate Gradient | "
                  << (options.compare ? "SPMD vs. Master-worker" : modelName(options.model))
                  << " | Total ranks: " << ranks << '\n'
                  << "Timing: slowest rank, solve only | Measured trials per dataset: " << options.repeats
                  << " | Warm-up solves: " << (options.repeats > 1 ? 1 : 0) << '\n';
        if (options.compare || options.model == Model::masterWorker) {
            std::cout << "Master-worker: 1 coordinator and " << ranks - 1 << " worker ranks\n";
        }
    }

    int status = 0;
    try {
        for (int id = options.first; id <= options.last; ++id) {
            const Benchmark first = benchmark(id, rank, ranks, options.model, options.repeats);
            status |= first.passed ? 0 : 1;
            if (rank == 0) {
                printResult(id, options.model, first, options.repeats);
            }
            if (options.compare) {
                const Benchmark workers = benchmark(id, rank, ranks, Model::masterWorker, options.repeats);
                status |= workers.passed ? 0 : 1;
                if (rank == 0) {
                    printResult(id, Model::masterWorker, workers, options.repeats);
                    if (first.passed && workers.passed && first.medianMs > 0 && workers.medianMs > 0) {
                        std::cout << "Master-worker / SPMD median runtime: "
                                  << workers.medianMs / first.medianMs << "x\n";
                    }
                }
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "Rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    MPI_Finalize();
    return status;
}
