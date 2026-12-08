#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

constexpr int datasetSizes[] = {6, 12, 64, 128, 256, 512, 1024, 2048, 4096, 8196};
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
using Matrix = std::vector<Vector>;

double dot(const Vector& a, const Vector& b) {
    double sum = 0.0;

    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }

    return sum;
}

Vector multiply(const Matrix& A, const Vector& x) {
    Vector result(A.size(), 0.0);

    for (std::size_t i = 0; i < A.size(); ++i) {
        result[i] = dot(A[i], x);
    }

    return result;
}

Matrix makeMatrix(std::size_t n, double diagonal) {
    Matrix A(n, Vector(n, 0.0));

    // Symmetric positive definite matrix.
    for (std::size_t i = 0; i < n; ++i) {
        A[i][i] = diagonal;

        if (i + 1 < n) {
            A[i][i + 1] = -1.0;
            A[i + 1][i] = -1.0;
        }
    }

    return A;
}

bool conjugateGradientFromZero(const Matrix& A, const Vector& b, Vector& x,
    double tolerance, int maxIterations, int& iterations) {
    // The zero initial solution gives r = b without a matrix-vector multiply.
    Vector r = b;

    Vector p = r;
    double rr = dot(r, r);
    const double toleranceSquared = tolerance * tolerance;
    iterations = 0;

    while (iterations < maxIterations && rr > toleranceSquared) {
        const Vector Ap = multiply(A, p);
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

int runSequential(std::size_t n, int datasetId = 0) {
    constexpr double tolerance = 1e-10;
    constexpr int maxIterations = 100;
    const Matrix A = makeMatrix(n, datasetId ? diagonalFor(datasetId) : 4.0);

    // Set the known solution to [1, 1, ..., 1] and calculate b = A * expected.
    const Vector expected(n, 1.0);
    const Vector b = multiply(A, expected);
    Vector x(n, 0.0);

    int iterations = 0;

    const auto start = std::chrono::steady_clock::now();
    const bool converged =
        conjugateGradientFromZero(A, b, x, tolerance, maxIterations, iterations);
    const auto end = std::chrono::steady_clock::now();

    const std::chrono::duration<double, std::milli> elapsed = end - start;

    // Check the computed solution after timing the solver.
    Vector residual = multiply(A, x);
    double maxError = 0.0;

    for (std::size_t i = 0; i < n; ++i) {
        residual[i] = b[i] - residual[i];
        maxError = std::max(maxError, std::abs(x[i] - expected[i]));
    }

    const double residualNorm = std::sqrt(dot(residual, residual));
    if (datasetId) {
        const bool passed = converged && residualNorm <= tolerance && maxError <= tolerance;
        std::cout << std::defaultfloat << std::setprecision(8)
                  << "Dataset " << datasetId << " | " << n << " x " << n
                  << " | Matrix bytes: " << n * n * sizeof(double)
                  << " | Solve: " << elapsed.count() << " ms"
                  << " | Iterations: " << iterations << " | Residual: " << residualNorm
                  << " | Max error: " << maxError << " | " << (passed ? "PASS" : "FAIL") << '\n';
        return passed ? 0 : 1;
    }

    std::cout << "Technology = Sequential\n";
    std::cout << "Timing scope = CG solve only (single measurement)\n";
    std::cout << "Comparison baseline = Sequential time for this matrix size\n";
    std::cout << "Matrix size = " << n << " x " << n << '\n';
    std::cout << "Iterations = " << iterations << '\n';
    std::cout << "Converged = " << (converged ? "Yes" : "No") << '\n';
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Time taken = " << elapsed.count() << " ms\n";

    const std::size_t valuesToPrint = std::min(n, std::size_t{ 5 });
    for (std::size_t i = 0; i < valuesToPrint; ++i) {
        std::cout << "x" << i + 1 << " = " << x[i] << '\n';
    }

    std::cout << std::scientific;
    std::cout << "Residual norm = " << residualNorm << '\n';
    std::cout << "Maximum solution error = " << maxError << '\n';

    return converged ? 0 : 1;
}

int main(int argc, char** argv) {
    const std::string_view option = argc > 1 ? argv[1] : "--suite";
    int first = 1;
    int last = datasetCount;
    if (argc == 3 && option == "--dataset" && parseDatasetId(argv[2], first)) {
        last = first;
    } else if (argc != 1 && (argc != 2 || option != "--suite")) {
        std::cerr << "Usage: Sequential [--suite | --dataset 1..100]\n";
        return 1;
    }

    std::cout << "Sequential Conjugate Gradient (solve only)\n";
    int status = 0;
    for (int id = first; id <= last; ++id) {
        status |= runSequential(matrixSizeFor(id), id);
    }
    return status;
}
