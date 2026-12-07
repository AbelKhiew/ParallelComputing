#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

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

Matrix makeMatrix(std::size_t n) {
    Matrix A(n, Vector(n, 0.0));

    // Symmetric positive definite matrix.
    for (std::size_t i = 0; i < n; ++i) {
        A[i][i] = 4.0;

        if (i + 1 < n) {
            A[i][i + 1] = -1.0;
            A[i + 1][i] = -1.0;
        }
    }

    return A;
}

bool conjugateGradient(const Matrix& A, const Vector& b, Vector& x,
    double tolerance, int maxIterations, int& iterations) {
    const Vector Ax = multiply(A, x);
    Vector r(b.size());

    // Start with the residual r = b - Ax.
    for (std::size_t i = 0; i < b.size(); ++i) {
        r[i] = b[i] - Ax[i];
    }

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

int main() {
    constexpr std::size_t n = 1024;  // Try 1024 or 2048.
    constexpr double tolerance = 1e-10;
    constexpr int maxIterations = 100;
    static_assert(n > 0, "The problem size must be greater than zero.");

    const Matrix A = makeMatrix(n);

    // Set the known solution to [1, 1, ..., 1] and calculate b = A * expected.
    const Vector expected(n, 1.0);
    const Vector b = multiply(A, expected);
    Vector x(n, 0.0);

    int iterations = 0;

    const auto start = std::chrono::steady_clock::now();
    const bool converged =
        conjugateGradient(A, b, x, tolerance, maxIterations, iterations);
    const auto end = std::chrono::steady_clock::now();

    const std::chrono::duration<double, std::milli> elapsed = end - start;

    // Check the computed solution after timing the solver.
    Vector residual = multiply(A, x);
    double maxError = 0.0;

    for (std::size_t i = 0; i < n; ++i) {
        residual[i] = b[i] - residual[i];
        maxError = std::max(maxError, std::abs(x[i] - expected[i]));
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
    std::cout << "Residual norm = " << std::sqrt(dot(residual, residual)) << '\n';
    std::cout << "Maximum solution error = " << maxError << '\n';

    return converged ? 0 : 1;
}