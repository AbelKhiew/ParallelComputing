#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <limits>
#include <string>
#include <vector>
#include <omp.h>

#ifndef _OPENMP
#error OpenMP is not enabled. Compile with /openmp (MSVC) or -fopenmp (GCC).
#endif

using namespace std;

struct Problem
{
    int n;
    vector<double> A, b, expected;
};

struct Result
{
    int iterations = 0;
    int threads = 1;
    bool breakdown = false;
    bool converged = false;
};

struct Check
{
    double residual, maxError;
    bool passed;
};

constexpr double tolerance = 1e-10;
constexpr double toleranceSquared = tolerance * tolerance;
constexpr int maxIterations = 100;

// Shared dataset mapping: identical to the MPI implementation.
constexpr int datasetSizes[] =
{
    6, 12, 64, 128, 256, 512, 1024, 2048, 4096, 8196
};
constexpr int variantsPerSize = 10;
constexpr int datasetCount = static_cast<int>(sizeof(datasetSizes) / sizeof(datasetSizes[0]))
* variantsPerSize;

static int matrixSizeFor(int datasetId)
{
    return datasetSizes[(datasetId - 1) / variantsPerSize];
}

static double diagonalFor(int datasetId)
{
    const int variantId = (datasetId - 1) % variantsPerSize + 1;

    return 4.0 + (variantId - 1) / 128.0;
}

// ======================================================
// Generate SPD matrix and right-hand side
// ======================================================
static Problem makeProblem(int n, double diagonal = 4.0)
{
    Problem problem
    {
        n,
        vector<double>(static_cast<size_t>(n) * n),
        vector<double>(n),
        vector<double>(n)
    };

    // Generate the same matrix as the group MPI implementation.
    for (int i = 0; i < n; ++i)
    {
        const size_t row = static_cast<size_t>(i) * n;
        problem.A[row + i] = diagonal;

        if (i > 0)
        {
            problem.A[row + i - 1] = -1.0;
        }

        if (i + 1 < n)
        {
            problem.A[row + i + 1] = -1.0;
        }

        problem.expected[i] = 1.0;
    }

    // Generate a common right-hand side outside the timed solver.
    for (int i = 0; i < n; ++i)
    {
        double sum = 0.0;
        const size_t row = static_cast<size_t>(i) * n;

        for (int j = 0; j < n; ++j)
        {
            sum += problem.A[row + j] * problem.expected[j];
        }

        problem.b[i] = sum;
    }

    return problem;
}

// ======================================================
// Verify the numerical result
// ======================================================
static Check verify(const Problem& a, const vector<double>& x)
{
    double r2 = 0.0, error = 0.0;
    bool finite = true;

    for (int i = 0; i < a.n; ++i)
    {
        // Independent accumulation with extended precision where available.
        long double ax = 0.0L;
        const size_t row = static_cast<size_t>(i) * a.n;

        for (int j = 0; j < a.n; ++j)
        {
            ax += static_cast<long double>(a.A[row + j]) * x[j];
        }

        double r = static_cast<double>(a.b[i] - ax);
        double elementError = abs(x[i] - a.expected[i]);

        if (!isfinite(x[i]) || !isfinite(r) || !isfinite(elementError))
        {
            finite = false;
            r2 = numeric_limits<double>::infinity();
            error = numeric_limits<double>::infinity();
        }

        else
        {
            r2 += r * r;
            error = max(error, elementError);
        }

    }

    double residual = sqrt(r2);

    return { residual,error,finite && isfinite(residual) && residual <= tolerance };
}

// ======================================================
// Hybrid CGM: one persistent thread team
// ======================================================
// Separate partial sums to mitigate false sharing on common 64-byte cache lines.
struct alignas(64) Partial
{
    double value = 0.0;
};

static Result CGM_Hybrid(const Problem& problem, vector<double>& x)
{
    const int n = problem.n;
    const vector<double>& A = problem.A;
    const vector<double>& b = problem.b;
    vector<double> r(n), p(n), q(n);
    vector<Partial> partial(omp_get_max_threads());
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
            const size_t row = static_cast<size_t>(i) * n;
            double ax = 0.0;

            for (int j = 0; j < n; ++j)
            {
                ax += A[row + j] * x[j];
            }

            r[i] = b[i] - ax;
            p[i] = r[i];
            rr += r[i] * r[i];
        }

#pragma omp single
        {
            result.threads = team;
            result.breakdown = !isfinite(rr);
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
                const size_t row = static_cast<size_t>(i) * n;
                double sum = 0.0;

                for (int j = 0; j < n; ++j)
                {
                    sum += A[row + j] * p[j];
                }

                q[i] = sum;
                denominator += p[i] * sum;
            }

#pragma omp single
            {
                if (!isfinite(denominator) || denominator <= 0.0)
                {
                    result.breakdown = true;
                    stop = true;
                }

                else
                {
                    alpha = rr / denominator;

                    if (!isfinite(alpha))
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

                if (!isfinite(next))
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

                    if (!isfinite(beta))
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

// ======================================================
// Timing and correctness verification
// ======================================================
struct Measurement
{
    Result result;
    Check check;
    double milliseconds;
    vector<double> firstValues;
};

static void validate(int n, int threads)
{
    if (n < 1 || n > 8196 || threads < 1 || threads > 256)
    {
        throw invalid_argument("N must be 1..8196 and threads 1..256.");
    }
}

static Measurement measure(const Problem& problem, int threads)
{
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    vector<double> x(problem.n, 0.0);

    // Only the CG solve is timed, including its internal workspace allocation.
    const double start = omp_get_wtime();
    Result result = CGM_Hybrid(problem, x);
    const double milliseconds = (omp_get_wtime() - start) * 1000.0;

    Check check = verify(problem, x);
    check.passed = check.passed && result.converged && !result.breakdown
        && check.maxError <= tolerance && result.threads == threads
        && isfinite(milliseconds) && milliseconds >= 0.0;
    vector<double> firstValues(x.begin(), x.begin() + min(problem.n, 5));
    return { result, check, milliseconds, firstValues };
}

// ======================================================
// Result output and dataset execution
// ======================================================
static void printResult(int n, int threads, const Measurement& m)
{
    cout << "Technology = OpenMP\n";
    cout << "OpenMP model = Hybrid (SPMD and loop parallelism)\n";
    cout << "Requested threads = " << threads << '\n';
    cout << "Actual threads = " << m.result.threads << '\n';
    cout << "Tolerance = " << scientific << setprecision(1) << tolerance << '\n';
    cout << "Maximum iterations = " << maxIterations << '\n';
    cout << "Timing scope = CG solve only (single measurement)\n";
    cout << "Matrix size = " << n << " x " << n << '\n';
    cout << "Iterations = " << m.result.iterations << '\n';
    cout << "Converged = " << (m.result.converged ? "Yes" : "No") << '\n';
    cout << "Time taken = " << fixed << setprecision(6) << m.milliseconds << " ms\n";

    for (size_t i = 0; i < m.firstValues.size(); ++i)
    {
        cout << "x" << i + 1 << " = " << m.firstValues[i] << '\n';
    }

    cout << "Residual norm = " << scientific << setprecision(8) << m.check.residual << '\n';
    cout << "Maximum solution error = " << m.check.maxError << '\n';
    cout << "Result = " << (m.check.passed ? "PASS" : "FAIL") << "\n\n";
    cout << defaultfloat;
}

static int runOpenMP(int n, int threads, int datasetId = 0)
{
    validate(n, threads);
    const double diagonal = datasetId ? diagonalFor(datasetId) : 4.0;
    const Problem problem = makeProblem(n, diagonal);
    const Measurement m = measure(problem, threads);

    if (datasetId)
    {
        // Same CSV column order as MPI, with threads instead of ranks.
        cout << defaultfloat << setprecision(12)
            << datasetId << ',' << n << ','
            << static_cast<size_t>(n) * n * sizeof(double) << ','
            << "openmp-hybrid," << m.result.threads << ','
            << m.milliseconds << ',' << m.result.iterations << ','
            << m.check.residual << ',' << m.check.maxError << ','
            << (m.check.passed ? "PASS" : "FAIL") << '\n';
    }

    else
    {
        printResult(n, threads, m);
    }

    if (m.result.threads != threads)
    {
        cerr << "Thread mismatch: requested " << threads
            << ", actual " << m.result.threads << '\n';
    }

    return m.check.passed ? 0 : 1;
}

// Optional correctness tests; not part of the timed dataset suite.
static int testOpenMP()
{
    const int sizes[] = { 1, 3, 17, 128, 512, 1024 };
    const int counts[] = { 1, 2, 4, 8 };
    int total = 0, passed = 0;

    cout << "========================================================\n";
    cout << "OPENMP CORRECTNESS TESTING\n";
    cout << "========================================================\n\n";

    for (int n : sizes)
    {
        const Problem problem = makeProblem(n);

        for (int threads : counts)
        {
            const Measurement m = measure(problem, threads);
            ++total;

            if (m.check.passed)
            {
                ++passed;
            }

            else
            {
                cout << "FAILED TEST " << total << '\n';
                printResult(n, threads, m);
            }
        }
    }

    cout << "Total tests = " << total << '\n';
    cout << "Passed = " << passed << '\n';
    cout << "Failed = " << total - passed << '\n';
    cout << "Result = " << (passed == total ? "PASS" : "FAIL") << "\n\n";

    return passed == total ? 0 : 1;
}

static int parseNumber(const string& text, int maximum)
{
    size_t used = 0;
    const int value = stoi(text, &used);

    if (used != text.size() || value < 1 || value > maximum)
    {
        throw invalid_argument("Number outside the allowed range.");
    }

    return value;
}

// ======================================================
// Command-line interface for group experiments
// ======================================================
int main(int argc, char* argv[])
{
    try
    {
        int n = 512, threads = 4;
        int first = 0, last = 0;
        const string option = argc > 1 ? argv[1] : "";

        if (option == "--test" && argc == 2)
        {
            return testOpenMP();
        }

        if (option == "--suite" && (argc == 2 || argc == 3))
        {
            first = 1;
            last = datasetCount;

            if (argc == 3)
            {
                threads = parseNumber(argv[2], 256);
            }
        }

        else if (option == "--dataset" && (argc == 3 || argc == 4))
        {
            first = parseNumber(argv[2], datasetCount);
            last = first;

            if (argc == 4)
            {
                threads = parseNumber(argv[3], 256);
            }
        }

        else if (argc == 2 || argc == 3)
        {
            n = parseNumber(option, datasetSizes[datasetCount / variantsPerSize - 1]);

            if (argc == 3)
            {
                threads = parseNumber(argv[2], 256);
            }
        }

        else if (argc != 1)
        {
            throw invalid_argument("Invalid command-line arguments.");
        }

        if (first == 0)
        {
            return runOpenMP(n, threads);
        }

        cout << "dataset_id,n,matrix_bytes,implementation,threads,solve_ms,iterations,residual_norm,max_error,passed\n";
        int status = 0;

        for (int id = first; id <= last; ++id)
        {
            status |= runOpenMP(matrixSizeFor(id), threads, id);
        }

        return status;
    }

    catch (const exception& e)
    {
        cerr << "Error: " << e.what() << '\n';
        cerr << "Usage: OpenMP [matrix-size [threads]]\n";
        cerr << "       OpenMP --suite [threads]\n";
        cerr << "       OpenMP --dataset ID [threads]\n";
        cerr << "       OpenMP --test\n";
        return 1;
    }
}
