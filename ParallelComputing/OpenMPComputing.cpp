#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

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
};

struct Check
{
    double residual, maxError;
    bool passed;
};

constexpr double tolerance = 1e-10;
constexpr double toleranceSquared = tolerance * tolerance;
constexpr int maxIterations = 100;

// ======================================================
// Generate SPD matrix and right-hand side
// ======================================================
static Problem makeProblem(int n)
{
    Problem problem
    {
        n,
        vector<double>(static_cast<size_t>(n) * n),
        vector<double>(n),
        vector<double>(n)
    };

    // Same matrix as the group's sequential, MPI and CUDA solvers.
    for (int i = 0; i < n; ++i)
    {
        const size_t row = static_cast<size_t>(i) * n;
        problem.A[row + i] = 4.0;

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

        r2 += r * r;

        finite = finite && isfinite(x[i]);

        error = max(error, abs(x[i] - a.expected[i]));

    }

    double residual = sqrt(r2);

    return { residual,error,finite && isfinite(residual) && residual <= tolerance };
}

// ======================================================
// Parallel dot product and matrix-vector multiplication
// ======================================================
static double dotProduct(const vector<double>& a, const vector<double>& b, int n)
{
    double sum = 0.0;

#pragma omp parallel for reduction(+:sum) schedule(static)
    for (int i = 0; i < n; ++i)
    {
        sum += a[i] * b[i];
    }

    return sum;

}

static void matrixVectorMultiply(const Problem& a, const vector<double>& p, vector<double>& q)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < a.n; ++i)
    {
        double sum = 0.0;
        const size_t row = static_cast<size_t>(i) * a.n;

        for (int j = 0; j < a.n; ++j)
        {
            sum += a.A[row + j] * p[j];
        }

        q[i] = sum;
    }
}

// ======================================================
// V1 - parallel for and reduction
// ======================================================
static Result CGM_V1(const Problem& a, vector<double>& x)
{
    const int n = a.n;
    Result result;

#pragma omp parallel
    {
#pragma omp single
        {
            result.threads = omp_get_num_threads();
        }
    }

    vector<double> r(n), p(n), q(n);
    // Compute r = b - A*x inside the timed solver, as in the group baseline.
    matrixVectorMultiply(a, x, q);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
    {
        r[i] = a.b[i] - q[i];
        p[i] = r[i];
    }

    double old = dotProduct(r, r, n);

    if (!isfinite(old))
    {
        result.breakdown = true;
        return result;
    }

    if (old <= toleranceSquared)
    {
        return result;
    }

    for (int k = 0; k < maxIterations; ++k)
    {
        matrixVectorMultiply(a, p, q);
        const double denom = dotProduct(p, q, n);

        if (!isfinite(denom) || denom <= 0.0)
        {
            result.breakdown = true;
            break;
        }

        const double alpha = old / denom;

        if (!isfinite(alpha))
        {
            result.breakdown = true;
            break;
        }

#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
        {
            x[i] += alpha * p[i];
            r[i] -= alpha * q[i];
        }

        const double next = dotProduct(r, r, n);
        result.iterations = k + 1;

        if (!isfinite(next))
        {
            result.breakdown = true;
            break;
        }

        if (next <= toleranceSquared)
        {
            break;
        }

        const double beta = next / old;

        if (!isfinite(beta))
        {
            result.breakdown = true;
            break;
        }

#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
        {
            p[i] = r[i] + beta * p[i];
        }

        old = next;

    }

    return result;

}

// ======================================================
// V2 - persistent parallel region and loop fusion
// ======================================================
static Result CGM_V2(const Problem& problem, vector<double>& x)
{
    const vector<double>& A = problem.A;
    const vector<double>& b = problem.b;
    const int n = problem.n;
    Result result;
    vector<double> r(n), p(n), q(n);
    double rsOld = 0.0;

    double denominator = 0.0, rsNew = 0.0;
    double alpha = 0.0, beta = 0.0;
    int iterations = 0;
    bool stop = false, failed = false;

#pragma omp parallel
    {
#pragma omp single
        {
            result.threads = omp_get_num_threads();
        }

        // Initial residual and squared norm, fused in the same thread team.
#pragma omp for reduction(+:rsOld) schedule(static)
        for (int i = 0; i < n; ++i)
        {
            double sum = 0.0;
            const size_t row = static_cast<size_t>(i) * n;

            for (int j = 0; j < n; ++j)
            {
                sum += A[row + j] * x[j];
            }

            r[i] = b[i] - sum;
            p[i] = r[i];
            rsOld += r[i] * r[i];
        }

#pragma omp single
        {
            failed = !isfinite(rsOld);
            stop = failed || rsOld <= toleranceSquared;
        }

        // Each thread sees the same stop flag after the single barrier.
        for (int k = 0; k < maxIterations; ++k)
        {
            if (stop)
            {
                break;
            }

            // single has an implicit barrier: reset before reduction.
#pragma omp single
            {
                denominator = 0.0;
                rsNew = 0.0;
            }

            // Fuse q = A*p and denominator = p^T*q.
#pragma omp for reduction(+:denominator) schedule(static)
            for (int i = 0; i < n; ++i)
            {
                double sum = 0.0;
                size_t row = static_cast<size_t>(i) * n;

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
                    failed = true;
                    stop = true;
                }

                else
                {
                    alpha = rsOld / denominator;

                    if (!isfinite(alpha))
                    {
                        failed = true;
                        stop = true;
                    }
                }
            }

            if (stop)
            {
                break;
            }

            // Fuse solution update, residual update and residual norm.
#pragma omp for reduction(+:rsNew) schedule(static)
            for (int i = 0; i < n; ++i)
            {
                x[i] += alpha * p[i];
                r[i] -= alpha * q[i];
                rsNew += r[i] * r[i];
            }

#pragma omp single
            {
                iterations = k + 1;

                if (!isfinite(rsNew))
                {
                    failed = true;
                    stop = true;
                }

                else if (rsNew <= toleranceSquared)
                {
                    stop = true;
                }

                else
                {
                    beta = rsNew / rsOld;
                    rsOld = rsNew;

                    if (!isfinite(beta))
                    {
                        failed = true;
                        stop = true;
                    }
                }
            }

            if (stop)
            {
                break;
            }

#pragma omp for schedule(static)
            for (int i = 0; i < n; ++i)
            {
                p[i] = r[i] + beta * p[i];
            }

            // Implicit barrier: all p elements ready before next iteration.
        }
    }

    return { iterations, result.threads, failed };
}

// ======================================================
// V3 - manual SPMD and padded partial sums
// ======================================================
// A 64-byte alignment is a common cache-line size, not a hardware guarantee.
struct alignas(64) Partial
{
    double value = 0.0;
};

static Result CGM_V3(const Problem& a, vector<double>& x)
{
    const int n = a.n;
    vector<double> r(n), p(n), q(n);
    vector<Partial> partial(omp_get_max_threads());
    Result result;
    double old = 0.0, alpha = 0.0, beta = 0.0;
    bool stop = false;

#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int team = omp_get_num_threads();

        // Explicit contiguous partition, valid even when n < team.
        const int begin = static_cast<int>(static_cast<long long>(n) * tid / team);
        const int end = static_cast<int>(static_cast<long long>(n) * (tid + 1) / team);
        double local = 0.0;

        for (int i = begin; i < end; ++i)
        {
            double sum = 0.0;
            const size_t row = static_cast<size_t>(i) * n;

            for (int j = 0; j < n; ++j)
            {
                sum += a.A[row + j] * x[j];
            }

            r[i] = a.b[i] - sum;
            p[i] = r[i];
            local += r[i] * r[i];
        }

        partial[tid].value = local;

#pragma omp barrier
#pragma omp single
        {
            result.threads = team;

            for (int t = 0; t < team; ++t)
            {
                old += partial[t].value;
            }

            if (!isfinite(old))
            {
                result.breakdown = true;
                stop = true;
            }

            else if (old <= toleranceSquared)
            {
                stop = true;
            }

        }

        if (!stop)
        {
            for (int k = 0; k < maxIterations; ++k)
            {
                local = 0.0;

                for (int i = begin; i < end; ++i)
                {
                    double sum = 0.0;
                    const size_t row = static_cast<size_t>(i) * n;

                    for (int j = 0; j < n; ++j) sum += a.A[row + j] * p[j];
                    q[i] = sum;
                    local += p[i] * sum;
                }

                partial[tid].value = local;

#pragma omp barrier
#pragma omp single
                {
                    double denom = 0.0;

                    for (int t = 0; t < team; ++t)
                    {
                        denom += partial[t].value;
                    }

                    if (!isfinite(denom) || denom <= 0.0)
                    {
                        result.breakdown = true;
                        stop = true;
                    }

                    else
                    {
                        alpha = old / denom;

                        if (!isfinite(alpha))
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

                local = 0.0;

                for (int i = begin; i < end; ++i)
                {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * q[i];
                    local += r[i] * r[i];
                }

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
                        stop = true;
                    }

                    else
                    {
                        beta = next / old;
                        old = next;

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

                for (int i = begin; i < end; ++i)
                {
                    p[i] = r[i] + beta * p[i];
                }

#pragma omp barrier
            }
        }
    }

    return result;
}

// Choose the solver using a normal switch statement.
// ======================================================
// Timing and solver selection
// ======================================================
static const char* versionName(int version)
{
    switch (version)
    {
    case 1:
    {
        return "V1-basic";
    }

    case 2:
    {
        return "V2-fused";
    }

    case 3:
    {
        return "V3-SPMD";
    }

    default:
    {
        return "Unknown";
    }
    }
}

struct Measurement
{
    Result result;
    Check check;
    double seconds;
    vector<double> firstValues;
};

static Measurement measure(int version, const Problem& problem, int threads)
{
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    vector<double> x(problem.n, 0.0);
    const double start = omp_get_wtime();
    Result result;

    switch (version)
    {
    case 1:
    {
        result = CGM_V1(problem, x);
        break;
    }

    case 2:
    {
        result = CGM_V2(problem, x);
        break;
    }

    case 3:
    {
        result = CGM_V3(problem, x);
        break;
    }

    default:
    {
        throw invalid_argument("Invalid solver version.");
    }
    }

    const double seconds = omp_get_wtime() - start;
    Check check = verify(problem, x);
    check.passed = check.passed && !result.breakdown && check.maxError <= 1e-5;
    vector<double> firstValues(x.begin(), x.begin() + min(problem.n, 5));
    return { result, check, seconds, firstValues };
}

static double median(vector<double> times)
{
    sort(times.begin(), times.end());
    const size_t m = times.size() / 2;
    return times.size() % 2 ? times[m] : (times[m - 1] + times[m]) / 2.0;
}

// ======================================================
// Console formatting (outside the timed solver)
// ======================================================
static void printLine(char symbol = '-', int width = 88)
{
    cout << string(width, symbol) << '\n';
}

static void printTitle(const string& title)
{
    cout << '\n';
    printLine('=');
    cout << title << '\n';
    printLine('=');
    cout << "Tolerance: " << scientific << setprecision(1) << tolerance
        << "   |   Max iterations: " << maxIterations << '\n';
    cout << "Expected solution: all ones   |   Initial guess: all zeros\n";
    cout << defaultfloat;
}

static void printResultHeader(int n, int threads)
{
    cout << '\n';
    printLine();
    cout << "Matrix: " << n << " x " << n
        << "   |   Requested threads: " << threads << '\n';
    printLine();
    cout << left << setw(12) << "Version"
        << right << setw(9) << "Threads" << setw(8) << "Iters"
        << setw(17) << "Residual norm" << setw(17) << "Max error"
        << setw(15) << "Time (ms)" << setw(10) << "Status" << '\n';
    printLine();
}

static void printResult(int version, const Measurement& m)
{
    cout << left << setw(12) << versionName(version)
        << right << setw(9) << m.result.threads
        << setw(8) << m.result.iterations
        << scientific << setprecision(8)
        << setw(17) << m.check.residual
        << setw(17) << m.check.maxError
        << fixed << setprecision(6)
        << setw(15) << m.seconds * 1000.0
        << setw(10) << (m.check.passed ? "PASS" : "FAIL") << '\n';

    cout << "  Solution (first " << m.firstValues.size() << "):\n    ";

    for (double value : m.firstValues)
    {
        cout << fixed << setprecision(12) << value << ' ';
    }

    cout << defaultfloat << "\n\n";
}

static void validate(int n, int threads)
{
    if (n < 1 || n > 8192 || threads < 1 || threads > 256)
    {
        throw invalid_argument("N must be 1..8192 and threads 1..256.");
    }
}

// Compare all three OpenMP versions on exactly the same input.
// ======================================================
// Run all OpenMP versions
// ======================================================
// Shared display routine: both modes run the same three solvers.
static void runComparison(int n, int threads, int& completed, int& passed)
{
    validate(n, threads);
    const Problem problem = makeProblem(n);
    printResultHeader(n, threads);
    const int before = passed;

    for (int version = 1; version <= 3; ++version)
    {
        measure(version, problem, threads); // warm-up outside reported measurement
        const Measurement m = measure(version, problem, threads);
        printResult(version, m);
        ++completed;

        if (m.check.passed)
        {
            ++passed;
        }
    }

    cout << "Group result: " << passed - before << " / 3 passed\n";
    printLine();
}

static void printSummary(const string& title, int expected, int completed, int passed)
{
    cout << '\n';
    printLine('=');
    cout << title << '\n';
    printLine();
    cout << "Total tests : " << expected << '\n'
        << "Passed      : " << passed << '\n'
        << "Failed      : " << completed - passed << '\n'
        << "Not run     : " << expected - completed << '\n';
    printLine('=');
}

int AssgnOpenMP(int n, int threads)
{
    int completed = 0, passed = 0;

    try
    {
        printTitle("OPENMP CGM | PROGRAM OUTPUT");
        runComparison(n, threads, completed, passed);
        printSummary("PROGRAM SUMMARY", 3, completed, passed);
        return passed == 3 ? 0 : 1;
    }

    catch (const exception& e)
    {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}

// ======================================================
// Correctness test: 5 sizes x 3 thread counts x 3 solvers
// ======================================================
int testOpenMP()
{
    int completed = 0, passed = 0;
    const int total = 45;
    printTitle("OPENMP CGM | CORRECTNESS TESTING");
    cout << "Matrix sizes: 1, 3, 17, 128, 1024   |   Threads: 1, 2, 4\n";
    cout << "Versions: V1-basic, V2-fused, V3-SPMD\n";

    for (int n : {1, 3, 17, 128, 1024})
    {
        for (int threads : {1, 2, 4})
        {
            try
            {
                runComparison(n, threads, completed, passed);
            }

            catch (const exception& e)
            {
                cerr << "Error (N=" << n << ", threads=" << threads
                    << "): " << e.what() << '\n';
            }
        }
    }

    printSummary("CORRECTNESS TEST SUMMARY", total, completed, passed);
    cout << (passed == total ? "All OpenMP tests passed.\n" : "Some OpenMP tests did not pass.\n");
    return passed == total ? 0 : 1;
}

// sequentialMilliseconds: median time in ms of the group's matching sequential solver.
// Use 0 if unavailable; only one-thread scaling metrics will be reported.
// ======================================================
// Performance benchmark and CSV output
// ======================================================
int benchmarkOpenMP(int n, int maxThreads, int repeats, double sequentialMilliseconds)
{
    try
    {
        validate(n, maxThreads);

        if (repeats < 1 || repeats > 100 || !isfinite(sequentialMilliseconds) || sequentialMilliseconds < 0)
        {
            throw invalid_argument("Invalid repeat count or sequential time.");
        }

        const Problem problem = makeProblem(n);
        // Keep past runs: choose a new filename for this matrix size.
        const string base = "openmp_benchmark_" + to_string(n);
        string filename = base + ".csv";

        for (int run = 2; ifstream(filename).good(); ++run)
        {
            filename = base + "_" + to_string(run) + ".csv";
        }

        ofstream csv(filename);

        if (!csv)
        {
            throw runtime_error("Cannot open " + filename);
        }

        csv << "version,n,requested_threads,actual_threads,repeats,median_ms,min_ms,max_ms,one_thread_speedup,one_thread_efficiency_pct,group_sequential_ms,group_speedup,group_efficiency_pct,min_iterations,max_iterations,worst_residual_norm,worst_max_error,passed\n";

        csv << setprecision(15);
        vector<int> counts{ 1 };

        for (int t = 2; t <= maxThreads; t *= 2)
        {
            counts.push_back(t);
        }

        if (counts.back() != maxThreads)
        {
            counts.push_back(maxThreads);
        }

        bool ok = true;
        int passedCount = 0;
        const int total = 3 * static_cast<int>(counts.size());
        bool haveBest = false;
        double bestSeconds = 0.0;
        int bestVersion = 0, bestThreads = 0;
        const bool groupBaseline = sequentialMilliseconds > 0.0;
        const int tableWidth = groupBaseline ? 100 : 88;

        printTitle("OPENMP CGM | PERFORMANCE BENCHMARK");
        cout << "Matrix: " << n << " x " << n
            << "   |   Repeats: " << repeats << "   |   Warm-up: 1\n";
        cout << "Requested threads: ";

        for (int threads : counts)
        {
            cout << threads << ' ';
        }

        cout << "\nSpeedup / efficiency baseline: each version's own 1-thread median.\n";

        if (groupBaseline)
        {
            cout << "Group sequential baseline: " << fixed << setprecision(6)
                << sequentialMilliseconds << " ms\n";
        }

        else
        {
            cout << "Group sequential baseline: not supplied\n";
        }

        printLine('=', tableWidth);
        cout << left << setw(12) << "Version"
            << right << setw(8) << "Req."
            << setw(8) << "Actual"
            << setw(16) << "Median (ms)"
            << setw(14) << "Speedup (x)"
            << setw(14) << "Eff. (%)";

        if (groupBaseline)
        {
            cout << setw(18) << "Group speedup (x)";
        }

        cout << setw(10) << "Status" << '\n';
        printLine('-', tableWidth);

        for (int version = 1; version <= 3; ++version)
        {
            double oneThread = 0.0;

            for (int threads : counts)
            {
                const Measurement warm = measure(version, problem, threads);
                vector<double> times;
                Measurement m = warm;
                bool passed = warm.check.passed;
                int minIterations = maxIterations, maxObservedIterations = 0;
                double worstResidual = 0.0, worstError = 0.0;

                for (int i = 0; i < repeats; ++i)
                {
                    m = measure(version, problem, threads);
                    times.push_back(m.seconds);
                    minIterations = min(minIterations, m.result.iterations);
                    maxObservedIterations = max(maxObservedIterations, m.result.iterations);
                    worstResidual = isfinite(m.check.residual) ? max(worstResidual, m.check.residual) : m.check.residual;
                    worstError = max(worstError, m.check.maxError);
                    passed = passed && m.check.passed && m.result.threads == warm.result.threads;
                }

                const double seconds = median(times);

                if (threads == 1)
                {
                    oneThread = seconds;
                }

                const double scaling = seconds > 0 ? oneThread / seconds : 0.0;
                const double efficiency = 100.0 * scaling / m.result.threads;

                csv << versionName(version) << ',' << n << ',' << threads << ',' << m.result.threads << ','
                    << repeats << ',' << seconds * 1000.0 << ','
                    << *min_element(times.begin(), times.end()) * 1000.0 << ','
                    << *max_element(times.begin(), times.end()) * 1000.0 << ','
                    << scaling << ',' << efficiency << ',';

                if (sequentialMilliseconds > 0 && seconds > 0)
                {
                    const double speedup = sequentialMilliseconds / (seconds * 1000.0);
                    csv << sequentialMilliseconds << ',' << speedup << ',' << 100.0 * speedup / m.result.threads;
                }

                else
                {
                    csv << ",,"; // group baseline unavailable
                }

                csv << ',' << minIterations << ',' << maxObservedIterations << ','
                    << worstResidual << ',' << worstError << ',' << passed << '\n';

                cout << left << setw(12) << versionName(version)
                    << right << setw(8) << threads
                    << setw(8) << m.result.threads
                    << fixed << setprecision(6) << setw(16) << seconds * 1000.0
                    << setprecision(3) << setw(14) << scaling
                    << setw(14) << efficiency;

                if (groupBaseline)
                {
                    if (seconds > 0)
                    {
                        cout << setw(18) << sequentialMilliseconds / (seconds * 1000.0);
                    }

                    else
                    {
                        cout << setw(18) << "N/A";
                    }
                }

                cout << setw(10) << (passed ? "PASS" : "FAIL") << '\n';
                ok = ok && passed;

                if (passed)
                {
                    ++passedCount;

                    if (seconds > 0 && (!haveBest || seconds < bestSeconds))
                    {
                        haveBest = true;
                        bestSeconds = seconds;
                        bestVersion = version;
                        bestThreads = m.result.threads;
                    }
                }
            }

            printLine('-', tableWidth);
        }

        csv.close();

        if (!csv)
        {
            throw runtime_error("CSV write failed: " + filename);
        }

        cout << '\n';
        printLine('=');
        cout << "BENCHMARK SUMMARY | N = " << n << '\n';
        printLine();
        cout << "Configurations : " << total << '\n'
            << "Passed         : " << passedCount << '\n'
            << "Failed         : " << total - passedCount << '\n';

        if (haveBest)
        {
            cout << "Fastest passed : " << versionName(bestVersion)
                << " (" << bestThreads << " threads)\n";
            cout << "Best median    : " << fixed << setprecision(6)
                << bestSeconds * 1000.0 << " ms\n";
        }

        cout << "CSV saved      : " << filename << '\n';
        printLine('=');
        cout << defaultfloat;
        return ok ? 0 : 1;
    }

    catch (const exception& e)
    {
        cerr << e.what() << '\n';
        return 1;
    }
}

#include <iostream>
#include <omp.h>

using namespace std;

int AssgnOpenMP(int n, int threads);
int testOpenMP();
int benchmarkOpenMP(int n, int maxThreads, int repeats, double sequentialMilliseconds);

int main()
{
    // Program Output
    AssgnOpenMP(512, 4);
    AssgnOpenMP(1024, 4);

    // Correctness Testing
    testOpenMP();

    // Performance Benchmark
    benchmarkOpenMP(512, 8, 7, 0.0);
    benchmarkOpenMP(1024, 8, 7, 0.0);

    return 0;
}