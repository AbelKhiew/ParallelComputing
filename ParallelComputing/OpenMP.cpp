#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <stdexcept>
#include <sstream>
#include <limits>
#include <string>
#include <vector>
#include <omp.h>

using namespace std;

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

    // Same matrix as the group's sequential, MPI and CUDA solvers.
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

        r2 += r * r;

        finite = finite && isfinite(x[i]) && isfinite(r);

        error = max(error, abs(x[i] - a.expected[i]));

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
    if (n < 1 || n > datasetSizes[datasetCount / variantsPerSize - 1] || threads < 1 || threads > 256)
    {
        throw invalid_argument("N must be 1..8192 and threads 1..256.");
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

static double median(vector<double> times)
{
    sort(times.begin(), times.end());
    const size_t m = times.size() / 2;
    return times.size() % 2 ? times[m] : (times[m - 1] + times[m]) / 2.0;
}

// ======================================================
// Console output
// ======================================================
static void printLine(char symbol = '-', int width = 88)
{
    cout << string(width, symbol) << '\n';
}

static void printTitle(const string& title)
{
    cout << '\n';
    printLine('=');
    cout << "HYBRID OPENMP CGM | " << title << '\n';
    printLine('=');
    cout << "Tolerance: " << scientific << setprecision(1) << tolerance
        << "   |   Maximum iterations: " << maxIterations << '\n';
    cout << "Expected solution: all ones   |   Initial guess: all zeros\n";
    cout << defaultfloat;
}

static void printResultHeader()
{
    printLine();
    cout << right << setw(6) << "N" << setw(8) << "Req."
        << setw(8) << "Actual" << setw(7) << "Iters"
        << setw(16) << "Residual norm" << setw(16) << "Max error"
        << setw(15) << "Time (ms)" << setw(10) << "Status" << '\n';
    printLine();
}

static void printResult(int n, int threads, const Measurement& m)
{
    cout << right << setw(6) << n << setw(8) << threads
        << setw(8) << m.result.threads << setw(7) << m.result.iterations
        << scientific << setprecision(8)
        << setw(16) << m.check.residual << setw(16) << m.check.maxError
        << fixed << setprecision(6) << setw(15) << m.milliseconds
        << setw(10) << (m.check.passed ? "PASS" : "FAIL") << '\n';
    cout << "  Converged: " << (m.result.converged ? "Yes" : "No")
        << "   |   Solution (first " << m.firstValues.size() << "):" << '\n';
    cout << "    ";

    for (double value : m.firstValues)
    {
        cout << fixed << setprecision(12) << value << ' ';
    }

    cout << defaultfloat << "\n\n";
}

static void printSummary(const string& title, int total, int completed, int passed)
{
    printLine('=');
    cout << title << '\n';
    printLine();
    cout << "Total tests : " << total << '\n'
        << "Passed      : " << passed << '\n'
        << "Failed      : " << completed - passed << '\n'
        << "Not run     : " << total - completed << '\n';
    printLine('=');
}

int AssgnOpenMP(int n, int threads)
{
    try
    {
        validate(n, threads);
        const Problem problem = makeProblem(n);
        printTitle("PROGRAM OUTPUT");
        cout << "Matrix: " << n << " x " << n << "   |   Requested threads: " << threads << '\n';
        const Measurement warm = measure(problem, threads);
        Measurement m = measure(problem, threads);
        m.check.passed = warm.check.passed && m.check.passed;
        printResultHeader();
        printResult(n, threads, m);
        const bool passed = m.check.passed;
        printSummary("PROGRAM SUMMARY", 1, 1, passed ? 1 : 0);
        return passed ? 0 : 1;
    }

    catch (const exception& e)
    {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}

// ======================================================
// Correctness tests: six matrix sizes, four thread counts
// ======================================================
int testOpenMP()
{
    const vector<int> sizes{ 1, 3, 17, 128, 512, 1024 };
    const vector<int> counts{ 1, 2, 4, 8 };
    const int total = static_cast<int>(sizes.size() * counts.size());
    int completed = 0, passed = 0;
    printTitle("CORRECTNESS TESTING");
    cout << "Matrix sizes: 1, 3, 17, 128, 512, 1024   |   Threads: 1, 2, 4, 8\n";

    for (int n : sizes)
    {
        try
        {
            const Problem problem = makeProblem(n);
            cout << "\nMatrix: " << n << " x " << n << '\n';
            printResultHeader();

            for (int threads : counts)
            {
                try
                {
                    const Measurement warm = measure(problem, threads);
                    Measurement m = measure(problem, threads);
                    m.check.passed = m.check.passed && warm.check.passed;
                    printResult(n, threads, m);
                    ++completed;

                    if (m.check.passed)
                    {
                        ++passed;
                    }
                }

                catch (const exception& e)
                {
                    cerr << "Error (N=" << n << ", threads=" << threads << "): " << e.what() << '\n';
                }
            }
        }

        catch (const exception& e)
        {
            cerr << "Error (N=" << n << "): " << e.what() << '\n';
        }
    }

    printSummary("CORRECTNESS TEST SUMMARY", total, completed, passed);
    cout << (passed == total ? "All OpenMP tests passed.\n" : "Some OpenMP tests did not pass.\n");
    return passed == total ? 0 : 1;
}

// ======================================================
// Performance benchmark: one warm-up and repeated timed solves
// ======================================================
struct BenchmarkRow
{
    int requested, actual, minIterations, maxIterations;
    double medianMs, minMs, maxMs, residual, maxError;
    bool passed;
};

static BenchmarkRow benchmarkCase(const Problem& problem, int threads, int repeats)
{
    const Measurement warm = measure(problem, threads);
    BenchmarkRow row{ threads, warm.result.threads, maxIterations, 0, 0, 0, 0, 0, 0, warm.check.passed };
    vector<double> times;

    for (int i = 0; i < repeats; ++i)
    {
        const Measurement m = measure(problem, threads);
        times.push_back(m.milliseconds);
        row.minIterations = min(row.minIterations, m.result.iterations);
        row.maxIterations = max(row.maxIterations, m.result.iterations);
        row.residual = isfinite(m.check.residual) ? max(row.residual, m.check.residual)
            : numeric_limits<double>::infinity();
        row.maxError = isfinite(m.check.maxError) ? max(row.maxError, m.check.maxError)
            : numeric_limits<double>::infinity();
        row.passed = row.passed && m.check.passed && m.result.threads == row.actual;
    }

    row.medianMs = median(times);
    row.minMs = *min_element(times.begin(), times.end());
    row.maxMs = *max_element(times.begin(), times.end());
    return row;
}

static void printMetric(double value, int width)
{
    if (isfinite(value) && value > 0.0)
    {
        cout << fixed << setprecision(3) << setw(width) << value;
    }

    else
    {
        cout << setw(width) << "N/A";
    }
}

int benchmarkOpenMP(int n, int maxThreads, int repeats, double sequentialMilliseconds)
{
    try
    {
        validate(n, maxThreads);

        if (repeats < 1 || repeats > 100 || !isfinite(sequentialMilliseconds) || sequentialMilliseconds < 0.0)
        {
            throw invalid_argument("Invalid repeat count or sequential time.");
        }

        const Problem problem = makeProblem(n);
        vector<int> counts{ 1 };

        for (int t = 2; t <= maxThreads; t *= 2)
        {
            counts.push_back(t);
        }

        if (counts.back() != maxThreads)
        {
            counts.push_back(maxThreads);
        }

        const string base = "openmp_hybrid_benchmark_" + to_string(n);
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
        vector<BenchmarkRow> rows;
        printTitle("PERFORMANCE BENCHMARK");
        cout << "Matrix: " << n << " x " << n << "   |   Repeats: " << repeats << "   |   Warm-up: 1\n";
        cout << "Timing: CG solve only (ms). Input generation and verification excluded.\n";
        cout << "Scaling baseline: Hybrid OpenMP with 1 thread.\n";

        if (sequentialMilliseconds > 0.0)
        {
            cout << "Group sequential median: " << fixed << setprecision(6) << sequentialMilliseconds << " ms\n";
        }

        else
        {
            cout << "Displayed speedup and efficiency use the one-thread OpenMP baseline.\n";
            cout << "Speedup and efficiency vs. sequential = N/A without a matching baseline time.\n";
            cout << "Group sequential baseline: not supplied.\n";
        }

        printLine();
        cout << right << setw(6) << "Req." << setw(8) << "Actual"
            << setw(15) << "Median (ms)" << setw(15) << "Min (ms)" << setw(15) << "Max (ms)"
            << setw(12) << "Speedup" << setw(10) << "Eff. (%)" << setw(7) << "Status" << '\n';
        printLine();
        int passed = 0, bestThreads = 0;
        double oneThread = 0.0, bestMs = numeric_limits<double>::infinity();

        for (int threads : counts)
        {
            const BenchmarkRow row = benchmarkCase(problem, threads, repeats);
            rows.push_back(row);

            if (threads == 1 && row.passed)
            {
                oneThread = row.medianMs;
            }

            const double scaling = row.passed && row.medianMs > 0.0 ? oneThread / row.medianMs : 0.0;
            const double efficiency = 100.0 * scaling / row.actual;
            const double groupSpeedup = row.passed && row.medianMs > 0.0 ? sequentialMilliseconds / row.medianMs : 0.0;
            const double groupEfficiency = 100.0 * groupSpeedup / row.actual;
            cout << right << setw(6) << row.requested << setw(8) << row.actual
                << fixed << setprecision(6) << setw(15) << row.medianMs
                << setw(15) << row.minMs << setw(15) << row.maxMs;
            printMetric(scaling, 12);
            printMetric(efficiency, 10);
            cout << setw(7) << (row.passed ? "PASS" : "FAIL") << '\n';

            csv << "Hybrid," << n << ',' << row.requested << ',' << row.actual << ',' << repeats
                << ',' << row.medianMs << ',' << row.minMs << ',' << row.maxMs << ',';

            if (scaling > 0.0)
            {
                csv << scaling << ',' << efficiency;
            }

            else
            {
                csv << ',';
            }

            csv << ',';

            if (sequentialMilliseconds > 0.0)
            {
                csv << sequentialMilliseconds;
            }

            csv << ',';

            if (groupSpeedup > 0.0)
            {
                csv << groupSpeedup << ',' << groupEfficiency;
            }

            else
            {
                csv << ',';
            }

            csv << ',' << row.minIterations << ',' << row.maxIterations << ','
                << row.residual << ',' << row.maxError << ',' << row.passed << '\n';

            if (row.passed)
            {
                ++passed;

                if (row.medianMs > 0.0 && row.medianMs < bestMs)
                {
                    bestMs = row.medianMs;
                    bestThreads = row.actual;
                }
            }
        }

        printLine();
        cout << "\nNUMERICAL ACCURACY (worst measured values)\n";
        printLine();
        cout << right << setw(8) << "Req." << setw(8) << "Actual"
            << setw(12) << "Min iters" << setw(12) << "Max iters"
            << setw(19) << "Residual norm" << setw(19) << "Max error" << '\n';
        printLine();

        for (const BenchmarkRow& row : rows)
        {
            cout << right << setw(8) << row.requested << setw(8) << row.actual
                << setw(12) << row.minIterations << setw(12) << row.maxIterations
                << scientific << setprecision(8) << setw(19) << row.residual
                << setw(19) << row.maxError << '\n';
        }

        if (sequentialMilliseconds > 0.0)
        {
            cout << "\nGROUP BASELINE COMPARISON (user-supplied sequential median)\n";
            printLine();
            cout << right << setw(10) << "Threads" << setw(20) << "Sequential (ms)"
                << setw(20) << "OpenMP (ms)" << setw(16) << "Speedup (x)" << setw(16) << "Efficiency (%)" << '\n';
            printLine();

            for (const BenchmarkRow& row : rows)
            {
                const double speedup = row.passed && row.medianMs > 0.0 ? sequentialMilliseconds / row.medianMs : 0.0;
                cout << right << setw(10) << row.actual << fixed << setprecision(6)
                    << setw(20) << sequentialMilliseconds << setw(20) << row.medianMs;
                printMetric(speedup, 16);
                printMetric(100.0 * speedup / row.actual, 16);
                cout << '\n';
            }
        }

        csv.close();

        if (!csv)
        {
            throw runtime_error("CSV write failed: " + filename);
        }

        cout << '\n';
        printSummary("BENCHMARK SUMMARY", static_cast<int>(counts.size()), static_cast<int>(rows.size()), passed);

        if (bestThreads > 0)
        {
            cout << "Fastest observed: " << bestThreads << " threads\n";
            cout << "Best median     : " << fixed << setprecision(6) << bestMs << " ms\n";
        }

        cout << "CSV saved       : " << filename << '\n';
        printLine('=');
        cout << defaultfloat;
        return passed == static_cast<int>(counts.size()) ? 0 : 1;
    }

    catch (const exception& e)
    {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}

// ======================================================
// Input validation and main menu (outside all solve timers)
// ======================================================
static int runDatasetBenchmark(int first, int last, int threads)
{
    cout << "OpenMP Conjugate Gradient (solve only) | Threads: " << threads << '\n';
    int status = 0;
    for (int id = first; id <= last; ++id)
    {
        const int n = matrixSizeFor(id);
        validate(n, threads);
        const Problem problem = makeProblem(n, diagonalFor(id));
        const Measurement m = measure(problem, threads);
        const bool passed = m.check.passed && m.check.maxError <= tolerance;
        cout << defaultfloat << setprecision(8)
             << "Dataset " << id << " | " << n << " x " << n
             << " | Matrix bytes: " << problem.A.size() * sizeof(double)
             << " | Solve: " << m.milliseconds << " ms"
             << " | Threads: " << m.result.threads << " | Iterations: " << m.result.iterations
             << " | Residual: " << m.check.residual << " | Max error: " << m.check.maxError
             << " | " << (passed ? "PASS" : "FAIL") << '\n';
        status |= passed ? 0 : 1;
    }
    return status;
}

int main(int argc, char** argv)
{
    if (argc == 2 && string_view(argv[1]) == "--test")
    {
        return testOpenMP();
    }

    if (argc == 2 && string_view(argv[1]) == "--demo")
    {
        int status = AssgnOpenMP(512, 4);
        status |= testOpenMP();
        status |= benchmarkOpenMP(512, 8, 7, 0.0);
        return status;
    }

    // Also accept the positional thread count used by the earlier suite commands.
    char threadsOption[] = "--threads";
    vector<char*> arguments;
    if ((argc == 3 && string_view(argv[1]) == "--suite" && string_view(argv[2]) != "--threads")
        || (argc == 4 && string_view(argv[1]) == "--dataset" && string_view(argv[3]) != "--threads"))
    {
        arguments.assign(argv, argv + argc - 1);
        arguments.push_back(threadsOption);
        arguments.push_back(argv[argc - 1]);
        argv = arguments.data();
        argc = static_cast<int>(arguments.size());
    }

    int first = 1, last = datasetCount, threads = 4;
    bool datasetSelected = false, threadCountSelected = false, valid = true;
    for (int i = 1; valid && i < argc; ++i)
    {
        const string_view option = argv[i];
        if (!datasetSelected && option == "--suite")
        {
            datasetSelected = true;
        }
        else if (!datasetSelected && option == "--dataset" && i + 1 < argc)
        {
            valid = parseDatasetId(argv[++i], first);
            last = first;
            datasetSelected = true;
        }
        else if (!threadCountSelected && option == "--threads" && i + 1 < argc)
        {
            const string_view value = argv[++i];
            const auto parsed = from_chars(value.data(), value.data() + value.size(), threads);
            valid = parsed.ec == errc{} && parsed.ptr == value.data() + value.size()
                && threads >= 1 && threads <= 256;
            threadCountSelected = true;
        }
        else
        {
            valid = false;
        }
    }

    if (!valid)
    {
        cerr << "Usage: OpenMP [--suite | --dataset 1..100] [--threads 1..256]\n"
             << "       OpenMP --test | --demo\n";
        return 1;
    }

    try
    {
        return runDatasetBenchmark(first, last, threads);
    }
    catch (const exception& e)
    {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
