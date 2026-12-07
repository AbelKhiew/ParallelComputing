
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
