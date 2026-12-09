# Public-dataset Conjugate Gradient benchmark

The four executables read one common sparse matrix and right-hand side at a time. The Python runner reads the upstream Matrix Market files and serializes them as little-endian CSR for the executables. The matrix coefficients come from SuiteSparse. The supplied candidate catalogue is a shortlist, with final eligibility still subject to archive, RHS, measured size and redistribution checks.

## Build and smoke test

Use x64 Developer PowerShell with MS-MPI and the MS-MPI SDK. The CUDA build also needs the CUDA Toolkit and targets the RTX 4050 by default. Use Python 3.11 or newer.

```powershell
cd ExternalBenchmark
python -m pip install -r requirements.txt
.\build.ps1
python benchmark.py run smoke-manifest.json smoke-results.jsonl --upstream --cpu-only --trials 1 --allow-manufactured-rhs --only sequential openmp-4 mpi-spmd-1 mpi-spmd-4 mpi-master-worker-4
python benchmark.py plot smoke-results.jsonl smoke-plots
```

The smoke archive contains a real stiffness matrix but no published right-hand side. The explicit smoke option uses the supplied matrix to compute the right-hand side for a known all-ones solution. Use that option in the assessed benchmark only if the tutor accepts this verification method. The default requires a published vector in the archive. Adjust the per-dataset `rhs_member` basename in the manifest if the upstream name differs from `<matrix>_b.mtx`.

## Final manifest and run

For each approved archive, record its upstream dataset page, verified redistribution terms, compressed and Matrix Market file sizes, and SHA-256. Publish unchanged, redistributable archives as versioned GitHub Release assets. Put each exact `https://github.com/<owner>/<repo>/releases/download/<tag>/<archive>` URL in `github_archive` and its lowercase hash in `sha256` in the final manifest. Confirm at least 100 distinct eligible datasets and confirm the size range using actual file sizes. A source catalogue nonzero count is distinct from the size of a downloaded file.

```powershell
python benchmark.py run release-manifest.json benchmark-results.jsonl --trials 5
python benchmark.py plot benchmark-results.jsonl benchmark-graphs
```

The submission mode downloads from GitHub, checks the archive SHA-256, and caches the archive. Each CSR file is staged for one dataset, used for every configuration, and removed after that dataset. The runner records each result and preserves failures. The plotting step produces separate line graphs and a dataset index. A failed configuration appears as a gap. The summary contains median solve time, sequential speedup and, for OpenMP and MPI SPMD, efficiency relative to one thread or rank. Speeds are paired by dataset. Master–worker is compared to SPMD at the same total rank count.

Report the exact release URL, matrix source and attribution, file size range, hardware and trials. CPU and GPU solve times exclude file loading and initial transfers, while MPI solve times include solver communication. The verification metric is the recomputed relative residual. Public matrices can be ill-conditioned, and the 10,000-iteration cap and residual threshold must be reported with any failures. Report the new data only after a full measured run. The previous generated-matrix measurements belong to a different experiment.

