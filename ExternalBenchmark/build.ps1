param([switch]$CpuOnly)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$project = Join-Path (Split-Path $root -Parent) "ParallelComputing"
if (-not (Get-Command cl -ErrorAction SilentlyContinue)) {
    throw 'Run this script from x64 Developer PowerShell for Visual Studio.'
}
if (-not $env:MSMPI_INC -or -not $env:MSMPI_LIB64) {
    throw 'Install the Microsoft MPI SDK and reopen Visual Studio Developer PowerShell.'
}
New-Item -ItemType Directory -Force "$root/bin" | Out-Null
Push-Location "$root/bin"
try {
    cl /nologo /O2 /EHsc /std:c++17 "$project/SeuquantialComputing.cpp" /Fe:Sequential.exe
    if ($LASTEXITCODE) { throw 'Sequential build failed.' }
    cl /nologo /O2 /EHsc /std:c++17 /openmp "$project/OpenMP.cpp" /Fe:OpenMP.exe
    if ($LASTEXITCODE) { throw 'OpenMP build failed.' }
    cl /nologo /O2 /EHsc /std:c++17 "/I$env:MSMPI_INC" "$project/MPIComputing.cpp" /Fe:MPI.exe /link "/LIBPATH:$env:MSMPI_LIB64" msmpi.lib
    if ($LASTEXITCODE) { throw 'MPI build failed.' }
    if (-not $CpuOnly) {
        nvcc -std=c++17 -O3 -arch=sm_89 "$project/CUDAComputing.cu" -o CUDA.exe
        if ($LASTEXITCODE) { throw 'CUDA build failed.' }
    }
} finally {
    Pop-Location
}

