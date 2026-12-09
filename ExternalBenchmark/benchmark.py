"""Download verified public inputs and benchmark one matrix at a time."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from statistics import median
import struct
import subprocess
import tarfile
from urllib.parse import urlparse
from urllib.request import urlopen

import numpy as np
from scipy.io import mmread
from scipy.sparse import csr_matrix, issparse


def download(entry, cache, upstream):
    name = entry["id"].replace("/", "--")
    if not re.fullmatch(r"[\w.-]+", name) or name in (".", ".."):
        raise ValueError(f"Invalid dataset ID: {entry['id']}")
    url = entry["source_archive"] if upstream else entry["github_archive"]
    parsed = urlparse(url)
    if parsed.scheme != "https" or (not upstream and parsed.hostname != "github.com"):
        raise ValueError(f"Expected an HTTPS GitHub release URL for {entry['id']}")
    digest = entry.get("sha256")
    if not upstream and not re.fullmatch(r"[a-f0-9]{64}", digest or ""):
        raise ValueError(f"Pin a SHA-256 checksum for {entry['id']}")
    archive = cache / (name + ".tar.gz")
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        try:
            with urlopen(url, timeout=90) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            if digest:
                with temporary.open("rb") as downloaded:
                    if hashlib.file_digest(downloaded, "sha256").hexdigest() != digest:
                        raise ValueError(f"Download checksum mismatch for {entry['id']}")
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    with archive.open("rb") as downloaded:
        actual_digest = hashlib.file_digest(downloaded, "sha256").hexdigest()
    if digest and actual_digest != digest:
        raise ValueError(f"Cached checksum mismatch for {entry['id']}")
    return archive, actual_digest


def member_by_name(archive, basename):
    matches = [m for m in archive.getmembers() if m.isfile() and PurePosixPath(m.name).name == basename]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous archive member: {basename}")
    return matches[0] if matches else None


def prepare(entry, archive_path, target, allow_manufactured_rhs):
    name = entry["id"].split("/")[-1]
    with tarfile.open(archive_path, "r:gz") as archive:
        matrix_member = member_by_name(archive, entry.get("matrix_member", name + ".mtx"))
        if matrix_member is None:
            raise ValueError(f"Missing matrix in {entry['id']}")
        with archive.extractfile(matrix_member) as file:
            sparse = mmread(file)
        if not issparse(sparse) or np.iscomplexobj(sparse) or sparse.shape[0] != sparse.shape[1]:
            raise ValueError(f"Expected a real square sparse matrix: {entry['id']}")
        a = csr_matrix(sparse, dtype=np.float64)
        del sparse
        a.eliminate_zeros()
        a.sort_indices()
        n = a.shape[0]
        if not 0 < n < np.iinfo(np.int32).max or not 0 < a.nnz <= np.iinfo(np.int32).max:
            raise ValueError(f"Dataset exceeds this build's CSR/MPI limits: {entry['id']}")
        if not np.isfinite(a.data).all() or not np.all(a.diagonal() > 0):
            raise ValueError(f"Expected finite values and a positive diagonal: {entry['id']}")
        rhs_member = member_by_name(archive, entry.get("rhs_member", name + "_b.mtx"))
        if rhs_member:
            with archive.extractfile(rhs_member) as file:
                rhs = mmread(file)
            rhs = rhs.toarray() if issparse(rhs) else np.asarray(rhs)
            if np.iscomplexobj(rhs) or rhs.shape != (n, 1):
                raise ValueError(f"Expected one real published RHS column: {entry['id']}")
            rhs_kind = "published"
        elif allow_manufactured_rhs:
            rhs = a @ np.ones(n)
            rhs_kind = "manufactured-A-times-ones"
        else:
            raise ValueError(f"Dataset {entry['id']} has no published RHS. Select another dataset or obtain approval for a manufactured RHS.")
        if not np.isfinite(rhs).all():
            raise ValueError(f"Nonfinite RHS: {entry['id']}")
        with target.open("wb") as output:
            output.write(struct.pack("<iii", 0x31524743, n, a.nnz))
            a.indptr.astype("<i4", copy=False).tofile(output)
            a.indices.astype("<i4", copy=False).tofile(output)
            a.data.astype("<f8", copy=False).tofile(output)
            np.asarray(rhs, dtype="<f8").tofile(output)
    return matrix_member.size, rhs_kind


def cases(folder, cpu_only):
    yield "sequential", [str(folder / "Sequential.exe")], []
    for i in (1, 2, 4, 8):
        yield f"openmp-{i}", [str(folder / "OpenMP.exe")], [str(i)]
    for mode, ranks in (("spmd", (1, 4, 8, 10, 12, 16)), ("master-worker", (4, 8, 10, 12, 16))):
        for i in ranks:
            yield f"mpi-{mode}-{i}", ["mpiexec", "-n", str(i), str(folder / "MPI.exe")], [mode]
    if not cpu_only:
        for i in (64, 128, 256, 512, 1024):
            yield f"cuda-{i}", [str(folder / "CUDA.exe")], [str(i)]


def run(args):
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    if len(entries) != len({e["id"] for e in entries}):
        raise ValueError("Duplicate dataset IDs")
    if not args.upstream and len(entries) < 100:
        raise ValueError("The submission benchmark requires at least 100 distinct datasets")
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    plans = list(cases(args.bin.resolve(), args.cpu_only))
    if args.only:
        plans = [case for case in plans if case[0] in args.only]
        if set(args.only) != {case[0] for case in plans}:
            raise ValueError("Unknown configuration in --only")
    missing = sorted({part for _, prefix, _ in plans for part in prefix
                      if not part.isdecimal() and not part.startswith("-")
                      and (Path(part).is_absolute() and not Path(part).is_file()
                           or part == "mpiexec" and not shutil.which(part))})
    if missing:
        raise SystemExit("Build or install the missing executable(s) before running: " + ", ".join(missing))
    if args.results.exists():
        raise FileExistsError(f"Choose a new results filename to preserve {args.results}")
    with args.results.open("x", encoding="utf-8") as results:
        for entry in entries:
            archive, digest = download(entry, cache, args.upstream)
            target = cache / (archive.stem + ".cgr")
            try:
                matrix_bytes, rhs_kind = prepare(entry, archive, target, args.allow_manufactured_rhs)
                for label, prefix, suffix in plans:
                    for trial in range(1, args.trials + 1):
                        command = [*prefix, str(target), *suffix]
                        print(f"{entry['id']} {label} trial {trial}", flush=True)
                        try:
                            process = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
                            lines = [line for line in process.stdout.splitlines() if line.startswith("{")]
                            if len(lines) == 1 and process.returncode in (0, 2):
                                outcome = json.loads(lines[0])
                            else:
                                outcome = {"passed": False, "error": (process.stderr or process.stdout)[-3000:],
                                           "exit_code": process.returncode}
                        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
                            outcome = {"passed": False, "error": str(error)}
                        record = {"dataset": entry["id"], "configuration": label, "trial": trial,
                                  "matrix_file_bytes": matrix_bytes, "archive_bytes": archive.stat().st_size,
                                  "sha256": digest, "rhs": rhs_kind, **outcome}
                        results.write(json.dumps(record, allow_nan=False) + "\n")
                        results.flush()
            finally:
                target.unlink(missing_ok=True)


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = defaultdict(list)
    sizes = {}
    for line in args.results.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        runs[r["configuration"], r["dataset"]].append(r)
        sizes[r["dataset"]] = r["matrix_file_bytes"]
    if not sizes:
        raise ValueError("No data to plot")
    args.output.mkdir(parents=True, exist_ok=True)
    order = sorted(sizes, key=lambda name: (sizes[name], name))
    configs = list(dict.fromkeys(config for config, _ in runs))
    def time(config, name):
        trials = runs.get((config, name), [])
        valid = trials and all(t["passed"] and t["solve_ms"] > 0 for t in trials)
        return median(t["solve_ms"] for t in trials) if valid else np.nan
    summary = []
    for index, name in enumerate(order, 1):
        for config in configs:
            value = time(config, name)
            group_base = ("openmp-1" if config.startswith("openmp-") else
                          "mpi-spmd-1" if config.startswith("mpi-spmd-") else None)
            scale = time(group_base, name) / value if group_base else np.nan
            speedup = time("sequential", name) / value
            summary.append({
                "dataset_index": index, "dataset": name, "matrix_file_bytes": sizes[name],
                "configuration": config, "median_ms": value if np.isfinite(value) else None,
                "speedup_vs_sequential": speedup if np.isfinite(speedup) else None,
                "within_model_speedup": scale if np.isfinite(scale) else None,
                "within_model_efficiency_pct":
                    100 * scale / int(config.rsplit("-", 1)[1]) if np.isfinite(scale) else None,
            })
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    groups = [
        ("comparison", "Solve time (ms)", ["sequential", "openmp-4", "mpi-spmd-4", "cuda-256"], None),
        ("openmp-scaling", "Speedup vs. one thread", [c for c in configs if c.startswith("openmp-")], "openmp-1"),
        ("mpi-scaling", "Speedup vs. one rank", [c for c in configs if c.startswith("mpi-spmd-")], "mpi-spmd-1"),
        ("mpi-models", "SPMD / master–worker time", [c for c in configs if c.startswith("mpi-master-")], "same-ranks"),
        ("cuda-scaling", "Solve time (ms)", [c for c in configs if c.startswith("cuda-")], None),
    ]
    for filename, metric, series, baseline in groups:
        fig, ax = plt.subplots(figsize=(11, 4.7), layout="constrained")
        for c in series:
            if c not in configs:
                continue
            base = c.replace("mpi-master-worker-", "mpi-spmd-") if baseline == "same-ranks" else baseline
            y = [time(base, name) / time(c, name) if base else time(c, name) for name in order]
            ax.plot(range(1, len(order) + 1), y, marker=".", linewidth=1, label=c)
        if not ax.lines:
            plt.close(fig)
            continue
        ax.set(xlabel="Dataset index (sorted by matrix file size)", ylabel=metric, yscale="log")
        ax.grid(alpha=.25)
        ax.legend(ncols=2)
        fig.savefig(args.output / f"{filename}.png", dpi=180)
        plt.close(fig)
    (args.output / "dataset-order.json").write_text(json.dumps(order, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("manifest", type=Path)
    runner.add_argument("results", type=Path)
    runner.add_argument("--bin", type=Path, default=Path("bin"))
    runner.add_argument("--cache", type=Path, default=Path("cache"))
    runner.add_argument("--trials", type=int, default=5)
    runner.add_argument("--timeout", type=int, default=900)
    runner.add_argument("--upstream", action="store_true", help="Use original sources for pre-publication checks")
    runner.add_argument("--allow-manufactured-rhs", action="store_true")
    runner.add_argument("--cpu-only", action="store_true")
    runner.add_argument("--only", nargs="+")
    graph = sub.add_parser("plot")
    graph.add_argument("results", type=Path)
    graph.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        if args.trials < 1 or args.timeout < 1:
            parser.error("trials and timeout must be positive")
        run(args)
    else:
        plot(args)


if __name__ == "__main__":
    main()
