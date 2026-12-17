#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "chalc>=18.0.1",
#     "numpy>=2.0",
# ]
# ///
"""Reproducible runtime and peak-memory benchmarks for multiparameter chromatic filtrations.

Benchmarks end-to-end construction (``__init__``) and multicritical grid discretization
(``to_multicritical_grid``) for ``MultiparameterChromaticAlpha``,
``MultiparameterChromaticDelCech``, and ``MultiparameterChromaticDelRips`` on 2D and 3D
point clouds with 2 and 3 colours, sampled both uniformly in ``[0, 1]^d`` and from noisy
unit spheres ``S^{d-1}``.

Each benchmark case executes in an isolated subprocess so OS peak resident memory
(``VmHWM`` on Linux, ``ru_maxrss`` fallback elsewhere) captures native C++ (CGAL, Eigen,
NLopt, TBB) and NumPy allocations accurately. After running all cases, the script writes
the raw benchmark measurements and run metadata to ``benchmark_results.json``, reads
``table_template.tex``, substitutes all ``{{...}}`` placeholder tokens, and writes the
populated LaTeX table to ``benchmark_table.tex``.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import importlib.metadata
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TEMPLATE = SCRIPT_DIR / "table_template.tex"
DEFAULT_OUTPUT = SCRIPT_DIR / "benchmark_table.tex"
DEFAULT_JSON_OUTPUT = SCRIPT_DIR / "benchmark_results.json"

SPHERE_RADIAL_NOISE = 0.02

# (distribution, ambient_dim, num_colours, grid_res_per_axis, n_values)
BENCHMARK_CONFIGS: list[tuple[str, int, int, int, list[int]]] = [
    ("uniform", 2, 2, 50, [1000, 5000]),
    ("uniform", 2, 3, 12, [1000, 5000]),
    ("uniform", 3, 2, 50, [1000, 5000]),
    ("uniform", 3, 3, 12, [1000, 5000]),
    ("sphere", 2, 2, 50, [1000, 5000]),
    ("sphere", 2, 3, 12, [1000, 5000]),
    ("sphere", 3, 2, 50, [1000, 5000]),
    ("sphere", 3, 3, 12, [1000, 5000]),
]

FILTRATIONS: tuple[str, ...] = ("alpha", "delaunay_cech", "delaunay_rips")


def read_proc_status_kb(key: str) -> int | None:
    """Read a KiB memory metric (e.g. ``VmRSS:`` or ``VmHWM:``) from ``/proc/self/status``."""
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return None
    for line in status_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(key):
            return int(line.split()[1])
    return None


def peak_rss_kb() -> int:
    """Return process high-water mark RSS in KiB (Linux ``VmHWM`` or POSIX ``ru_maxrss``)."""
    hwm = read_proc_status_kb("VmHWM:")
    if hwm is not None:
        return hwm
    try:
        import resource  # noqa: PLC0415

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux/BSD report KiB.
        return int(ru // 1024) if sys.platform == "darwin" else int(ru)
    except ImportError:
        return 0


def current_rss_kb() -> int:
    """Return current process RSS in KiB, or 0 if unavailable."""
    rss = read_proc_status_kb("VmRSS:")
    return rss if rss is not None else 0


def sample_point_cloud(
    distribution: str, dim: int, num_colours: int, n: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate a deterministic coloured point cloud and an intrinsic-scale radius ceiling."""
    dist_code = 1 if distribution == "uniform" else 2
    seed = 100_000 * dist_code + 10_000 * dim + 1_000 * num_colours + n
    rng = np.random.default_rng(seed)

    if distribution == "uniform":
        points = rng.uniform(0.0, 1.0, size=(dim, n))
        r_max = min(1.0, 2.5 * (n ** (-1.0 / dim)))
    elif distribution == "sphere":
        points = rng.normal(size=(dim, n))
        norms = np.linalg.norm(points, axis=0, keepdims=True)
        points = points / norms
        points = points * (1.0 + rng.normal(0.0, SPHERE_RADIAL_NOISE, size=(1, n)))
        area = 2.0 * math.pi if dim == 2 else 4.0 * math.pi
        r_max = min(1.0, max(4.0 * SPHERE_RADIAL_NOISE, 2.5 * ((area / n) ** (1.0 / (dim - 1)))))
    else:
        msg = f"Unsupported distribution: {distribution!r}"
        raise ValueError(msg)

    colours = rng.integers(0, num_colours, size=n, dtype=np.uint8)
    return np.ascontiguousarray(points, dtype=np.float64), np.ascontiguousarray(colours), r_max


def choose_extra_repeats(first_total_s: float) -> int:
    """Pick extra timed repeats after the isolated first run to keep total runtime reasonable."""
    if first_total_s < 0.2:
        return 4
    if first_total_s < 1.5:
        return 2
    if first_total_s < 5.0:
        return 1
    return 0


def run_single_case(
    distribution: str, dim: int, num_colours: int, n: int, grid_res: int, filt_name: str
) -> dict[str, Any]:
    """Execute one benchmark case inside an isolated worker subprocess."""
    from chalc.multiparameter import (  # noqa: PLC0415
        MultiparameterChromaticAlpha,
        MultiparameterChromaticDelCech,
        MultiparameterChromaticDelRips,
    )

    cls_map = {
        "alpha": MultiparameterChromaticAlpha,
        "delaunay_cech": MultiparameterChromaticDelCech,
        "delaunay_rips": MultiparameterChromaticDelRips,
    }
    cls = cls_map[filt_name]

    points, colours, r_max = sample_point_cloud(distribution, dim, num_colours, n)
    axes = [np.linspace(0.0, r_max, grid_res) for _ in range(num_colours)]

    gc.collect()
    rss_before_kb = current_rss_kb()

    t0 = time.perf_counter()
    mf = cls(points, colours)
    t1 = time.perf_counter()
    csr = mf.to_multicritical_grid(axes)
    t2 = time.perf_counter()

    hwm_after_kb = peak_rss_kb()

    init_first_ms = (t1 - t0) * 1000.0
    grid_first_ms = (t2 - t1) * 1000.0
    total_first_s = t2 - t0

    num_simplices = len(mf.base_complex)
    num_born = csr.num_simplices
    num_corners = csr.num_corners
    peak_mib = max(0.0, (hwm_after_kb - rss_before_kb) / 1024.0)
    del csr, mf

    extra_reps = choose_extra_repeats(total_first_s)
    init_ms_list = [init_first_ms]
    grid_ms_list = [grid_first_ms]
    total_ms_list = [init_first_ms + grid_first_ms]
    for _ in range(extra_reps):
        ta = time.perf_counter()
        mf_rep = cls(points, colours)
        tb = time.perf_counter()
        csr_rep = mf_rep.to_multicritical_grid(axes)
        tc = time.perf_counter()
        init_ms_list.append((tb - ta) * 1000.0)
        grid_ms_list.append((tc - tb) * 1000.0)
        total_ms_list.append((tc - ta) * 1000.0)
        del csr_rep, mf_rep

    return {
        "distribution": distribution,
        "dim": dim,
        "num_colours": num_colours,
        "n": n,
        "grid_res": grid_res,
        "grid_total": grid_res**num_colours,
        "r_max": r_max,
        "filtration": filt_name,
        "num_simplices": num_simplices,
        "num_born": num_born,
        "num_corners": num_corners,
        "init_ms": statistics.median(init_ms_list),
        "grid_ms": statistics.median(grid_ms_list),
        "total_ms": statistics.median(total_ms_list),
        "peak_mib": peak_mib,
        "repeats": len(total_ms_list),
    }


def run_worker_subprocess(
    distribution: str, dim: int, num_colours: int, n: int, grid_res: int, filt_name: str
) -> dict[str, Any]:
    """Spawn a clean Python subprocess running ``--worker`` and parse its JSON result."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        distribution,
        str(dim),
        str(num_colours),
        str(n),
        str(grid_res),
        filt_name,
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        if proc.stderr:
            sys.stderr.write(proc.stderr)
            sys.stderr.flush()
        proc.check_returncode()
    return json.loads(proc.stdout.strip().splitlines()[-1])


def format_int_latex(value: int) -> str:
    """Format an integer with LaTeX thin spaces (``\\,``) as thousands separators."""
    return f"{value:,}".replace(",", r"\,")


def format_time_latex(ms: float) -> str:
    """Format a duration in milliseconds as a concise LaTeX string."""
    if ms < 100.0:
        return f"{ms:.1f}\\,ms"
    if ms < 1000.0:
        return f"{ms:.0f}\\,ms"
    secs = ms / 1000.0
    if secs < 10.0:
        return f"{secs:.2f}\\,s"
    return f"{secs:.1f}\\,s"


def format_mem_latex(mib: float) -> str:
    """Format a memory footprint in MiB as a concise LaTeX string."""
    if mib < 10.0:
        return f"{mib:.1f}\\,MiB"
    if mib < 1024.0:
        return f"{mib:.0f}\\,MiB"
    return f"{mib / 1024.0:.2f}\\,GiB"


def populate_template(template_path: Path, output_path: Path, rows: list[dict[str, Any]]) -> None:
    """Substitute ``{{...}}`` placeholder tokens in ``template_path`` and write ``output_path``."""
    tokens: dict[str, str] = {}
    for row in rows:
        prefix = f"{row['distribution']}_{row['dim']}d_{row['num_colours']}c_{row['n']}"
        tokens[f"{prefix}_simplices"] = format_int_latex(int(row["num_simplices"]))
        filt = row["filtration"]
        tokens[f"{prefix}_{filt}_time"] = format_time_latex(float(row["total_ms"]))
        tokens[f"{prefix}_{filt}_mem"] = format_mem_latex(float(row["peak_mib"]))
        tokens[f"{prefix}_{filt}_crit"] = format_int_latex(int(row["num_corners"]))

    text = template_path.read_text(encoding="utf-8")

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in tokens:
            msg = f"Missing benchmark result for template placeholder: {{{{{key}}}}}"
            raise KeyError(msg)
        return tokens[key]

    populated = re.sub(r"\{\{([a-zA-Z0-9_]+)\}\}", _replace, text)
    output_path.write_text(populated, encoding="utf-8")


def write_json_results(
    json_path: Path,
    rows: list[dict[str, Any]],
    chalc_ver: str,
) -> None:
    """Write benchmark metadata and per-case results to ``json_path``."""
    payload = {
        "metadata": {
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "chalc_version": chalc_ver,
            "numpy_version": importlib.metadata.version("numpy"),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "sphere_radial_noise": SPHERE_RADIAL_NOISE,
        },
        "results": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Run all benchmarks in isolated subprocesses and populate the LaTeX table."""
    parser = argparse.ArgumentParser(
        description="Benchmark multiparameter chromatic filtrations and populate a LaTeX table."
    )
    parser.add_argument(
        "--worker",
        nargs=6,
        metavar=("DIST", "DIM", "COLS", "N", "GRID_RES", "FILT"),
        help="Internal worker mode for isolated subprocess measurement.",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=DEFAULT_TEMPLATE,
        help="Path to the LaTeX table template containing {{...}} tokens.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output path for the populated LaTeX table.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=DEFAULT_JSON_OUTPUT,
        help="Output path for the raw JSON benchmark data dump.",
    )
    parser.add_argument(
        "--from-json",
        type=Path,
        default=None,
        help="Skip running benchmarks and populate --output directly from an existing JSON dump.",
    )
    args = parser.parse_args()

    if args.worker:
        dist, dim_s, cols_s, n_s, g_s, filt_name = args.worker
        result = run_single_case(dist, int(dim_s), int(cols_s), int(n_s), int(g_s), filt_name)
        print(json.dumps(result))
        return

    if args.from_json is not None:
        payload = json.loads(args.from_json.read_text(encoding="utf-8"))
        rows = payload["results"] if isinstance(payload, dict) else payload
        populate_template(args.template, args.output, rows)
        print(f"Populated LaTeX table from {args.from_json} written to: {args.output}")
        return

    chalc_ver = importlib.metadata.version("chalc")
    print(
        f"Running multiparameter chromatic benchmarks "
        f"(chalc {chalc_ver}, Python {platform.python_version()}, {os.cpu_count()} logical cores)"
    )

    rows = []
    for dist, dim, num_colours, grid_res, n_values in BENCHMARK_CONFIGS:
        for n in n_values:
            for filt_name in FILTRATIONS:
                row = run_worker_subprocess(dist, dim, num_colours, n, grid_res, filt_name)
                rows.append(row)
                print(
                    f"{dist:<7s} {dim}D {num_colours}c G={grid_res}^{num_colours}={row['grid_total']:<4d} "
                    f"n={n:4d} {filt_name:<13s}: "
                    f"total={row['total_ms']:8.1f} ms "
                    f"(init={row['init_ms']:6.1f}, grid={row['grid_ms']:8.1f}) | "
                    f"peak={row['peak_mib']:6.1f} MiB | "
                    f"simplices={row['num_simplices']:9,d} | "
                    f"corners={row['num_corners']:9,d} (reps={row['repeats']})",
                    flush=True,
                )

    write_json_results(args.json_output, rows, chalc_ver)
    populate_template(args.template, args.output, rows)
    print(f"\nRaw JSON benchmark data written to: {args.json_output}")
    print(f"Populated LaTeX table written to: {args.output}")


if __name__ == "__main__":
    main()
