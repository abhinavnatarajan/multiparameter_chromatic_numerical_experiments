# Multiparameter Chromatic Filtration Numerical Experiments

This repository contains the reproducible benchmarking script and LaTeX table template for the numerical experiments on multiparameter chromatic alpha, Delaunay--Čech, and Delaunay--Rips filtrations implemented in [`chalc`](https://github.com/abhinavnatarajan/Chalc).

The script benchmarks end-to-end runtime (complex construction plus multicritical grid discretization) and peak resident memory across 2D and 3D point clouds with 2 and 3 colours sampled both uniformly in $[0, 1]^d$ and from noisy unit spheres $S^{d-1} \subset \mathbb{R}^d$, over grids of $50^2 = 2{,}500$ ($s = 2$) and $12^3 = 1{,}728$ ($s = 3$) total parameter grid points.

## Reproducing

Dependencies are declared inline using PEP 723 script metadata, so the full benchmark suite can be executed directly with [`uv`](https://docs.astral.sh/uv/):

```bash
uv run benchmark.py
```

Running the script reads `table_template.tex`, populates all placeholder tokens with the measured results, and writes the resulting LaTeX table to `benchmark_table.tex` (gitignored).
