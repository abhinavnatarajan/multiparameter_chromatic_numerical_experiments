# Multiparameter Chromatic Filtration Numerical Experiments

This repository contains the reproducible benchmarking script and LaTeX table template for the numerical experiments on multiparameter chromatic alpha, Delaunay--Čech, and Delaunay--Rips filtrations implemented in [`chalc`](https://github.com/abhinavnatarajan/Chalc).

The script benchmarks end-to-end runtime (complex construction plus multicritical grid discretization), peak resident memory, and total Pareto-minimal critical birth points across 2D and 3D point clouds with 2 and 3 colours sampled both uniformly in $[0, 1]^d$ and uniformly from the unit sphere $S^{d-1} \subset \mathbb{R}^d$ with Gaussian radial noise ($\sigma = 0.02$), over grids of $50^2 = 2{,}500$ ($s = 2$) and $12^3 = 1{,}728$ ($s = 3$) total parameter grid points.

## Reproducing

Dependencies are declared inline using PEP 723 script metadata, so the full benchmark suite can be executed directly with [`uv`](https://docs.astral.sh/uv/):

```bash
uv run benchmark.py
```

Running the script executes each benchmark case sequentially in an isolated subprocess, writes the raw measurements and environment metadata to `benchmark_results.json` (gitignored), and populates `table_template.tex` to produce `benchmark_table.tex` (gitignored).

To regenerate `benchmark_table.tex` from an existing JSON dump after editing `table_template.tex` without re-running the benchmarks:

```bash
uv run benchmark.py --from-json benchmark_results.json
```
