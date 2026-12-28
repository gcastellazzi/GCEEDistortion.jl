# Symbolic algebra and manufactured solutions (Python)

Python part of `GCEEDistortion.jl`: the channel algebra in SymPy, a conforming solver for the
manufactured Poisson and elasticity tests, and the scripts of the campaigns. It does not need Julia,
apart from the three optional checks in `finetools/`.

| article | script | results |
|---|---|---|
| Section 3.1, Supplementary Figure S4: H8, H20 and H27 on one distorted cell | `scripts/run_manufactured.py`, `scripts/run_joint_obstruction.py` | `spatial_channels.csv`, `joint_obstruction.json` |
| Table 3 and Supplementary Figure S2: same shape, different fields | `scripts/run_quality_comparison.py` | `quality_single_cell.csv` |
| Section 5.1, Table 8: manufactured Poisson | `scripts/run_manufactured.py` | `manufactured.csv` |
| Supplementary Table S6 and Figure S6: shape measures and indicator | `scripts/run_quality_comparison.py` | `quality_mesh_summary.csv`, `quality_mesh_local.csv` |
| Supplementary Table S5: linear elasticity | `scripts/run_elasticity.py` | `elasticity.csv` |
| Section 4, Tables 6 and 7; Supplementary Section S1 | `scripts/run_obstruction.py`, `scripts/run_covariance6.py`, `scripts/run_equivariance.py`, `scripts/verify_appendix.py` | printed |

The remaining scripts belong to studies outside the article: transition elements, the perforated wall
(`run_wall_transition.py`, `check_wall_transition.py`, `compare_wall.py`), the choice of the elements
to distort (`run_budget.py`, `run_design.py`) and earlier drawings (`make_figures.py`).

## Use

```sh
cd python/algebra
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                       # 84 tests, about 4 minutes
python scripts/run_manufactured.py
python scripts/run_quality_comparison.py
OPENBLAS_NUM_THREADS=1 python scripts/run_elasticity.py
```

The three campaigns take `--paper DIR` to write their tables, data files and figures in `DIR`, and
`--output DIR` to write the CSV files somewhere else than `results/`.

## What the campaigns do

- **Poisson, 48 solves.** Exact nodal Dirichlet data, interpolation and Galerkin errors integrated
  separately. In two dimensions Q4, T6 with opposite and with adjacent midside nodes, a mixed
  Q4-T5-Q8 mesh and Q8, `n = 4, 8, 16`, interior vertices moved by at most `0.2/n` per coordinate; in
  three dimensions H8, H20 and H27, `n = 2, 4, 8`, at most `0.12/n`. Seed 17, seven Gauss points per
  direction, checked against nine.
- **Elasticity, 24 solves.** Same hexahedral meshes, `E = 1`, `nu = 0.3`, and a check at `nu = 0.49`
  for `n = 4`. Assembly uses engineering strains and the verification uses tensor strains.
- **Shape comparison.** Scaled Jacobian and inverse condition number are sampled, not certified,
  minima.
- **Validity of the meshes.** A bound at the corners on `||2nJ - I||` certifies a positive Jacobian on
  every multilinear cell.

`results/` keeps the global tables and the per-cell files of the finest distorted hexahedral meshes,
which `scripts/plot_local_oracle.py` and `run_elasticity.py --plots-only` read. The per-cell files of
the other meshes are not stored; the scripts write them again.

## Modules

| file | content |
|---|---|
| `elements.py`, `maps.py` | two-dimensional spaces and map families |
| `channels.py`, `obstruction.py` | residuals, Gram matrices, reduction modulo the element space |
| `symmetry.py`, `covariance.py` | equivariance and admissible Taylor terms |
| `spatial.py` | H8, H20, H27 and the spatial obstruction |
| `numerical.py`, `elasticity.py` | quadrature in the full metric, Poisson and elasticity solvers |
| `quality.py` | scaled Jacobian and inverse condition number |
| `design.py`, `wall_transition.py` | studies outside the article |
