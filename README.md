# GCEEDistortion

Code and data for the article *Polynomial reproduction and error cancellation in distorted
isoparametric finite elements* (G. Castellazzi, submitted to *Finite Elements in Analysis
and Design*).

The pulled-back physical monomials of an isoparametric map, reduced modulo the
element space, leave a small coefficient matrix that factors the Gram matrix of the
interpolation errors. From it come, with no quadrature, the rank, the fields an
element reproduces exactly, the covariances between channels and the cancellation
loci. This repository holds that channel algebra, the benchmarks of the article and a
few studies that go beyond it. The main package is in Julia; the folder `python/`
needs no Julia.

## Where each result comes from

| article | code | data |
|---|---|---|
| Sections 2 to 4: obstruction, Gram factorization, H20 classes, cancellation loci | `src/poly.jl`, `obstruction.jl`, `channels.jl`, `covariance.jl`, `symmetry.jl`; the same algebra in [`python/algebra/`](python/algebra/) | `test/`, `python/algebra/results/` |
| Section 3.2, Proposition 3, and Table 13: ranks of the H20 quadratics | `h20_minors.py` (exact arithmetic) and `h20_ranks.py` in [`python/fead_verification/`](python/fead_verification/) | `h20_ranks_cavity.csv` |
| Section 3.3, Table 5: the kernel and the order of convergence | `python/fead_verification/h20_order.py` | `h20_order.csv` |
| Section 5.1, Tables 3, 8, S5 and S6: one cell, manufactured Poisson and elasticity | [`python/algebra/scripts/`](python/algebra/) | `python/algebra/results/` |
| Section 5.2, Tables 9 and 10: Q8 strip | `python/fead_verification/strip_q8.py` | printed |
| Section 5.3, Tables 11, 12, 14, S2 to S4 and S7: spherical cavity, twist and grading, H8, H20, H27 | [`python/fead_verification/`](python/fead_verification/) | CSV files beside the scripts |
| Section 5.4, Table 15: impeller before and after HexOpt | [`python/hexalab/`](python/hexalab/) | `data/hexalab_impeller.json` |
| Figures | [`python/figures/`](python/figures/) | |

**Two versions of the cavity.** The numbers of the article come from
`python/fead_verification/`: the traction of the exact field is integrated on the discrete
cavity facets, and H20 and H27 share the trilinear cells of H8. The Julia campaign in
`src/cavity.jl` and `src/cavitytwist.jl` came before it. It leaves the discrete cavity
free of load and places every node of H20 and H27 on the curved block map of the O-grid.
Its H8 error ratios differ from those of the article by less than 0.002; its H20
and H27 meshes are those of Supplementary Table S2. The files `data/cavity*.csv` belong to
the Julia campaign.

## Companion article

[`python/edge_selection/`](python/edge_selection/) holds the solver, the selection algorithm and the
examples of *Local directional p-enrichment with transition elements: an obstruction-informed edge
selection strategy* (G. Castellazzi, submitted). It applies the obstruction analysis of this
repository to decide which edges of a mesh carry a midside node.

## Other studies

- **Transition hexahedra and the perforated wall.** Straight-edged transition
  hexahedra join one coarse face to two fine faces. Their trace is piecewise
  bilinear, the shared midpoint is an ordinary node, and unrefined cells are
  FinEtools H8 hexahedra. The perforated-wall benchmark keeps the physical domain
  fixed and moves only the interior mesh, so a change in elastic error is not a
  change of geometry. Note:
  [`docs/study/transition-distortion.md`](docs/study/transition-distortion.md).
- **Elliptical inclusion.** See the section of that name.
- **The anc101 part** in five published meshes, with the impeller code.

## Setup of the Julia package

`dev_finetools.jl` looks for the FinEtools checkouts beside this repository.
Set `FINETOOLS_DEV_ROOT` if they live elsewhere.

```bash
julia --project=. scripts/dev_finetools.jl
julia --project=. test/runtests.jl
julia --project=. scripts/run_wall.jl --order=10
```

`--full` runs both mesh levels. The default sweep is n = 1,
seven distortions, the transition mesh and the fine H8 mesh, and both
quadratic fields. Results are written to `data/wall_transition.csv`. The plot
script saves `figures/wall_distortion.pdf`.

Quadrature order 10 is the reference rule: ten Gauss points on each smooth
piece of the reference element. A lower order is enough for the patch test
and is what the tests use for the affine and rigid solves.

## Elliptical inclusion

`scripts/run_inclusion.jl` solves the plane-stress elliptical inclusion of
Schröder, Wick, Reese, Wriggers et al., *Archives of Computational Methods in
Engineering* 28:713–751 (2021), §5.2. The square has side 2, the inclusion is
the centred ellipse with `r_x = sqrt(0.125)` and `r_y = 0.15 r_x`, and the
reference strain energy is the p-FEM extrapolation `9.10131116644128e-2`.
The mesh is body-fitted Q4 with a triangular core, graded toward the
interface. It is not the 26-element blended p-mesh or the hierarchical NURBS
mesh of that paper.

```bash
julia --project=. scripts/run_inclusion.jl
```

`scripts/run_inclusion_refine.jl` repeats the tip bisection and compares the
2:1 transition band with the mesh that refines every sector. The
Zienkiewicz–Zhu indicator splits the local error into the transition elements
and the elements with scaled Jacobian below 0.5.

The note is [`docs/study/elliptical-inclusion.md`](docs/study/elliptical-inclusion.md).

## Spherical cavity, Julia campaign

`scripts/run_cavity.jl` solves a traction-free spherical cavity under a remote
uniform stress on a six-block O-grid of the cube. The displacement of the
unbounded solution is prescribed on the cube, and the radial grading moves interior
nodes only. `test/test_cavity.jl` checks equilibrium and the cavity traction by
automatic differentiation.

```bash
julia --project=. scripts/run_cavity.jl --space H8
```

`--space` is `H8`, `H20` or `H27`, and the rows go to `data/cavity_h8.csv`,
`data/cavity_h20.csv` and `data/cavity_h27.csv`; `data/cavity.csv` is the earlier
H8-only file and the `h8` file reproduces it. `--levels`,
`--grades` and `--loads` take comma lists and `--quick` stops at n = 8.

The three spaces share the O-grid. Every node of a cell, mid-edge and mid-face
nodes included, is placed by the block map at its own half index rather than by
averaging corners, so the nodes of the cavity lie on the sphere of radius `a` and
those of the cube on the cube whatever the order, and the element edges are curved
where the geometry is. The quadrature rises from 2×2×2 to 3×3×3. The per-cell
indicators follow the space: `cell_chi` measures the leading degree the space
misses, quadratic for H8 and cubic for H20 and H27, so its rank is out of 18 or
30, and the oracle of `cavity_errors` uses the Taylor monomials of that degree and
the next. `cell_nonaffinity` reads the non-affine content off the Legendre modes
of the map, which adds an edge-curvature coefficient that only a quadratic space
can make nonzero.

The grading is radial. `scripts/run_cavity_twist.jl` adds the tangential distortion mode:
the nodes of the cavity surface are rotated rigidly by `R = R_y(θ_y) R_x(θ_x)`,
the nodes of the cube are held, and the interior nodes are relaxed, so that one
boundary rotation is spread over all the layers instead of being absorbed by the
layer against the cavity. A rotation maps the sphere onto itself, so the meshed
domain, the facet geometry and the exact solution are unchanged and `θ = 0`
returns the untwisted mesh node for node. `relax` picks the relaxation:
`:harmonic` solves the discrete Laplace problem on the mesh edge graph, which is
smoothing carried to convergence, `:sweeps` applies a fixed number of Jacobi
passes, and `:none` leaves the interior alone. Results are written to
`data/cavity_twist_<space>.csv`, `data/cavity_twist_relax_<space>.csv`,
`data/cavity_twist_profile_<space>.csv` and the per-element files;
`scripts/export_twist_section.jl` writes the section `x = 0` used for the figure.

```bash
julia --project=. scripts/run_cavity_twist.jl --space H8
```

On a quadratic mesh every node flagged as lying on the cavity is rotated, mid-edge
and mid-face nodes included, so the surface nodes stay on the sphere exactly, and
the relaxation runs on the edge graph of the element: the corner–mid-edge
half-edges for H20, and those plus mid-edge–mid-face and mid-face–centre for H27.
The mid-side nodes are free unknowns of that problem (`midside=:free`, the
default) rather than values carried along with their corners. For H20 the two are
the same problem — a mid-edge node has exactly its two corners as neighbours, so
eliminating it returns the corner-graph Laplacian — and for H27 they differ by
under a percent because the cell-centre node couples back into the mid-face
equations. `midside=:carried` is kept, and part 5 of the driver records both. `--parts 4
--suffix _n16 --refined 16` runs one part of the campaign into files of its own,
so a targeted refinement cannot overwrite a full run.

`E_h` is the only reported quantity that reads the finite element solution, so it
is written as `NaN` whenever the solve cannot be trusted: when the relative
algebraic residual of the factorization exceeds 1e-8, and when `--no-solve` skips
the solve altogether. `E_I`, the oracle and the correlations are built from the
exact field and its interpolant and stand in either case. `--no-solve` is there
for the sizes whose Cholesky factor does not fit in memory — the quadratic spaces
at n = 16 need roughly 19 GB (H20) and 28 GB (H27), against 1.9 GB for H8.

The note comparing the three spaces — what each one tolerates of the two distortion modes,
and where the oracle stops ranking the cells — is
[`docs/study/cavity-element-order.md`](docs/study/cavity-element-order.md).

```bash
julia --project=. scripts/export_twist_section.jl
```

## Published meshes: the HexaLab impeller and anc101

Section 5.4 of the article repeats the question on published all-hex meshes from the
HexaLab collection (Bracci et al., *Computer-Aided Design* 110, 2019): the impeller
of Li et al. (2012) before and after the HexOpt optimizer (Tong & Zhang,
arXiv:2410.11656), and the anc101 part in five published meshes.

This campaign runs in NumPy, so that it needs neither Julia nor FinEtools on the
machine that downloads the meshes. `python/hexalab/h8gram.py` follows the `:H8`
path of `src/cavity.jl` for stiffness, errors, oracle, diagonal-only contraction,
`cell_chi` and `cell_quality`. The exact Taylor coefficients come from truncated
multivariate series (`jets.py`). `cavity_check.py` rebuilds `cavity_mesh(8)` and
reproduces the Julia values to the printed digits.

```bash
cd python/hexalab
./fetch_meshes.sh                      # sparse clone: only the impeller and anc101 files
export HEXALAB=$PWD/hexalab
python3 cavity_check.py                # validation against the Julia cavity values
python3 run_impeller.py                # impeller, orig/opt x 2 sources x 4 fields (about 10 min)
python3 run_anc101.py                  # anc101, five meshes, interpolation level (about 1.5 h)
python3 make_study_tables.py impeller_results.json anc101_results.json
python3 fig_impeller_xray.py           # Figure 4, panels a and b
IMPELLER_CELLS=impeller_cells.npz python3 fig_impeller_stress.py   # Figure 4, panel c
```

The study, with the problem definition, the validation and all the tables, is
[`docs/study/hexalab-impeller.md`](docs/study/hexalab-impeller.md); the results are in `data/hexalab_impeller.json` and `data/hexalab_anc101.json`. The
HexaLab datasets are the property of their authors and are not redistributed here:
`fetch_meshes.sh` downloads only the files used.

## Python folders

```bash
cd python/algebra && pip install -r requirements.txt && python -m pytest -q   # 84 tests
cd ../fead_verification && python cavity_run.py twist                         # one table of the cavity
```

Each folder has its own README with the scripts, the tables and the running times.
