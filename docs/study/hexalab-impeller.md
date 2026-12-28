# A published mesh before and after quality optimization: the HexaLab impeller

Note for Section 5.4 of the article (`sec:hexalab`) and its extension. The cavity is a
mesh built for the paper; this study takes published all-hex meshes from the
HexaLab collection (Bracci et al., *Computer-Aided Design* 110, 2019) and asks the
same question: do the geometric measures point at the cells that carry the error?

Code: `python/hexalab/` (NumPy). Data: `data/hexalab_impeller.json`,
`data/hexalab_anc101.json`. The meshes are not redistributed: the HexaLab datasets
are the property of their authors, and `python/hexalab/fetch_meshes.sh` downloads
only the files used here.

## Why a NumPy implementation, and how it is checked

The campaign runs in NumPy, so that it needs neither Julia nor FinEtools on the
machine that downloads the meshes. `h8gram.py` follows `src/cavity.jl` for `:H8`
line by line:
- stiffness with 2×2×2 Gauss points, errors with 5×5×5;
- the oracle with Taylor monomials of degrees 2 and 3 about x_K = F_K(0), and the
  diagonal-only contraction;
- `cell_chi` with order 3 and the 18 quadratic vector channels;
- `cell_quality` sampled on 5 points per axis.

The exact Taylor coefficients come from truncated multivariate series (`jets.py`),
not from automatic differentiation. `fields.py` gives the Kelvin solution, the
centre of dilatation and the cavity field as series, and all three satisfy the
Navier equations to roundoff.

**Validation.** `cavity_check.py` rebuilds the O-grid of `cavity_mesh(8)` and
reproduces the Julia values to the printed digits:

| | q_ICN min | max χ_K | ϑ3/E_I axis | diag/E_I axis | diag/E_I hydrostatic | ρ_ϑ range |
|---|---|---|---|---|---|---|
| Julia (paper) | 0.499 | 4.99 | 0.9895 | 0.9761 | 0.849 | 0.9991–0.9998 |
| NumPy | 0.499 | 4.99 | 0.9895 | 0.9761 | 0.8485 | 0.9991–0.9998 |

## Impeller: problem

The meshes are the impeller of Li et al. (*ACM TOG* 31(6), 2012), as distributed by
HexaLab, and its HexOpt output (Tong & Zhang, arXiv:2410.11656), both from
`datasets/2026 - HexOpt …/impeller.vtk` and `impellerOpt.vtk`.
- They have the same 11 174 cells and 15 248 nodes, and the same connectivity.
- The part is dimensionless, with its axis along x. The mean edge length is
  h̄ = 0.044.
- The mean node displacement between the two meshes is 0.45% of h̄; boundary nodes
  move by up to 0.58 h̄.

The physical problem:
- **Material:** E = 1, ν = 0.3.
- **Boundary conditions:** the exact displacement is prescribed at every boundary
  node, and there is no body force.
- **Kelvin solution** of a point force at x0, along the axis, radial and tangential,
  plus a **centre of dilatation** at the same point.
- **Sources:** fixed in space and computed on the original mesh.
  - *rim*: 0.4 beyond the node farthest from the axis, radially outward, at
    (−0.358862, 1.107101, −0.861372).
  - *axis*: 0.4 behind the back disc of the hub, at (−0.834322, 0, 0).

Geometry of the two meshes:

| | corner q_SJ min | sampled q_ICN min | max χ_K | cells q_SJ < 0.5 | mean q_SJ |
|---|---|---|---|---|---|
| original | 0.185 | 0.176 | 21.26 | 91 | 0.924 |
| HexOpt | 0.430 | 0.132 | 14.68 | 103 | 0.924 |

The optimizer raises the minimum scaled Jacobian, as designed. It does not move
the population of cells, and the inverse condition number disagrees: its minimum
gets worse.

## Impeller: results (H8, interpolation and FE)

| source | field | E_I/‖u‖ orig → opt | E_h/‖u‖ orig → opt | ϑ3/E_I orig / opt | diag/E_I orig / opt | worst-200 share orig → opt |
|---|---|---|---|---|---|---|
| rim | axial | 0.1168 → 0.1141 | 0.1142 → 0.1117 | 1.0006 / 1.0011 | 1.389 / 1.356 | 29% → 26% |
| rim | radial | 0.0681 → 0.0666 | 0.0673 → 0.0659 | 1.0066 / 1.0070 | 1.299 / 1.301 | 21% → 18% |
| rim | tangential | 0.0959 → 0.0929 | 0.0939 → 0.0914 | 1.0087 / 1.0072 | 1.489 / 1.512 | 28% → 23% |
| rim | dilatation | 0.1091 → 0.1065 | 0.1075 → 0.1051 | 1.0050 / 1.0050 | 1.356 / 1.353 | 22% → 20% |
| axis | axial | 0.0656 → 0.0655 | 0.0635 → 0.0635 | 0.9992 / 0.9993 | 0.906 / 0.906 | 8% → 8% |
| axis | radial | 0.0702 → 0.0701 | 0.0683 → 0.0682 | 0.9992 / 0.9992 | 0.974 / 0.975 | 8% → 8% |
| axis | tangential | 0.0707 → 0.0707 | 0.0689 → 0.0688 | 0.9991 / 0.9991 | 0.968 / 0.968 | 8% → 8% |
| axis | dilatation | 0.0783 → 0.0782 | 0.0763 → 0.0762 | 0.9962 / 0.9962 | 0.899 / 0.899 | 8% → 8% |

Ranking of the cells by error density E_I,K²/|K| (orig mesh; the opt mesh differs by at most 0.03):

| source | field | Spearman 1−q_SJ | 1−q_ICN | χ_K | ϑ_K density | top-1% 1−q_SJ | 1−q_ICN | χ_K | ϑ_K |
|---|---|---|---|---|---|---|---|---|---|
| rim | axial | +0.34 | +0.14 | +0.18 | +1.00 | 21% | 15% | 23% | 98% |
| rim | radial | +0.47 | +0.28 | +0.30 | +1.00 | 17% | 12% | 20% | 100% |
| rim | tangential | +0.53 | +0.30 | +0.37 | +1.00 | 20% | 16% | 22% | 100% |
| rim | dilatation | +0.39 | +0.21 | +0.23 | +1.00 | 17% | 11% | 19% | 100% |
| axis | axial | +0.52 | +0.45 | +0.40 | +1.00 | 0% | 0% | 0% | 100% |
| axis | radial | +0.57 | +0.45 | +0.44 | +1.00 | 0% | 0% | 0% | 100% |
| axis | tangential | +0.58 | +0.44 | +0.44 | +1.00 | 0% | 0% | 0% | 99% |
| axis | dilatation | +0.50 | +0.43 | +0.38 | +1.00 | 0% | 0% | 0% | 98% |

What the tables say:
- **The optimizer changes little.** It more than doubles the minimum scaled
  Jacobian and lowers both errors by 2–3% for the rim source, and by at most 0.2%
  for the axis source.
- **Locally it helps where it acts.** Over the cells whose corner q_SJ changed by
  more than 1e-3, the change of q_SJ and the change of log(E_I,K²/|K|) correlate at
  −0.50 to −0.68 over the eight cases.
- **But it acts where the error is not.**
  - The geometric measures, and the field-independent χ_K, rank the error density
    only moderately (Spearman ≤ +0.58).
  - They find at most 23% of the top-1% cells for the rim source, and none for the
    axis source.
  - The 200 cells of worst quality carry 21–29% of the interpolation energy (rim)
    or 8% (axis), almost the same after the optimization.
- **The Gram indicator ranks the cells.** It is given the field: Spearman 1.00,
  98–100% of the top 1%, ρ ≥ 0.9999, ϑ3/E_I in 0.996–1.009.
- **The covariances matter more than on the cavity.** The diagonal-only contraction
  is 1.30–1.51 E_I for the rim source and 0.90–0.98 E_I for the axis source.

Run: `HEXALAB=<clone> python3 run_impeller.py` (about 10 min on two cores).
Figure 4, panels a and b, of the article: `python3 fig_impeller_xray.py`.

## Impeller: stress

The energy error of a cell is the L² norm of its stress error weighted by the
compliance, so ϑ_K estimates the stress error of the cell, averaged over it. It
responds to the variation of the stress, not to its level: a constant stress is
reproduced by any valid element, and the Taylor coefficients of degrees 2 and 3 are
the first and second derivatives of the strain. The numbers below cover the eight
cases of the rim source, on both meshes:

- **The indicator ranks the FE stress error.** The rank correlation between ϑ_K and
  E_h,K is at least 0.999, and the indicator finds 96–99% of the top-1% cells by
  E_h,K density.
- **High stress is not the same as high error.** Of the top 1% by von Mises stress
  (exact field, cell centre), 50–91% are in the top 1% by indicator.
- **The cells of largest stress are moderately distorted.** Their median q_SJ is
  0.74–0.79, against a mesh median of 0.97, but only 8–18% of them are among the 1%
  of worst q_SJ.
- **The tangential force is the case where stress and distortion meet.** The cell
  of largest stress has q_SJ = 0.362, 26th worst. After HexOpt it is the 3rd worst,
  at the new minimum 0.430. Of the top-1% cells by indicator, 22 of 112 are among
  the 1% of worst q_SJ.

Figure 4, panel c, of the article: `fig_impeller_stress.py` (needs `impeller_cells.npz`).

## Extension: the anc101 part in five published meshes

anc101 is a mechanical part that recurs as a test case in the hex-meshing literature, meshed in the HexaLab
collection by several methods. The study uses five meshes:
- PolyCube deformation (2011);
- ℓ1-PolyCube (2014);
- feature-preserving octree (2019);
- the HexOpt input and output (2026), a pair with the same connectivity.

The 2021 adaptive-grid file is not used: its cells fill the whole bounding cube
(volume/bbox = 1.000), so it is not a mesh of the part alone.

The meshes differ in scale and orientation. Each mesh is therefore centred and
scaled so that its longest side is 1, and the fields are defined relative to its
own bounding box:
- a Kelvin force along the longest and along the shortest axis, and a centre of
  dilatation;
- all at x0 = 0.75 e_long, outside the part.

The comparison is within each mesh: which cells carry the error, and which measure
finds them. This part is at the interpolation level (E_I and the Gram indicator), with
no FE solve, because the largest mesh has 189 000 cells.

Run: `HEXALAB=<clone> python3 run_anc101.py` (about 1.5 h on two cores; `--only`
restricts it to some meshes).

| mesh | cells | q_SJ min (corner) | q_ICN min | max χ_K | cells q_SJ<0.5 |
|---|---|---|---|---|---|
| PolyCube 2011 | 73976 | 0.196 | 0.159 | 16.64 | 287 |
| l1-PolyCube 2014 | 62858 | 0.150 | 0.123 | 10.92 | 201 |
| Octree 2019 | 188886 | 0.094 | 0.113 | 50.21 | 5172 |
| HexOpt input 2026 | 135982 | 0.017 | 0.017 | 57.15 | 15784 |
| HexOpt output 2026 | 135982 | 0.330 | 0.003 | 29.51 | 16083 |

| mesh | field | E_I/‖u‖ | ϑ3/E_I | diag/E_I | Spearman 1−q_SJ | 1−q_ICN | χ_K | ϑ_K | top-1% 1−q_SJ | 1−q_ICN | χ_K | ϑ_K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PolyCube 2011 | Kelvin long | 0.0156 | 1.0003 | 1.009 | -0.13 | +0.05 | -0.02 | +1.00 | 2% | 2% | 1% | 100% |
| PolyCube 2011 | Kelvin short | 0.0243 | 1.0002 | 1.038 | -0.18 | -0.01 | -0.09 | +1.00 | 5% | 5% | 2% | 100% |
| PolyCube 2011 | dilatation | 0.0225 | 1.0001 | 1.014 | -0.14 | +0.03 | -0.05 | +1.00 | 3% | 3% | 1% | 100% |
| l1-PolyCube 2014 | Kelvin long | 0.0158 | 1.0003 | 1.029 | -0.02 | +0.10 | +0.08 | +1.00 | 4% | 2% | 1% | 100% |
| l1-PolyCube 2014 | Kelvin short | 0.0254 | 1.0003 | 1.025 | -0.07 | +0.03 | +0.01 | +1.00 | 4% | 2% | 1% | 100% |
| l1-PolyCube 2014 | dilatation | 0.0232 | 1.0002 | 1.042 | -0.05 | +0.06 | +0.05 | +1.00 | 3% | 1% | 1% | 100% |
| Octree 2019 | Kelvin long | 0.0175 | 1.0006 | 1.004 | +0.03 | +0.02 | +0.04 | +1.00 | 4% | 6% | 6% | 100% |
| Octree 2019 | Kelvin short | 0.0328 | 1.0005 | 0.996 | +0.08 | +0.08 | +0.09 | +1.00 | 6% | 10% | 12% | 100% |
| Octree 2019 | dilatation | 0.0247 | 1.0002 | 0.993 | +0.00 | -0.00 | +0.01 | +1.00 | 5% | 8% | 8% | 100% |
| HexOpt input 2026 | Kelvin long | 0.0175 | 1.0003 | 1.007 | -0.21 | -0.21 | -0.19 | +1.00 | 1% | 1% | 2% | 100% |
| HexOpt input 2026 | Kelvin short | 0.0268 | 1.0002 | 1.014 | -0.15 | -0.15 | -0.13 | +1.00 | 1% | 1% | 3% | 100% |
| HexOpt input 2026 | dilatation | 0.0234 | 1.0001 | 1.009 | -0.19 | -0.19 | -0.17 | +1.00 | 1% | 1% | 1% | 100% |
| HexOpt output 2026 | Kelvin long | 0.0175 | 1.0003 | 1.007 | -0.21 | -0.21 | -0.19 | +1.00 | 2% | 0% | 2% | 100% |
| HexOpt output 2026 | Kelvin short | 0.0268 | 1.0002 | 1.014 | -0.15 | -0.15 | -0.13 | +1.00 | 2% | 0% | 3% | 100% |
| HexOpt output 2026 | dilatation | 0.0234 | 1.0001 | 1.009 | -0.19 | -0.19 | -0.17 | +1.00 | 2% | 0% | 1% | 100% |

What the anc101 tables say:
- **The geometric measures do no better than chance.** On all five meshes, the rank
  correlation between the error density and 1 − q_SJ, 1 − q_ICN or χ_K lies between
  −0.21 and +0.10. Of the top-1% cells they find 0.1–12%, where a random ranking
  would find about 1%. On the HexOpt pair the correlation is negative: the
  worst-shaped cells tend to carry less error than average.
- **The Gram indicator finds the cells.** Spearman 1.00, 99.9–100% of the top 1%,
  ϑ3/E_I within 0.1% of one. The diagonal-only form stays within 5% here: these
  fields excite the covariances less than the impeller rim source does.
- **HexOpt on anc101.** The minimum corner q_SJ goes from 0.017 to 0.330, while the
  sampled q_ICN minimum goes from 0.017 to 0.003. The interpolation error changes by
  at most 0.2%, depending on the field.
