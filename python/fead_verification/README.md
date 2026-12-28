# Independent NumPy implementation of the cavity, strip and rank computations

Code for *Polynomial reproduction and error cancellation in distorted isoparametric finite
elements* (G. Castellazzi, submitted to *Finite Elements in Analysis and Design*). It needs
NumPy, SciPy and SymPy, and shares no code with the Julia package.

| article | script | output |
|---|---|---|
| Section 3.2, Proposition 3 in exact arithmetic | `h20_minors.py` | printed: factored minors, and 531 441 integer cases |
| Section 3.2, Proposition 3 in floating point | `h20_ranks.py enumerate` | formula against numerical rank on 275 562 cells |
| Table 5: order of convergence of H20 inside and outside the kernel | `h20_order.py` | `h20_order.csv` |
| Tables 9 and 10, Q8 strip, finite element check | `strip_q8.py` | printed |
| Table 11: shape measure, field-only control, Gram indicator | `cavity_indicators.py` | `cavity_indicators.csv` |
| Table 12: tangential twist, H8 | `cavity_run.py twist` | `cavity_twist.csv` |
| Table S7: radial grading, H8, n = 16 | `cavity_run.py grading` | `cavity_grading.csv` |
| Table 13: H20 ranks on the O-grid | `h20_ranks.py cavity` | `h20_ranks_cavity.csv` |
| Tables 14 and S4: H8, H20 and H27 on the common trilinear geometry | `cavity_run.py orders8 orders16` | `cavity_orders8.csv`, `cavity_orders16.csv` |
| Table S2: H20 and H27 on the block-map geometry | `cavity_blockmap.py` | `cavity_blockmap.csv` |
| Table S3: control family | `cavity_run.py control` | `cavity_control.csv` |
| Figures 1, 3 and S8: points of the curves that no table reports | `cavity_figures.py run` | `cavity_figures.csv` |
| Figures 1, 3 and S8: data files for pgfplots | `cavity_figures.py export DIR` | `figure_data/*.dat` |

`cavity_tables.py` holds the O-grid, the twist, the three spaces, the consistent traction
`sigma(u) n` on the discrete facets and the Gram indicator. The finite element system is solved
by conjugate gradients to a relative residual of 1e-10. Errors use 5 Gauss points per
direction. The Taylor coefficients of degree three and four are central differences of the
exact Hessian. `chi_max` uses the same 5-point rule, so its values can differ from the
article in the fourth digit. On two cores `cavity_run.py` takes about 40 minutes and
`cavity_figures.py run` about 15 minutes.
