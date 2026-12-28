# Directional p-enrichment with transition elements

Code of the companion article *Local directional p-enrichment with transition elements: an
obstruction-informed edge selection strategy* (G. Castellazzi, submitted). NumPy and SciPy only;
the figures need Matplotlib. The scripts import each other by name, so run them from this folder.

| file | content |
|---|---|
| `hier.py` | elasticity solver with vertex functions and edge modes, on quadrilaterals and hexahedra, for any subset of enriched edges |
| `design.py` | the four selection strategies at a given budget of edges: zone, indicator, directional, without transition elements |
| `plate.py`, `incl.py` | geometry and exact fields of the plate with a hole and of the elliptical inclusion |
| `cavity_rev.py` | O-grid of the spherical cavity, taken from `../fead_verification` |
| `localerr.py` | exact local reduction of the interpolation error |

| section of the article | script | results |
|---|---|---|
| 3, score against the exact local reduction | `run_score.py`, `run_c1.py` | `score_results.json`, `c1_results.json` |
| 3, all subsets of edges on a 3 x 3 patch | `run_c2.py`, `run_c2b.py` | `c2_results.json`, `c2b_results.json` |
| 5.2, three-dimensional check of the rule | `run_hex_z.py` | `hexz_results.json` |
| 5.3, transition elements and locality | `run_local.py`, then `run_c4.py` | `local_results.json`, `c4_results.json` |
| 5.4, anisotropic boundary layer | `run_bl.py`, `run_bl_eq.py` | `bl_results.json`, `bl_eq_results.json` |
| 5.5, elliptical inclusion | `run_incl.py`, then `zone_incl.py` | `incl_results.json` |
| 5.6, plate with a hole | `run_plate.py` | `plate_results.json` |
| 5.7, cost | `run_cost.py` | `cost_results.json` |
| 5.8, cycle with recovered second derivatives | `run_c3.py` | `c3_results.json` |
| 5.9, H8/H20 refinement around a spherical cavity | `run_cav3d.py` | `cav3d_results.json` |

`run_c4.py` reads the results of `run_local.py` and `run_bl.py`. `test_hier.py` runs the patch test and
compares H8 with H20 on the cavity. `fig_local.py DIR` and `fig_incl2.py DIR` draw the edge maps. The
selections break ties by the numbering of the cells, so `run_cav3d.py` can differ from the stored results by
up to 0.3%. In the result files the directional strategy is called `obstruction`, or `directional` in the cost study.
