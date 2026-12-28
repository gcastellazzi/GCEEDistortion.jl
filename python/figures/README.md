# Figures of the article

Each script takes the output folder as its first argument (the current folder if there is none).

| figure | script | output |
|---|---|---|
| 1a | `make_twist_section.py` (reads `data/cavity_twist_section.csv`) | `cavity_twist_section.pdf` |
| 1b, 1c, 3a-c, S8 | `../fead_verification/cavity_figures.py export DIR` | `.dat` tables read by pgfplots |
| S4 | `../algebra/scripts/run_manufactured.py --paper DIR` | `spatial_channels.dat` |
| S5a, S5b | `make_quality_cells.py` | `quality_cells.tex` |
| S5c | `make_quality_mesh.py` | `quality_mesh_panel.tex` |
| S6, S2 | `../algebra/scripts/run_quality_comparison.py --paper DIR` | `quality_mesh_scatter.pdf`, `quality_single_comparison.pdf` |
| 2 | `make_strip_figure.py` | `strip_mesh.tex` |
| S7 | `make_cavity_cutaway.py` | `cavity_cutaway.tex` |
| 3d | `make_twist_grid.py DATA OUT` (reads `twist_grid.dat`) | `cavity_twist_grid.pdf` |
| 4 | `../hexalab/fig_impeller_xray.py`, `../hexalab/fig_impeller_stress.py` | `impeller_*.pdf` |
| S3 | `make_surface_figures.py` | `fig_interference.pdf` |

Figure S1 is drawn in the LaTeX sources. `emphasize_mesh_nodes.py` belongs to the drawings of
the mixed meshes of `run_manufactured.py`, which the article no longer shows.
