# HexaLab study (NumPy)

NumPy companion of the H8 pipeline of `src/cavity.jl`. The study, its validation
and its results are in `docs/study/hexalab-impeller.md`.

```sh
./fetch_meshes.sh                             # sparse clone: only the impeller and anc101 files
export HEXALAB=$PWD/hexalab
python3 cavity_check.py                       # validation against the Julia cavity values (n = 8)
python3 run_impeller.py                       # → impeller_results.json, impeller_cells.npz
python3 run_anc101.py                         # → anc101_results.json (about 1.5 h; --only to restrict)
python3 make_study_tables.py impeller_results.json anc101_results.json
python3 fig_impeller_xray.py                  # Figure 4, panels a and b
python3 fig_impeller_stress.py                # Figure 4, panel c (needs impeller_cells.npz)
```

Needs only NumPy, SciPy and Matplotlib.
