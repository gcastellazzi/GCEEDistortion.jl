# FinEtools checks

Independent numerical checks using [FinEtools.jl](https://github.com/PetrKryslUCSD/FinEtools.jl).

- `single_element_check.jl`: Q8 interpolation of `x²y`, confirming leading
  interference and the nonzero higher-order remainder on the leading locus.
- `uniform_hourglass.jl`: conforming Q8 strip with bilinear vertex displacement
  and symmetric horizontal midside offsets. Every shared node is displaced
  **once**. The corrected sweep yields 96.9–99.6% reductions in squared
  interpolation error for the reported amplitudes.
- `macneal_interference.jl`: the older asymmetric-offset Poisson experiment;
  it does not test the symmetric cancellation construction above.

```sh
julia --project=/path/to/FinEtools/environment finetools/single_element_check.jl
julia --project=/path/to/FinEtools/environment finetools/uniform_hourglass.jl
```

The new transition and 3D Poisson campaign is independently implemented in
`gceealgebra/numerical.py`; see `scripts/run_manufactured.py` and `VERIFICATION.md`.
