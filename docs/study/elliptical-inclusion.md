# Elliptical inclusion

Schröder, Wick, Reese, Wriggers and co-authors, *A Selection of Benchmark
Problems in Solid Mechanics and Applied Mathematics*, Archives of
Computational Methods in Engineering 28:713–751 (2021),
[doi:10.1007/s11831-020-09477-3](https://doi.org/10.1007/s11831-020-09477-3),
§5.2. The section is a linear plane-stress problem. A thin stiff ellipse
sits in a square plate, and the curvature at the ends of the major axis
produces a stress concentration. Their quantity of interest is the strain
energy. No closed form is given. The reference

    U_ex = 9.10131116644128e-2

is extrapolated from a p-FEM calculation at p = 30 and p = 47.

## Data taken from the paper

| | |
| --- | --- |
| Plate | square of side L = 2, centred ellipse |
| Semi-axes | r_x = sqrt(0.125), r_y = 0.15 r_x |
| Matrix | E^(1) = 210e3, nu^(1) = 0.3 |
| Inclusion | E^(2) = 210e4, nu^(2) = 0.3 |
| Thickness | 1 |
| Supports | loose bearing: u_x = 0 on x = 0, u_y = 0 on y = 0 |
| Load | uniform traction (100, 0) on x = L |

The same support is stated explicitly for the circular inclusion in §5.1
(normal displacement fixed on the lower and left edges). The traction
direction is the one consistent with a uniaxial tension of intensity 100:
on a homogeneous plate the exact energy is \(2/21\). The stiff inclusion
lowers it to the published value.

## What this package solves

The mesh is a body-fitted ring of bilinear quads. A triangle fan fills the
core of the inclusion, where the stress is smooth. Nodes on the interface
lie on the ellipse; the edges between them are straight, so the geometry is
the inscribed polygon rather than the NURBS ellipse of the paper. Rays
through the four corners of the square are included, and the outer boundary
is the square itself. Sampling is uniform in the ellipse parameter, which
shortens the elements at the pointed tips. Matrix layers are graded toward
the interface.

This is the mechanical problem of §5.2. It is not the 26-element blended
p-mesh, and it is not the twelve-patch hierarchical B-spline mesh of Fig. 28.

A displacement method on a fixed mesh underestimates the strain energy.
With equal moduli the linear solution is exact, because the mesh partitions
the square and both Q4 and T3 contain the linear field. With the two
published moduli the energy rises toward U_ex under refinement and stays
below it. The five meshes written by the script run from 9.0836e-2 at 386
degrees of freedom to 9.0942e-2 at 5122 degrees of freedom. The last gap is
7.8e-4 relative to U_ex.

```bash
julia --project=. scripts/run_inclusion.jl
```

## Transition bands

`scripts/run_inclusion_refine.jl` bisects the mesh about the two tips, one
factor of two per level, and leaves a 2:1 transition on the ring that faces
the finer band. The comparison mesh bisects every sector, so it has the same
spacing at the tip and no transition element.

The local estimator is a Zienkiewicz–Zhu indicator in the plane-stress energy.
Recovered stresses are averaged inside each material; the interface jump is
not an error. An element is called distorted when its scaled Jacobian falls
below 0.5. χ is the separate a-priori figure: the relative energy of the
worst quadratic interpolant. On a square it is already about 1.2, because a
bilinear element does not contain quadratics, and it grows quickly once the
element is skewed.

On the coarse polar mesh, before any transition, distorted elements are about
2% of the area and about 30% of the indicator. That share stays near 30%
through the refinements. The transition contribution is not in that number at
the start. It is 5% of the indicator after one bisection (0.3% of the area),
21% after two (1.5% of the area, and most of that 21% sits on transitions
that are themselves distorted), and 34% after three (7.5% of the area). From
the second bisection the global energy gap stops falling, while the fully
refined mesh keeps moving toward the published energy. The transition band
is where the new local error goes.
