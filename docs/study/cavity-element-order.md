# Element order on the spherical cavity: H8, H20 and H27

Note for the spherical-cavity example. The benchmark and its two distortion knobs
are described in `README.md`; this note records what changes when the same
six-block O-grid carries the trilinear H8, the serendipity H20 and the
triquadratic H27 hexahedron instead of H8 alone. These are the runs of the Julia campaign,
which leaves the discrete cavity free of load and places the quadratic nodes on the block map;
the numbers of the article are in `python/fead_verification`.

Data: `data/cavity_h8.csv`, `cavity_h20.csv`, `cavity_h27.csv` for the radial
grading, and `cavity_twist_<space>.csv`, `cavity_twist_relax_<space>.csv`,
`cavity_twist_midside_<space>.csv` for the tangential twist. The earlier
H8-only files `cavity.csv` and `cavity_twist.csv` are left as they were;
`cavity_h8.csv` reproduces the first of them to every printed digit. The n = 16
refinement of the twist is in `cavity_twist_<space>_n16.csv`. A quantity that is
not available in a row — because the mesh folded, or because the solve was skipped
or failed its residual — is an empty field.

## How the three spaces share the mesh

Every node of a cell — mid-edge, mid-face and centre included — is placed by the
block map at its own half index, not by averaging corners. So the nodes of the
cavity lie on the sphere of radius `a` to 1.1e-16 and the nodes of the cube on the
cube exactly, whatever the order, and the element edges are curved exactly where
the geometry is. The price is that the mid-side node inherits the grading, which
is what produces the first limit below.

The per-cell indicators follow the space rather than the mesh. `cell_chi` measures
the leading degree the space misses: quadratic for H8, cubic for H20 and H27, which
both contain the complete quadratic. Its rank is therefore out of 18 or out of 30,
and the oracle of `cavity_errors` uses the Taylor monomials of that degree and the
next, degrees two and three for H8 and three and four for the quadratic spaces.

## The rank of an affine cell is nine, in all three spaces

On a single cell that is the affine image of the reference cube, the residual Gram
of the leading degree has rank 9 — out of 18 for H8 and out of 30 for H20 and H27.
The reason is the same in each case: the only monomials of that degree an affine
hexahedron misses are the three pure powers. H8 contains `ξη, ηζ, ζξ` and misses
`ξ², η², ζ²`; H20 and H27 contain every mixed cubic, `ξ²η` and `ξηζ` among them,
and miss `ξ³, η³, ζ³`. The full rank 18 or 30 that every O-grid cell shows is the
distortion, not the degree.

## First limit: the radial grading a quadratic O-grid tolerates

The mid-edge node of the first radial layer is placed at `s = 1/(2·layers)`, so
with `t = s^grade` it takes a fraction `2^-grade` of that layer instead of half of
it. A one-dimensional quadratic through `0, m, 1` has a vanishing derivative at
the first node when `m = 1/4`, so `grade = 2` is the limit. Measured at n = 4:

| grade | H8 det min | H20 det min | H27 det min |
|------:|-----------:|------------:|------------:|
| 1.00  | +4.39e-04  | +4.69e-04   | +4.69e-04   |
| 1.75  | +1.55e-04  | +2.78e-05   | +3.14e-05   |
| 1.90  | +1.26e-04  | +4.12e-06   | +9.68e-06   |
| 1.99  | +1.11e-04  | −6.76e-06   | +8.28e-07   |
| 2.00  | +1.10e-04  | −7.77e-06   | −6.3e-19    |
| 3.00  | +2.75e-05  | −2.44e-05   | −2.44e-05   |

H27 is singular at exactly `grade = 2`, as predicted; H20 gives out a little
earlier because the serendipity map is not the triquadratic one. H8 never sees
this, because its layers are straight. The campaigns therefore run grades
1.0, 1.5, 1.75, 2.0 and 3.0 and record the unusable meshes rather than raising:
20 of the 50 H20 rows and 20 of the 50 H27 rows are `valid=false`.

## Second limit: the quadratic spaces need the relaxation more

With the twist unrelaxed (`relax=:none`), at n = 8 and 20 degrees H8 still has a
positive Jacobian (det min +2.31e-05, q_SJ 0.178) while H20 and H27 are already
folded (det min −1.55e-06). The harmonic relaxation rescues all three up to 45
degrees. Twenty Jacobi sweeps are not enough at 45 degrees for any of them, and
the compound twist (45, 45), Euler angle 62.8 degrees, folds all three.

## Does the twist cost the quadratic spaces less than H8? No — more.

`E_h(45°)/E_h(0°)` at n = 8, harmonic relaxation:

| load        |    H8 |   H20 |   H27 |
|-------------|------:|------:|------:|
| axis        | 1.199 | 1.274 | 1.432 |
| edge        | 1.065 | 1.029 | 1.155 |
| corner      | 1.143 | 1.126 | 1.243 |
| hydrostatic | 0.989 | 1.172 | 1.533 |
| shear       | 1.088 | 0.975 | 1.084 |

The ordering is H8 ≤ H20 < H27 on four of the five loads, and the hydrostatic load
is the sharpest case: the H8 error is untouched by the twist (0.989) while H27 pays
53 per cent. The tangential twist spoils exactly what the quadratic spaces live
on — a map close enough to affine for the complete quadratic to survive pullback —
whereas H8 has no quadratics to lose in the first place.

This is not a geometry effect. At 45 degrees the quadratic meshes are the better
conditioned ones, because their mid-side nodes are relaxed too: minimum scaled
Jacobian 0.193 for H20 and 0.156 for H27 against 0.101 for H8. They are more
valid and less accurate, which is the same separation the wall note makes.

In absolute terms the quadratic spaces of course still win. At the same number of
unknowns — H27 at n = 8 and H8 at n = 16 both have 73824 free dofs on the same
domain — the twisted H27 mesh is 2.9 times more accurate (relative energy error
0.0105 against 0.0307), and 3.3 times on the untwisted mesh.

## Does `ϑ/E_I` stay tight, and does the oracle still rank the cells?

Under the twist, yes. At n = 8 and 45 degrees, over all five loads:

| space | `ϑ/E_I` range | `ρ(E_I, ϑ)` range |
|-------|---------------|-------------------|
| H8    | 1.045 – 1.099 | 0.9969 – 0.9997   |
| H20   | 1.106 – 1.201 | 0.9929 – 0.9976   |
| H27   | 0.849 – 1.053 | 0.9912 – 0.9944   |

The looseness at n = 8 is a resolution effect, not an order effect. Refining to
n = 16 (axis and hydrostatic loads, harmonic relaxation, `midside=:free`) brings
the quadratic contraction back toward one. These rows carry no `E_h` — see the
memory limit below — but `E_I` and `ϑ` are built from the exact field and its
interpolant, so they need no solve and are unaffected by it:

| space | load        | `ϑ/E_I` at 0° | at 20° | at 45° | `ρ` at 45° |
|-------|-------------|--------------:|-------:|-------:|-----------:|
| H8    | axis        | 0.9969 | 1.0044 | 1.0264 | 0.9997 |
| H8    | hydrostatic | 0.9983 | 1.0026 | 1.0121 | 1.0000 |
| H20   | axis        | 1.0154 | 1.0285 | 1.0578 | 0.9977 |
| H20   | hydrostatic | 1.0430 | 1.0794 | 1.0399 | 0.9969 |
| H27   | axis        | 1.0137 | 0.9980 | 0.9392 | 0.9926 |
| H27   | hydrostatic | 1.0372 | 1.0716 | 0.7968 | 0.9932 |

H20 at n = 16 is within 6 per cent of one at 45 degrees, against 11 – 20 per cent
at n = 8, and `ρ` is unchanged at 0.997. So the answer to the peer question is
yes for H20: the contraction and the ranking are as tight at n = 16 as H8's
(1.026 / 0.9997), loosened by a few per cent in `ϑ/E_I` and by three units in the
fourth digit of `ρ`.

H27 is the exception, and it fails in the opposite direction: at 45 degrees it
under-predicts (0.939 axis, 0.797 hydrostatic) rather than over-predicting, and
refining makes that worse, not better (0.849 – 1.053 at n = 8). The cell ranking
survives — `ρ ≥ 0.979` over the whole campaign — so the oracle
still says *which* cells carry the error; it is the magnitude that drifts low.
The centre node is what distinguishes H27 from H20 here: it couples the mid-side
nodes back into the interior of the relaxation (degrees 5 – 6 instead of H20's 2),
so the twisted H27 cell map carries content the degree-four Taylor model does not
see. Across the whole twist sweep, `ρ` decreases monotonically with the angle for
all three spaces, and its minimum over every valid row with `relax=harmonic`
and `midside=free` is 0.9961 for H8, 0.9920 for H20 and 0.9792 for H27 (the H27
minimum is at n = 8, 30 degrees, hydrostatic; the lowest quadratic row at n = 16
is 0.9871, H27 at 20 degrees, hydrostatic).

Under the radial grading, no — and this is the one place the generalisation does
not carry over. Averaged over the five loads at n = 8:

| space | grade 1.0 | grade 1.5 | grade 1.75 |
|-------|-----------|-----------|------------|
| H8    | 0.9994    | 0.9995    | 0.9994     |
| H20   | 0.9974    | 0.7372    | 0.8025     |
| H27   | 0.9976    | 0.5472    | 0.3453     |

(mean `ρ(E_I, ϑ)`; the worst single H27 row is 0.0674). On the ungraded O-grid the
oracle is as tight for the quadratic spaces as for H8. As soon as the grading
pushes the radial mid-side node toward the quarter point, the degree-three and
degree-four model stops ranking the cells: the cells that carry the error are the
nearly degenerate ones, where the leading Taylor term is no longer what is being
measured. `ϑ/E_I` drifts to 0.82 – 0.97 at the same time, so the contraction
under-predicts. The geometry indicators do not see it either — `q_SJ` stays at
0.577 and `chi_max` between 2.1 and 2.6 — so the failure is of the asymptotic
model, not of the mesh measure.

If the graded quadratic case is wanted in the paper, the honest statement is that
the oracle is a distortion predictor for the quadratic spaces only away from the
grading limit, and the twist is the knob that keeps it meaningful at every order.

## Third limit: the quadratic spaces at n = 16 do not fit in memory

This is a limit of the machine, not of the method, but it decides what can be
reported. The Cholesky factor of the twisted mesh grows faster than the dof count:

| space | n  | free dofs | `nnz(A)`   | `nnz(L)`      | factor |
|-------|---:|----------:|-----------:|--------------:|-------:|
| H8    |  8 |     9 264 |    684 288 |     5 910 622 | 0.07 GB |
| H8    | 16 |    73 824 |  5 722 694 |   166 233 271 | 1.9 GB  |
| H20   |  8 |    36 960 |  6 000 110 |    76 862 543 | 0.9 GB  |
| H20   | 12 |   124 560 | 20 778 360 |   530 925 434 | 5.9 GB  |
| H27   |  8 |    73 824 | 13 271 824 |   124 321 908 | 1.4 GB  |
| H27   | 12 |   248 976 | 45 786 356 |   789 751 629 | 8.8 GB  |

Extrapolating the last column, n = 16 needs roughly 19 GB for H20 and 28 GB for
H27 against this machine's 24 GB. The failure is quiet and then loud: the first
H20/H27 run at n = 16 returned a factor whose relative algebraic residual was
1e-5 to 6e-3, and a second run of the same command segfaulted inside the OpenBLAS
`dgemm` kernel that CHOLMOD's supernodal factorization calls. Note that this is
*not* ill-conditioning — the table above was measured with a residual of 1e-15 at
every size up to H27 at n = 12, and the spread of the factor's diagonal is only
about 1e2 even at 45 degrees.

Two guards came out of it. `solve_cavity` now runs up to four steps of iterative
refinement with the same factor when the relative residual exceeds 1e-12, which
costs one triangular solve each and never fires on a mesh that fits. And `E_h` —
the only reported quantity that reads the finite element solution — is written as
`NaN` whenever the residual exceeds 1e-8 or `--no-solve` skipped the solve, so a
factorization that failed quietly cannot be read as a discretisation error.

The consequence for the comparison: at n = 16 the quadratic spaces can be given
`E_I`, `ϑ` and the correlations but not `E_h`. The accuracy comparison against H8
is therefore made at matched dofs instead — H27 at n = 8 and H8 at n = 16 both
have 73824 free dofs — where both solves are clean at 1e-15.

## The mid-side nodes of the twist

They are free unknowns of the relaxation on the element edge graph
(`midside=:free`), not values carried along with their corners. For H20 this is
provably the same problem: a mid-edge node has exactly its two corners as graph
neighbours, so its harmonic condition is that it be their average, and a corner is
adjacent to mid-side nodes only, so eliminating them returns the corner-graph
Laplacian. The two agree to 2e-16, and every row of
`cavity_twist_midside_h20.csv` with `relax=harmonic` is identical between the two
rules. For H27 the cell-centre node couples back into the mid-face equations, so
they differ: 0.8 per cent in the corner displacements, 2 per cent at the mid-sides,
and 8 per cent in `E_h` at 45 degrees (2.76e-05 carried against 2.98e-05 free).

The choice does matter when the smoothing is not run to convergence. With twenty
Jacobi sweeps at 45 degrees, `:free` folds both quadratic meshes (det min
−1.66e-05 for H20, −1.97e-05 for H27) while `:carried` does not (+9.97e-06 and
+8.61e-06). So `:free` is the right default for the harmonic limit the paper uses,
and `:carried` is the more robust rule for an under-relaxed sweep.

## Edge curvature

`cell_nonaffinity` now reads the non-affine content off the Legendre modes of the
cell map, which reproduces the H8 bilinear and trilinear coefficients exactly and
adds an edge-curvature coefficient. It is zero for H8 by construction, 0.081 on
the ungraded quadratic O-grid, and 0.136 – 0.147 on the graded one — the grading,
not the twist, is what curves the edges. The twist leaves it at 0.081 at every
angle, which is another way of saying that the twist shears the cells without
bending them.
