# Transition elements and geometric distortion

Note for the perforated-wall example. It records what the literature implies for a
transition element under a controlled distortion.

## What is being joined

A 2:1 transition replaces a hanging-node constraint by an element whose trace
on the coarse face is exactly the pair of fine traces. Wu, Sze and Lo (2009)
compare compatible, incompatible, enhanced-strain and hybrid-stress families
with midside nodes on selected edges and faces. Lo, Wu and Sze (2010) put
those elements in a 1-irregular adaptive loop and estimate the error from a
recovered stress. Duczek, Saputra and Gravenkamp (2020) build the same kind of
interface by transfinite interpolation and make the trace obstruction
explicit: one quadratic polynomial on the coarse edge does not match two
piecewise linear fine edges between the nodes. Nodal agreement is not enough.

The element in this package is the low-order extrusion with piecewise linear edges, not an
implementation of those families. On the reference square

    b_S(ξ, η) = (1 − |ξ|)(1 − η) / 2,    b_N(ξ, η) = (1 − |ξ|)(1 + η) / 2

is added only on a refined side, and half of it is removed from each corner of
that side. Extrusion in ζ gives 10 nodes, or 12 when both η-faces are refined.
Unrefined cells stay 8-node. The basis is nodal and a partition of unity. The
shared midpoint is an ordinary displacement unknown. There is no penalty and
no multiplier.

The absolute value is not a polynomial. Its derivative jumps at ξ = 0, so the
quadrature rule is a tensor product of two Gauss rules in ξ. A polynomial edge
bubble would be smooth and would not match the fine traces.

## What distortion does, and what it does not do

Three different failures are easy to mix together.

1. The element mapping ceases to be invertible. For the wall family that
   happens at δ = 1, when one edge collapses. For every δ in [0, 1) the
   Jacobian stays positive. That is a validity certificate, not an accuracy
   certificate.
2. Interpolation of a particular field gets worse. The Gram matrix of the
   monomial residuals measures this. It depends on the approximation space, so
   a scaled Jacobian, which is a function of the mapping alone, cannot see it.
3. The assembled elastic error gets worse. That also depends on the load. On
   this wall the two quadratic fields
   u = 10^{-3} x² e_y and u = 10^{-3} y² e_x
   share the geometry and not the error.

Straight edges do not remove the second failure. The midpoint is placed at the
average of the corners, the hats cancel from the geometry, and every face
stays planar. The displacement space still contains the rigid motions and the
affine fields. What changes with δ is which physical quadratics remain in that
space after pullback.

On the coarse cell [0, 1/2] × [1, 3/2] the coefficient of XY is 0.3 − 2δ. At
δ = 0.15 the cell is affine and the elastic Gram of the eighteen homogeneous
quadratic channels drops from rank 12 to rank 9. That is a cancellation locus
of one cell. It is not a minimum of the error on the wall.

The same distinction is already in the element literature. Lee and Bathe
(1993) showed that isoparametric completeness in the reference coordinates
does not give completeness in the physical coordinates once the element is
distorted. Arnold, Boffi and Bonizzoni (2015) give the corresponding statement
for pullbacks on curvilinear cubes. Pfefferkorn and Betsch (2021, 2023) design
the strain space so that selected distorted configurations keep exactness;
their elements are Petrov–Galerkin, so a symmetric displacement Gram does not
certify them. Gao et al. (2017) correlate hex quality metrics with elliptic
solves and still do not obtain a metric that replaces the field.

Knupp's scaled Jacobian is 1 for any positive diagonal Jacobian, including a
very flat box. On the wall it can remain near 0.7 while the patch error of
u = 10^{-3} x² e_y has already grown. The inverse condition number sees the
collapsing edge more clearly and still does not know which displacement
component is being approximated. Cubit's interval 0.5 ≤ q_SJ ≤ 1 is a
screening convention for linear hexahedra, not a tolerance for this space.

## What the benchmark is allowed to claim

The domain, the opening and the boundary surfaces are fixed. Only interior
nodes move, and only inside the left pier. A fine mesh of ordinary H8 elements
is given the same physical map. The ratio of the two errors at equal δ
therefore contains the cost of coarsening the piers; it is not a pure
shape-function penalty. Both meshes are loaded by the exact boundary
displacement and the exact Navier force of a quadratic field. The opening is
not traction free, and the solution has no stress singularity.

A 20% rise of the patch error is a line drawn on this path. It is not a
general element-quality threshold. A 5% global relative-error test accepts
every sampled distortion for one field at n = 1 and rejects the undistorted
mesh for the other field. The tolerance has to name the space, the field and
the norm.

## Reproduction

From `GCEEDistortion.jl`, after `scripts/dev_finetools.jl`:

    julia --project=. test/runtests.jl
    julia --project=. scripts/run_wall.jl --order=10

`--full` adds the n = 2 level. The Python package remains the source of the
manufactured Poisson and H8/H20/H27 catalogues.
