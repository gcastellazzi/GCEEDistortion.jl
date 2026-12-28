# Spherical cavity in a remote uniform stress: a linear-elastic benchmark with an
# exact solution, a traction-free surface, and no body force.
#
# The cube [-L, L]^3 with a centered cavity of radius a is meshed by a six-block
# O-grid. The displacement of the unbounded solution is prescribed on the cube, so
# there is no truncation error. The grading of the radial layers moves interior
# nodes only, which keeps the boundary nodes fixed while the shape of the cells
# changes. Physical cells of the same mesh carry several remote stress states, so
# the comparison is one geometry and different fields.
#
# The same O-grid carries the trilinear H8, the serendipity H20 and the triquadratic
# H27 hexahedron. Every node of a cell, mid-edge and mid-face ones included, is
# placed by the block map itself and not by averaging corners, so the nodes of the
# cavity lie exactly on the sphere of radius a and the nodes of the cube exactly on
# the cube whatever the element order.

"""Remote stress `S`, cavity radius `a`, Young's modulus and Poisson's ratio."""
struct CavityField
    S::Matrix{Float64}
    a::Float64
    E::Float64
    ν::Float64
end

CavityField(S::AbstractMatrix; a::Real=0.4, E::Real=YOUNG, ν::Real=POISSON) =
    CavityField(Matrix{Float64}(S), float(a), float(E), float(ν))

"""
    cavity_displacement(f, x)

Exact displacement for a remote stress `S`:

    u = ε∞ x + a³/(2μ(7-5ν)) [5(1-2ν) S x / r³ + (15/2) (xᵀSx) x / r⁵ - (1/2)(6-5ν) tr(S) x / r³]
             + a⁵/(2μ(7-5ν)) [3 S x / r⁵ - (15/2) (xᵀSx) x / r⁷ + (3/2) tr(S) x / r⁵]

with `ε∞ = ((1+ν) S - ν tr(S) I) / E`. Equilibrium and the cavity traction are
checked by `test/test_cavity.jl`.
"""
function cavity_displacement(f::CavityField, x::AbstractVector)
    S, a, E, ν = f.S, f.a, f.E, f.ν
    μ = E / (2 * (1 + ν))
    trS = tr(S)
    Sx = S * x
    xSx = dot(x, Sx)
    r = sqrt(dot(x, x))
    scale = 1 / (2μ * (7 - 5ν))
    far = ((1 + ν) .* Sx .- (ν * trS) .* x) ./ E
    a3 = a^3 * scale
    a5 = a^5 * scale
    return far .+
           a3 .* (5 * (1 - 2ν) .* Sx ./ r^3 .+ (15 // 2) * xSx .* x ./ r^5 .-
                  ((6 - 5ν) / 2 * trS) .* x ./ r^3) .+
           a5 .* (3 .* Sx ./ r^5 .- (15 // 2) * xSx .* x ./ r^7 .+ ((3 // 2) * trS) .* x ./ r^5)
end

"""Displacement gradient `g[i, j] = ∂u_i / ∂x_j` of the exact field."""
cavity_gradient(f::CavityField, x::AbstractVector) =
    ForwardDiff.jacobian(y -> cavity_displacement(f, y), x)

"""Cauchy stress of the exact field."""
function cavity_stress(f::CavityField, x::AbstractVector)
    g = cavity_gradient(f, x)
    μ = f.E / (2 * (1 + f.ν))
    λ = f.E * f.ν / ((1 + f.ν) * (1 - 2f.ν))
    return μ .* (g .+ g') .+ (λ * tr(g)) .* Matrix(1.0I, 3, 3)
end

# --------------------------------------------------------------------------
# Element spaces
# --------------------------------------------------------------------------

"""Exponent triples of total degree `d`, graded lexicographic."""
_exponents(d::Integer) = Tuple((i, j, d - i - j) for i in d:-1:0 for j in (d - i):-1:0)

const _EDGE_CACHE = Dict{Symbol,Vector{Tuple{Int,Int}}}()

const _PARENT_CACHE = Dict{Symbol,Vector{Vector{Int}}}()

"""The hexahedral spaces of the benchmark: trilinear, serendipity, triquadratic."""
const CAVITY_SPACES = (:H8, :H20, :H27)

const _H20_REF = Float64[
    -1 -1 -1;  1 -1 -1;  1  1 -1; -1  1 -1
    -1 -1  1;  1 -1  1;  1  1  1; -1  1  1
     0 -1 -1;  1  0 -1;  0  1 -1; -1  0 -1
     0 -1  1;  1  0  1;  0  1  1; -1  0  1
    -1 -1  0;  1 -1  0;  1  1  0; -1  1  0
]

const _H27_REF = vcat(_H20_REF,
                      Float64[0 0 -1; 0 -1 0; 1 0 0; 0 1 0; -1 0 0; 0 0 1; 0 0 0])

"""
    cavity_space_nodes(space)

Reference coordinates of the nodes of `space`, one node per row, in the FinEtools
order: the eight corners first, then the mid-edge nodes, then (for `:H27`) the six
mid-face nodes and the centre.
"""
function cavity_space_nodes(space::Symbol)
    space === :H8 && return H8_CORNERS
    space === :H20 && return _H20_REF
    space === :H27 && return _H27_REF
    throw(ArgumentError("space must be one of $CAVITY_SPACES, got :$space"))
end

"""Number of nodes per cell of `space`."""
cavity_space_nnodes(space::Symbol) = size(cavity_space_nodes(space), 1)

const _H20_FES = FESetH20(reshape(collect(1:20), 1, 20))
const _H27_FES = FESetH27(reshape(collect(1:27), 1, 27))

"""Shape values `N[a]` and reference derivatives `G[a, d] = ∂N_a/∂ξ_d` of `space`."""
function cavity_shapes(space::Symbol, ξ::Real, η::Real, ζ::Real)
    space === :H8 && return shapes("", ξ, η, ζ)
    pc = [float(ξ), float(η), float(ζ)]
    fes = space === :H20 ? _H20_FES : (space === :H27 ? _H27_FES :
          throw(ArgumentError("space must be one of $CAVITY_SPACES, got :$space")))
    return vec(bfun(fes, pc)), Matrix{Float64}(bfundpar(fes, pc))
end

"""FinEtools element set of `space` for a connectivity table."""
function cavity_feset(space::Symbol, conn::AbstractMatrix)
    space === :H8 && return FESetH8(conn)
    space === :H20 && return FESetH20(conn)
    space === :H27 && return FESetH27(conn)
    throw(ArgumentError("space must be one of $CAVITY_SPACES, got :$space"))
end

"""Points per axis of the stiffness rule: two for H8, three for the quadratic spaces."""
cavity_gauss_order(space::Symbol) = space === :H8 ? 2 : 3

"""
    cavity_space_edges(space)

Node pairs of the element edge graph: for `:H8` the twelve corner edges, and for the
quadratic spaces the half-edges corner–mid-edge, together with mid-edge–mid-face and
mid-face–centre for `:H27`. Two nodes are joined when their reference coordinates
differ in one axis only, by one node spacing.
"""
function cavity_space_edges(space::Symbol)
    get!(_EDGE_CACHE, space) do
        ref = cavity_space_nodes(space)
        step = space === :H8 ? 2.0 : 1.0
        out = Tuple{Int,Int}[]
        for p in axes(ref, 1), q in (p + 1):size(ref, 1)
            d = ref[q, :] .- ref[p, :]
            count(!iszero, d) == 1 && maximum(abs, d) == step && push!(out, (p, q))
        end
        return out
    end
end

"""
    cavity_space_parents(space)

For every node of `space`, the corner nodes whose average is its reference position:
two for a mid-edge node, four for a mid-face node, eight for the centre, and none
for a corner. Used by the `:carried` option of the twist relaxation.
"""
function cavity_space_parents(space::Symbol)
    get!(_PARENT_CACHE, space) do
        ref = cavity_space_nodes(space)
        out = [Int[] for _ in axes(ref, 1)]
        for a in 9:size(ref, 1), c in 1:8
            all(d -> iszero(ref[a, d]) || ref[c, d] == ref[a, d], 1:3) && push!(out[a], c)
        end
        return out
    end
end

"""Monomials whose interpolation residual defines `cell_chi`: the leading degree the space misses."""
cavity_chi_exponents(space::Symbol) = space === :H8 ? _exponents(2) : _exponents(3)

"""Default `cell_chi` rule: one more point per axis for the quadratic spaces."""
cavity_chi_order(space::Symbol) = space === :H8 ? 3 : 4

"""
    cavity_taylor_exponents(space)

Taylor monomials of the oracle: the leading degree the space does not reproduce and
the one after it. H8 reproduces affine fields, so it is degrees two and three; H20
and H27 both contain the complete quadratic, so it is degrees three and four.
"""
cavity_taylor_exponents(space::Symbol) =
    space === :H8 ? (_exponents(2)..., _exponents(3)...) : (_exponents(3)..., _exponents(4)...)

# --------------------------------------------------------------------------
# Mesh
# --------------------------------------------------------------------------

"""A six-block O-grid: node coordinates, connectivity, node flags and element space."""
struct CavityMesh
    xyz::Matrix{Float64}
    conn::Matrix{Int}
    outer::BitVector
    cavity::BitVector
    n::Int
    layers::Int
    a::Float64
    grade::Float64
    space::Symbol
end

function _oblock(axis::Int, sign::Int, u::Real, v::Real, s::Real, a::Real, L::Real, grade::Real)
    idx = [i for i in 1:3 if i != axis]
    p = zeros(3)
    p[axis] = sign
    p[idx[1]] = tan(u * pi / 4)
    p[idx[2]] = tan(v * pi / 4)
    inner = a .* p ./ norm(p)
    t = s^grade
    return (1 - t) .* inner .+ t .* (L .* p)
end

"""
    cavity_mesh(n; layers=n, a=0.4, L=1.0, grade=1.0, space=:H8)

`n × n` cells per cube face and `layers` cells from the cavity to the cube; the
cube face is gridded equiangularly. `grade > 1` pulls the interior layers toward
the cavity. The nodes of both boundaries do not depend on `grade`.

`space` is `:H8`, `:H20` or `:H27`. The mid-edge, mid-face and centre nodes of the
quadratic spaces are placed by the block map at the half index, so they are not the
averages of the corners: the cavity nodes stay on the sphere and the cube nodes on
the cube, and the element edges are curved where the geometry is.
"""
function cavity_mesh(n::Integer; layers::Integer=n, a::Real=0.4, L::Real=1.0,
                     grade::Real=1.0, space::Symbol=:H8)
    0 < a < L || throw(ArgumentError("need 0 < a < L"))
    off = (cavity_space_nodes(space) .+ 1) ./ 2
    nn = size(off, 1)
    ids = Dict{NTuple{3,Int},Int}()
    points = Vector{Vector{Float64}}()
    flags = Vector{Int}()
    function node!(axis, sign, fi, fj, fk)
        s = fk / layers
        x = _oblock(axis, sign, -1 + 2fi / n, -1 + 2fj / n, s, a, L, grade)
        # Shared block interfaces coincide to roundoff, and the key merges them.
        key = (round(Int, x[1] * 1e9), round(Int, x[2] * 1e9), round(Int, x[3] * 1e9))
        return get!(ids, key) do
            push!(points, x)
            push!(flags, s == 0 ? 1 : (s == 1 ? 2 : 0))
            length(points)
        end
    end
    rows = Vector{Vector{Int}}()
    _, G0 = shapes("", 0.0, 0.0, 0.0)
    for axis in 1:3, sign in (-1, 1), i in 0:(n - 1), j in 0:(n - 1), k in 0:(layers - 1)
        corners = [node!(axis, sign, i + off[a_, 1], j + off[a_, 2], k + off[a_, 3])
                   for a_ in 1:8]
        # Positive orientation, tested at the cell center. Swapping the two in-plane
        # index directions reverses it, and for H8 it is the permutation 1 4 3 2 5 8 7 6.
        X = reduce(vcat, permutedims.(points[corners]))
        o = det(X' * G0) < 0 ? off[:, [2, 1, 3]] : off
        push!(rows, [node!(axis, sign, i + o[a_, 1], j + o[a_, 2], k + o[a_, 3])
                     for a_ in 1:nn])
    end
    xyz = reduce(vcat, permutedims.(points))
    conn = reduce(vcat, permutedims.(rows))
    return CavityMesh(xyz, conn, BitVector(flags .== 2), BitVector(flags .== 1),
                      Int(n), Int(layers), float(a), float(grade), space)
end

const _CUBIC_AND_QUADRATIC = cavity_taylor_exponents(:H8)

"""
    taylor_coefficients(f, x0; exponents=_CUBIC_AND_QUADRATIC)

Taylor coefficients `D^α u_i(x₀)/α!`: one row per monomial, one column per component.
The derivative tensors are built by repeated differentiation, so any degree works.
"""
function taylor_coefficients(f::CavityField, x0::AbstractVector;
                             exponents=_CUBIC_AND_QUADRATIC)
    maxdeg = maximum(sum, exponents)
    c = zeros(length(exponents), 3)
    for i in 1:3
        ui = y -> cavity_displacement(f, y)[i]
        # D[k] is the k-th derivative tensor flattened column-major, so the entry of
        # ∂_{i1}…∂_{ik} u sits at i1 + 3(i2-1) + 9(i3-1) + …
        D = Vector{Vector{Float64}}(undef, maxdeg)
        cur = y -> ForwardDiff.gradient(ui, y)
        D[1] = cur(x0)
        for k in 2:maxdeg
            prev = cur
            cur = y -> vec(ForwardDiff.jacobian(prev, y))
            D[k] = cur(x0)
        end
        for (k, α) in enumerate(exponents)
            ind = reduce(vcat, [fill(d, α[d]) for d in 1:3])
            denom = prod(factorial(α[d]) for d in 1:3)
            pos = 1 + sum((ind[t] - 1) * 3^(t - 1) for t in eachindex(ind))
            c[k, i] = D[length(ind)][pos] / denom
        end
    end
    return c
end

"""Shape values, reference derivatives and weights of a tensor rule, cached per space and order."""
struct CellRule
    pc::Matrix{Float64}
    w::Vector{Float64}
    N::Vector{Vector{Float64}}
    G::Vector{Matrix{Float64}}
end

const _RULE_CACHE = Dict{Tuple{Symbol,Int},CellRule}()

function cell_rule(space::Symbol, order::Integer)
    return get!(_RULE_CACHE, (space, Int(order))) do
        pc, w = tensor_rule("", order)
        N = Vector{Vector{Float64}}(undef, size(pc, 1))
        G = Vector{Matrix{Float64}}(undef, size(pc, 1))
        for q in axes(pc, 1)
            N[q], G[q] = cavity_shapes(space, pc[q, 1], pc[q, 2], pc[q, 3])
        end
        CellRule(pc, w, N, G)
    end
end

"""
    cell_quality(X; space=:H8, points_per_axis=5)

Sampled minimum scaled Jacobian and inverse condition number of one cell, and the
smallest sampled Jacobian determinant.
"""
function cell_quality(X::AbstractMatrix; space::Symbol=:H8, points_per_axis::Integer=5)
    grid = range(-1.0, 1.0; length=points_per_axis)
    qSJ, qICN, detmin = Inf, Inf, Inf
    for ξ in grid, η in grid, ζ in grid
        _, G = cavity_shapes(space, ξ, η, ζ)
        J = X' * G
        d = det(J)
        columns = norm(J[:, 1]) * norm(J[:, 2]) * norm(J[:, 3])
        # A quadratic map can be exactly singular at a sampled point, which is a
        # degenerate cell and not an error: both measures are then reported as zero.
        qSJ = min(qSJ, iszero(columns) ? 0.0 : d / columns)
        qICN = min(qICN, iszero(d) ? 0.0 : 3 / (norm(J) * norm(inv(J))))
        detmin = min(detmin, d)
    end
    return qSJ, qICN, detmin
end

const _LEGENDRE_MODES = ((1, 0, 0), (0, 1, 0), (0, 0, 1),
                         (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1),
                         (2, 0, 0), (0, 2, 0), (0, 0, 2))

_legendre(p::Integer, t::Real) = p == 0 ? 1.0 : (p == 1 ? float(t) : (3t^2 - 1) / 2)

"""
    cell_nonaffinity(X; space=:H8, order=4)

Non-affine content of the cell map, relative to its affine size: the largest
bilinear coefficient, the trilinear one, and the largest edge-curvature coefficient.
The coefficients are the Legendre modes of the map over the reference cube, so for
H8 the first two are exactly the trilinear coefficients of the corner expansion and
the third vanishes; a quadratic space is the only one that can curve an edge.
"""
function cell_nonaffinity(X::AbstractMatrix; space::Symbol=:H8, order::Integer=4)
    r = cell_rule(space, order)
    acc = zeros(length(_LEGENDRE_MODES), 3)
    for q in eachindex(r.w)
        x = X' * r.N[q]
        for (m, e) in enumerate(_LEGENDRE_MODES)
            p = r.w[q] * prod(_legendre(e[d], r.pc[q, d]) for d in 1:3)
            @views acc[m, :] .+= p .* x
        end
    end
    for (m, e) in enumerate(_LEGENDRE_MODES)
        @views acc[m, :] ./= prod(2 / (2e[d] + 1) for d in 1:3)
    end
    nm(m) = norm(view(acc, m, :))
    size_ = (nm(1) + nm(2) + nm(3)) / 3
    bil = max(nm(4), nm(5), nm(6)) / size_
    return bil, nm(7) / size_, max(nm(8), nm(9), nm(10)) / size_
end

"""
    cell_chi(X; space=:H8, order=cavity_chi_order(space), exponents=cavity_chi_exponents(space))

Worst relative elastic interpolation error over the homogeneous vector fields of the
leading degree the space misses — quadratic for H8, cubic for H20 and H27 — about the
cell centre, and the rank of their elastic residual Gram matrix. The rank is out of
`3 ×` the number of scalar monomials: 18 for H8 and 30 for the quadratic spaces.
`exponents` overrides the degree, which is how a quadratic space can be asked about
the quadratics it does reproduce.
"""
function cell_chi(X::AbstractMatrix; space::Symbol=:H8,
                  order::Integer=cavity_chi_order(space),
                  exponents=cavity_chi_exponents(space))
    r = cell_rule(space, order)
    ex = exponents
    m = length(ex)
    center = vec(sum(view(X, 1:8, :); dims=1)) ./ 8
    mn, _ = _monomials(X .- center', ex)
    nq = length(r.w)
    wg = zeros(nq)
    pts = zeros(nq, 3)
    dNs = Vector{Matrix{Float64}}(undef, nq)
    for q in 1:nq
        J = X' * r.G[q]
        dNs[q] = r.G[q] / J
        wg[q] = r.w[q] * det(J)
        pts[q, :] = (r.N[q]' * X) .- center'
    end
    _, dm = _monomials(pts, ex)
    R = copy(dm)
    for q in 1:nq, k in 1:m, d in 1:3
        R[q, k, d] -= dot(view(dNs[q], :, d), view(mn, :, k))
    end
    G = gram_from_gradients(R, wg)
    S = gram_from_gradients(dm, wg)
    ev = eigvals(Symmetric(G))
    rank = count(>(maximum(ev) * 1e-10), ev)
    # On a folded cell some quadrature weights are negative and the Gram of the
    # channels themselves stops being positive definite, so the relative measure
    # has no meaning: it is reported as NaN and the cell is recorded as invalid
    # by whichever study asked for it.
    issuccess(cholesky(Symmetric(S); check=false)) || return NaN, rank
    λ = maximum(eigvals(Symmetric(G), Symmetric(S)))
    return sqrt(max(λ, 0.0)), rank
end

"""Geometry indicators of each cell: `qSJ`, `qICN`, `chi`, `rank`, `bilinear`, `trilinear`, `curvature`."""
function cavity_geometry(mesh::CavityMesh; points_per_axis::Integer=5,
                         order::Integer=cavity_chi_order(mesh.space))
    nc = size(mesh.conn, 1)
    out = (qSJ=zeros(nc), qICN=zeros(nc), chi=zeros(nc), rank=zeros(Int, nc),
           bilinear=zeros(nc), trilinear=zeros(nc), curvature=zeros(nc), detmin=zeros(nc))
    space = mesh.space
    for c in 1:nc
        X = mesh.xyz[mesh.conn[c, :], :]
        out.qSJ[c], out.qICN[c], out.detmin[c] = cell_quality(X; space, points_per_axis)
        out.bilinear[c], out.trilinear[c], out.curvature[c] = cell_nonaffinity(X; space)
        out.chi[c], out.rank[c] = cell_chi(X; space, order)
    end
    return out
end

"""Stiffness of the mesh with the outer nodes constrained, ready for several fields."""
function assemble_cavity(mesh::CavityMesh; E::Real=YOUNG, ν::Real=POISSON)
    fens = FENodeSet(mesh.xyz)
    geom = NodalField(fens.xyz)
    u = NodalField(zeros(size(mesh.xyz, 1), 3))
    for i in eachindex(mesh.outer)
        mesh.outer[i] || continue
        for d in 1:3
            setebc!(u, i, true, d, 0.0)
        end
    end
    numberdofs!(u)
    fes = cavity_feset(mesh.space, mesh.conn)
    femm = FEMMDeforLinear(DeforModelRed3D,
                           IntegDomain(fes, GaussRule(3, cavity_gauss_order(mesh.space))),
                           MatDeforElastIso(DeforModelRed3D, float(E), float(ν)))
    K = stiffness(femm, geom, u)
    nfree = nfreedofs(u)
    Kff = matrix_blocked_ff(K, nfree)
    Kfd = matrix_blocked_fd(K, nfree)
    return (u=u, Kff=Kff, Kfd=Kfd, factor=cholesky(Symmetric(Kff)), nfree=nfree)
end

"""Finite element displacement for one field, as a `nodes × 3` matrix."""
function solve_cavity(mesh::CavityMesh, system, f::CavityField)
    nn = size(mesh.xyz, 1)
    prescribed = zeros(nn, 3)
    for i in 1:nn
        mesh.outer[i] || continue
        prescribed[i, :] = cavity_displacement(f, mesh.xyz[i, :])
    end
    dofnums = system.u.dofnums
    Ud = zeros(size(system.Kfd, 2))
    for i in 1:nn, d in 1:3
        k = dofnums[i, d]
        k > system.nfree && (Ud[k - system.nfree] = prescribed[i, d])
    end
    rhs = -(system.Kfd * Ud)
    scale = max(norm(rhs), 1e-300)
    Uf = system.factor \ rhs
    residual = norm(system.Kff * Uf - rhs) / scale
    # A single direct solve of a large quadratic mesh can leave a relative residual
    # far above roundoff (1e-3 was measured on H27 at n = 16). A few steps of
    # iterative refinement reuse the same factor, cost one triangular solve each,
    # and bring the residual back to where the trilinear meshes already are.
    for _ in 1:4
        residual <= 1e-12 && break
        Uf += system.factor \ (rhs - system.Kff * Uf)
        residual = norm(system.Kff * Uf - rhs) / scale
    end
    U = copy(prescribed)
    for i in 1:nn, d in 1:3
        k = dofnums[i, d]
        k <= system.nfree && (U[i, d] = Uf[k])
    end
    return U, residual
end

"""
    cavity_errors(mesh, f, U; order=5)

Cell-wise squared elastic errors, oracle and diagonal-only contraction, with the
exact squared energy norm. Errors are integrated from the exact gradient. The Taylor
monomials of the oracle are the leading degree the space misses and the next one.
"""
function cavity_errors(mesh::CavityMesh, f::CavityField, U::AbstractMatrix; order::Integer=5)
    space = mesh.space
    r = cell_rule(space, order)
    N, Gr, w = r.N, r.G, r.w
    nq = length(w)
    nnode = size(mesh.conn, 2)
    exps = cavity_taylor_exponents(space)
    μ = f.E / (2 * (1 + f.ν))
    λ = f.E * f.ν / ((1 + f.ν) * (1 - 2f.ν))
    energy(g) = 2μ * ((g[1, 1]^2 + g[2, 2]^2 + g[3, 3]^2) +
                      ((g[1, 2] + g[2, 1])^2 + (g[2, 3] + g[3, 2])^2 + (g[3, 1] + g[1, 3])^2) / 2) +
                λ * (g[1, 1] + g[2, 2] + g[3, 3])^2
    nc = size(mesh.conn, 1)
    EI, Eh, En, ϑ, ϑd = zeros(nc), zeros(nc), zeros(nc), zeros(nc), zeros(nc)
    m = length(exps)
    N0, _ = cavity_shapes(space, 0.0, 0.0, 0.0)
    for c in 1:nc
        conn = mesh.conn[c, :]
        X = mesh.xyz[conn, :]
        nodal = reduce(vcat, permutedims.(cavity_displacement(f, X[a, :]) for a in 1:nnode))
        computed = U[conn, :]
        # Taylor polynomial about x_K = F_K(0).
        xK = vec(N0' * X)
        coef = taylor_coefficients(f, xK; exponents=exps)
        mn, _ = _monomials(X .- xK', exps)
        pts = zeros(nq, 3)
        dNs = Vector{Matrix{Float64}}(undef, nq)
        wg = zeros(nq)
        for q in 1:nq
            J = X' * Gr[q]
            dNs[q] = Gr[q] / J
            wg[q] = w[q] * det(J)
            pts[q, :] = (N[q]' * X) .- xK'
        end
        _, dm = _monomials(pts, exps)
        Rq = zeros(m, 3)
        for q in 1:nq
            dN = dNs[q]
            x = (N[q]' * X)'
            exact = cavity_gradient(f, vec(x))
            ge = exact .- nodal' * dN
            gh = exact .- computed' * dN
            EI[c] += energy(ge) * wg[q]
            Eh[c] += energy(gh) * wg[q]
            En[c] += energy(exact) * wg[q]
            # Monomial residual gradients, then the contractions.
            Rq .= view(dm, q, :, :) .- (mn' * dN)
            gp = coef' * Rq
            ϑ[c] += energy(gp) * wg[q]
            for k in 1:m, i in 1:3
                s = Rq[k, 1]^2 + Rq[k, 2]^2 + Rq[k, 3]^2
                ϑd[c] += coef[k, i]^2 * (μ * s + (λ + μ) * Rq[k, i]^2) * wg[q]
            end
        end
    end
    return (EI=EI, Eh=Eh, En=En, oracle=ϑ, diagonal=ϑd)
end

"""Named remote stress states; each has unit largest principal stress, scaled by `1e-3`."""
function cavity_load(name::Symbol)
    s = 1e-3
    d(v) = (w = normalize(float.(v)); w * w')
    if name == :axis
        return s .* d([0, 0, 1])
    elseif name == :edge
        return s .* d([1, 0, 1])
    elseif name == :corner
        return s .* d([1, 1, 1])
    elseif name == :hydrostatic
        return s .* Matrix(1.0I, 3, 3)
    elseif name == :shear
        return s .* [0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]
    end
    throw(ArgumentError("unknown load $name"))
end

_pearson(a, b) = begin
    x, y = a .- sum(a) / length(a), b .- sum(b) / length(b)
    dot(x, y) / (norm(x) * norm(y))
end

"""
    cavity_study(levels, grades, loads; a=0.4, order=5, space=:H8)

One row per solve. Each mesh is factored once and carries every load. A mesh with a
nonpositive Jacobian is recorded as invalid instead of raising, so a sweep can be
pushed past the grading a space tolerates: the mid-edge node of the first radial
layer sits at `2^-grade` of it, so a quadratic cell is singular at the cavity for
`grade = 2` and folded beyond it, while the trilinear cell is not.
Returns the summary rows and the local data of the requested cases.
"""
function cavity_study(levels, grades, loads; a::Real=0.4, order::Integer=5,
                      space::Symbol=:H8, keep=(n, g, load) -> false)
    rows = NamedTuple[]
    locals = Dict{Tuple{Int,Float64,Symbol},NamedTuple}()
    for n in levels, g in grades
        mesh = cavity_mesh(n; a, grade=g, space)
        geo = cavity_geometry(mesh)
        if minimum(geo.detmin) <= 0
            for load in loads
                push!(rows, _grade_row(space, n, g, load, mesh, geo, nothing, 0, false))
            end
            continue
        end
        system = assemble_cavity(mesh)
        for load in loads
            f = CavityField(cavity_load(load); a)
            U, residual = solve_cavity(mesh, system, f)
            e = cavity_errors(mesh, f, U; order)
            near = [norm(sum(mesh.xyz[mesh.conn[c, 1:8], :]; dims=1) ./ 8) < 1.5a
                    for c in axes(mesh.conn, 1)]
            push!(rows, _grade_row(space, n, g, load, mesh, geo,
                                   (e=e, residual=residual, near=near), system.nfree, true))
            if keep(n, float(g), load)
                locals[(n, float(g), load)] = (EI=sqrt.(e.EI), Eh=sqrt.(e.Eh), oracle=sqrt.(e.oracle),
                                               qSJ=geo.qSJ, qICN=geo.qICN, chi=geo.chi)
            end
        end
    end
    return rows, locals
end

function _grade_row(space, n, g, load, mesh, geo, sol, nfree, valid)
    common = (space=space, n=Int(n), grade=float(g), load=load, cells=size(mesh.conn, 1),
              nodes=size(mesh.xyz, 1), valid=valid, free_dofs=nfree,
              q_SJ=minimum(geo.qSJ), q_ICN=minimum(geo.qICN), det_min=minimum(geo.detmin),
              chi_max=maximum(geo.chi), rank_min=minimum(geo.rank), rank_max=maximum(geo.rank),
              bilinear_max=maximum(geo.bilinear), trilinear_max=maximum(geo.trilinear),
              curvature_max=maximum(geo.curvature))
    if !valid
        nan = NaN
        return merge(common, (E_I=nan, E_h=nan, norm_exact=nan, relative_error=nan,
                              near_E_h=nan, near_E_I=nan, oracle=nan, diagonal=nan,
                              rho_oracle=nan, rho_SJ=nan, rho_ICN=nan, rho_chi=nan,
                              relative_algebraic_residual=nan))
    end
    e, near = sol.e, sol.near
    # Only `E_h` reads the finite element solution, so only `E_h` is invalidated when
    # the factorization fails to deliver its relative residual (see `_twist_row`).
    solved = sol.residual <= 1e-8
    return merge(common,
                 (E_I=sqrt(sum(e.EI)),
                  E_h=solved ? sqrt(sum(e.Eh)) : NaN,
                  norm_exact=sqrt(sum(e.En)),
                  relative_error=solved ? sqrt(sum(e.Eh) / sum(e.En)) : NaN,
                  near_E_h=solved ? sqrt(sum(e.Eh[near])) : NaN,
                  near_E_I=sqrt(sum(e.EI[near])),
                  oracle=sqrt(sum(e.oracle)), diagonal=sqrt(sum(e.diagonal)),
                  rho_oracle=_pearson(sqrt.(e.EI), sqrt.(e.oracle)),
                  rho_SJ=_pearson(sqrt.(e.EI), 1 .- geo.qSJ),
                  rho_ICN=_pearson(sqrt.(e.EI), 1 .- geo.qICN),
                  rho_chi=_pearson(sqrt.(e.EI), geo.chi),
                  relative_algebraic_residual=sol.residual))
end
