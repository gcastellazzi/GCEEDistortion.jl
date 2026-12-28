# Elliptical inclusion, Schröder et al., Arch. Comput. Methods Eng. 28:713–751 (2021), §5.2.
#
# Plane stress on the square (0, L)². The inclusion is the ellipse centred at
# (L/2, L/2). A loose bearing fixes u_x on x = 0 and u_y on y = 0. The right
# edge carries the uniform traction (t, 0). The published reference is the
# strain energy extrapolated from p-FEM at p = 30 and p = 47.

const INCLUSION_L = 2.0
const INCLUSION_RX = sqrt(0.125)
const INCLUSION_RY = 0.15 * INCLUSION_RX
const MATRIX_E = 210.0e3
const MATRIX_NU = 0.3
const INCLUSION_E = 210.0e4
const INCLUSION_NU = 0.3
const INCLUSION_TRACTION = 100.0
const INCLUSION_THICKNESS = 1.0
const INCLUSION_ENERGY = 9.10131116644128e-2

"""Body-fitted mesh of the elliptical inclusion. Triangles fill the core."""
struct InclusionMesh
    xyz::Matrix{Float64}
    quads::Matrix{Int}
    quad_inclusion::Vector{Bool}
    tris::Matrix{Int}
    left::Vector{Int}
    bottom::Vector{Int}
    traction::Matrix{Int}
    nθ::Int
    nr_in::Int
    nr_out::Int
end

"""Uniaxial plane-stress energy of a homogeneous square under traction `t`."""
function homogeneous_energy(; traction::Real=INCLUSION_TRACTION, young::Real=MATRIX_E,
                            side::Real=INCLUSION_L)
    return 0.5 * traction * (traction / young) * side * side
end

"""Parameters where a ray from the centre meets a corner of the square."""
function _corner_parameters()
    α = atan(INCLUSION_RX / INCLUSION_RY)
    return (-α, α, π - α, π + α, 2π - α)
end

"""Base arc segment counts. Their sum is `n0`, and every arc has at least one edge."""
function _arc_segments(n0::Integer)
    n0 >= 8 || throw(ArgumentError("nθ >= 8 so that each corner arc has an edge"))
    knots = _corner_parameters()
    spans = diff(collect(knots))
    weights = spans ./ sum(spans)
    segs = ones(Int, 4)
    remain = n0 - 4
    raw = weights .* remain
    base = floor.(Int, raw)
    segs .+= base
    leftn = remain - sum(base)
    order = sortperm(raw .- base; rev=true)
    for k in 1:leftn
        segs[order[k]] += 1
    end
    return segs, spans, knots
end

"""Angles with `n0 * 2^level` nodes. Level 0 is [`interface_angles`](@ref)."""
function _theta_grid(n0::Integer, level::Integer)
    segs, spans, knots = _arc_segments(n0)
    mult = 2^level
    θ = Vector{Float64}(undef, n0 * mult)
    p = 1
    for s in 1:4
        nseg = segs[s] * mult
        for k in 0:(nseg - 1)
            θ[p] = knots[s] + spans[s] * k / nseg
            p += 1
        end
    end
    return θ
end

"""Interface angles, one turn from the south-east corner ray, uniform on each arc."""
function interface_angles(nθ::Integer)
    return _theta_grid(nθ, 0)
end

function _square_offset(dx, dy, half)
    ax, ay = abs(dx), abs(dy)
    s = half / max(ax, ay)
    x, y = s * dx, s * dy
    ax >= ay && (x = copysign(half, dx == 0 ? one(dx) : dx))
    ay >= ax && (y = copysign(half, dy == 0 ? one(dy) : dy))
    return x, y
end

function _graded(k, n, growth)
    growth == 1 && return k / n
    return (growth^k - 1) / (growth^n - 1)
end

function _nid(ring, i, nθ)
    return 1 + (ring - 1) * nθ + mod(i, nθ) + 1
end

"""Signed area of one polygon stored row-wise."""
function _shoelace(xyz, conn)
    area = 0.0
    n = length(conn)
    for a in 1:n
        b = a == n ? 1 : a + 1
        area += xyz[conn[a], 1] * xyz[conn[b], 2] - xyz[conn[b], 1] * xyz[conn[a], 2]
    end
    return 0.5 * area
end

"""
    inclusion_mesh(nθ, nr_out; nr_in=2, growth=2)

`nθ` edges around the ellipse, `nr_in` rings in the inclusion (the core inside
the first ring is a triangle fan), `nr_out` rings in the matrix. `growth > 1`
shortens the matrix layers that touch the interface.
"""
function inclusion_mesh(nθ::Integer, nr_out::Integer; nr_in::Integer=2, growth::Real=2.0)
    nθ >= 8 || throw(ArgumentError("nθ >= 8"))
    nr_in >= 1 || throw(ArgumentError("nr_in >= 1"))
    nr_out >= 1 || throw(ArgumentError("nr_out >= 1"))
    growth > 0 || throw(ArgumentError("growth > 0"))
    half = INCLUSION_L / 2
    cx = cy = half
    θ = interface_angles(nθ)
    nr = nr_in + nr_out
    xyz = zeros(1 + nr * nθ, 2)
    xyz[1, :] .= (cx, cy)
    for ring in 1:nr_in
        ρ = ring / nr_in
        for i in 0:(nθ - 1)
            xyz[_nid(ring, i, nθ), 1] = cx + ρ * INCLUSION_RX * cos(θ[i + 1])
            xyz[_nid(ring, i, nθ), 2] = cy + ρ * INCLUSION_RY * sin(θ[i + 1])
        end
    end
    for k in 1:nr_out
        t = _graded(k, nr_out, growth)
        ring = nr_in + k
        for i in 0:(nθ - 1)
            ex = INCLUSION_RX * cos(θ[i + 1])
            ey = INCLUSION_RY * sin(θ[i + 1])
            sx, sy = _square_offset(ex, ey, half)
            xyz[_nid(ring, i, nθ), 1] = cx + (1 - t) * ex + t * sx
            xyz[_nid(ring, i, nθ), 2] = cy + (1 - t) * ey + t * sy
        end
    end
    nquad = (nr_in - 1 + nr_out) * nθ
    quads = Matrix{Int}(undef, nquad, 4)
    quad_inclusion = falses(nquad)
    q = 1
    for ring in 1:(nr - 1)
        for i in 0:(nθ - 1)
            # Outward on the right of increasing θ, so the element is counterclockwise.
            quads[q, 1] = _nid(ring, i, nθ)
            quads[q, 2] = _nid(ring + 1, i, nθ)
            quads[q, 3] = _nid(ring + 1, i + 1, nθ)
            quads[q, 4] = _nid(ring, i + 1, nθ)
            quad_inclusion[q] = ring + 1 <= nr_in
            q += 1
        end
    end
    tris = Matrix{Int}(undef, nθ, 3)
    for i in 0:(nθ - 1)
        tris[i + 1, 1] = 1
        tris[i + 1, 2] = _nid(1, i, nθ)
        tris[i + 1, 3] = _nid(1, i + 1, nθ)
    end
    left = Int[]
    bottom = Int[]
    traction = Matrix{Int}(undef, 0, 2)
    for i in 0:(nθ - 1)
        id = _nid(nr, i, nθ)
        xyz[id, 1] <= 1e-10 && push!(left, id)
        xyz[id, 2] <= 1e-10 && push!(bottom, id)
        id2 = _nid(nr, i + 1, nθ)
        if xyz[id, 1] >= INCLUSION_L - 1e-10 && xyz[id2, 1] >= INCLUSION_L - 1e-10
            traction = vcat(traction, [id id2])
        end
    end
    mesh = InclusionMesh(xyz, quads, quad_inclusion, tris, left, bottom, traction,
                         nθ, nr_in, nr_out)
    minimum(_cell_areas(mesh)) > 0 || throw(ArgumentError("inverted inclusion element"))
    return mesh
end

function _cell_areas(mesh::InclusionMesh)
    areas = Vector{Float64}(undef, size(mesh.quads, 1) + size(mesh.tris, 1))
    for e in axes(mesh.quads, 1)
        areas[e] = _shoelace(mesh.xyz, mesh.quads[e, :])
    end
    offset = size(mesh.quads, 1)
    for e in axes(mesh.tris, 1)
        areas[offset + e] = _shoelace(mesh.xyz, mesh.tris[e, :])
    end
    return areas
end

"""Area of the meshed square. It equals `L²` when the boundary lies on the square."""
mesh_area(mesh::InclusionMesh) = sum(_cell_areas(mesh))

function _add_stiffness(K, femm, geom, u)
    Kg = stiffness(femm, geom, u)
    return K === nothing ? Kg : K + Kg
end

"""
    solve_inclusion(mesh; young_inclusion=INCLUSION_E, young_matrix=MATRIX_E)

Plane-stress solve. The returned energy is `½ uᵀKu`, with the unit thickness
of the benchmark. Dirichlet values are zero, so this is also the work of the
traction.
"""
function solve_inclusion(mesh::InclusionMesh; young_inclusion::Real=INCLUSION_E,
                         young_matrix::Real=MATRIX_E)
    fens = FENodeSet(mesh.xyz)
    geom = NodalField(fens.xyz)
    u = NodalField(zeros(size(mesh.xyz, 1), 2))
    for i in mesh.left
        setebc!(u, i, true, 1, 0.0)
    end
    for i in mesh.bottom
        setebc!(u, i, true, 2, 0.0)
    end
    numberdofs!(u)
    MR = DeforModelRed2DStress
    matrix = MatDeforElastIso(MR, young_matrix, MATRIX_NU)
    inclusion = MatDeforElastIso(MR, young_inclusion, INCLUSION_NU)
    traction = ForceIntensity([INCLUSION_TRACTION, 0.0])
    K = nothing
    F = zeros(nalldofs(u))
    solids = (
        (mesh.quads[.!mesh.quad_inclusion, :], GaussRule(2, 2), matrix),
        (mesh.quads[mesh.quad_inclusion, :], GaussRule(2, 2), inclusion),
        (mesh.tris, TriRule(1), inclusion),
    )
    for (conn, rule, material) in solids
        size(conn, 1) == 0 && continue
        fes = size(conn, 2) == 4 ? FESetQ4(conn) : FESetT3(conn)
        femm = FEMMDeforLinear(MR, IntegDomain(fes, rule, INCLUSION_THICKNESS), material)
        K = _add_stiffness(K, femm, geom, u)
    end
    edge = FESetL2(mesh.traction)
    load = FEMMBase(IntegDomain(edge, GaussRule(1, 2), INCLUSION_THICKNESS))
    F += distribloads(load, geom, u, traction, 2)
    nfree = nfreedofs(u)
    Kff = matrix_blocked_ff(K, nfree)
    rhs = vector_blocked_f(F, nfree)
    Uf = Kff \ rhs
    residual = norm(Kff * Uf - rhs)
    return (energy=0.5 * dot(Uf, rhs), algebraic_residual=residual,
            relative_algebraic_residual=residual / max(norm(rhs), 1e-30),
            elements=size(mesh.quads, 1) + size(mesh.tris, 1),
            nodes=size(mesh.xyz, 1), dofs=2 * size(mesh.xyz, 1), free_dofs=nfree,
            nθ=mesh.nθ, nr_in=mesh.nr_in, nr_out=mesh.nr_out,
            young_inclusion=float(young_inclusion), young_matrix=float(young_matrix))
end
