# Successive tip refinements of the elliptical inclusion.
#
# A band of rings next to the interface is bisected in the ellipse parameter,
# and only inside a sector about each tip. Where a coarse element faces two
# fine edges it keeps one element and takes the shared midside node: that is
# the 2:1 transition. The radial grading stops one factor of two short of a
# jump, so the enriched edges are E (outer arc), W (inner arc), or both.
#
# The local estimator is the Zienkiewicz–Zhu energy indicator of the computed
# plane-stress solution. q_SJ < 0.5 marks a distorted element, the screening
# convention used with the scaled Jacobian. χ is the a-priori relative
# interpolation error of the worst in-plane quadratic, in the same energy.

const DISTORTION_Q = 0.5

struct RefineCell
    conn::Vector{Int}
    edges::String
    inclusion::Bool
    tip::Bool
end

struct RefinedInclusion
    xyz::Matrix{Float64}
    cells::Vector{RefineCell}
    tris::Matrix{Int}
    left::Vector{Int}
    bottom::Vector{Int}
    traction::Matrix{Int}
    level::Int
    uniform::Bool
    n0::Int
end

function _tip_slots(n0::Integer, tip::Real)
    θ = _theta_grid(n0, 0)
    mark = falses(n0)
    for s in 1:n0
        a1 = s == n0 ? θ[1] + 2π : θ[s + 1]
        mid = (θ[s] + a1) / 2
        d0 = abs(atan(sin(mid), cos(mid)))
        dπ = abs(atan(sin(mid - π), cos(mid - π)))
        mark[s] = min(d0, dπ) <= tip
    end
    return mark
end

function _slot_mult(level::Integer, n0::Integer, nr_in::Integer, nr_out::Integer,
                    tip::Real, uniform::Bool)
    nr = nr_in - 1 + nr_out
    mark = _tip_slots(n0, tip)
    M = ones(Int, nr, n0)
    for j in 1:nr
        steps = j < nr_in ? (nr_in - 1 - j) : (j - nr_in)
        m = uniform ? 2^level : 2^max(0, level - steps)
        for s in 1:n0
            M[j, s] = (uniform || mark[s]) ? m : 1
        end
    end
    uniform && return M
    changed = true
    while changed
        changed = false
        for j in 1:nr, s in 1:n0
            for ss in (mod1(s - 1, n0), mod1(s + 1, n0))
                if M[j, s] > 2 * M[j, ss]
                    M[j, ss] = div(M[j, s], 2)
                    changed = true
                end
            end
            for jj in (j - 1, j + 1)
                (1 <= jj <= nr) || continue
                if M[j, s] > 2 * M[jj, s]
                    M[jj, s] = div(M[j, s], 2)
                    changed = true
                end
            end
        end
    end
    return M
end

function _corner_indices(j::Integer, M::Matrix{Int}, level::Integer)
    n0 = size(M, 2)
    unit = 2^level
    idx = Int[]
    for s in 1:n0
        step = div(unit, M[j, s])
        a0 = (s - 1) * unit
        for t in 0:(M[j, s] - 1)
            push!(idx, mod(a0 + t * step, n0 * unit))
        end
    end
    return idx
end

function _station(ring::Integer, ang::Real, nr_in::Integer, nr_out::Integer, growth::Real)
    half = INCLUSION_L / 2
    ex, ey = INCLUSION_RX * cos(ang), INCLUSION_RY * sin(ang)
    if ring <= nr_in
        ρ = ring / nr_in
        return half + ρ * ex, half + ρ * ey
    end
    t = _graded(ring - nr_in, nr_out, growth)
    sx, sy = _square_offset(ex, ey, half)
    return half + (1 - t) * ex + t * sx, half + (1 - t) * ey + t * sy
end

function _inside_ellipse(x, y)
    half = INCLUSION_L / 2
    return ((x - half) / INCLUSION_RX)^2 + ((y - half) / INCLUSION_RY)^2 <= 1 + 1e-8
end

"""
    refine_inclusion(level; n0=16, nr_in=2, nr_out=4, growth=2, tip=0.45, uniform=false)

`level` successive bisections about the two tips. `uniform=true` bisects every
sector, so the mesh has no transition element and the same tip spacing.
"""
function refine_inclusion(level::Integer; n0::Integer=16, nr_in::Integer=2,
                          nr_out::Integer=4, growth::Real=2.0, tip::Real=0.45,
                          uniform::Bool=false)
    level >= 0 || throw(ArgumentError("level >= 0"))
    n0 >= 8 || throw(ArgumentError("n0 >= 8"))
    nr_in >= 2 || throw(ArgumentError("nr_in >= 2"))
    nr_out >= 1 || throw(ArgumentError("nr_out >= 1"))
    M = _slot_mult(level, n0, nr_in, nr_out, tip, uniform)
    nr = size(M, 1)
    unit = 2^level
    nf = n0 * unit
    θ = _theta_grid(n0, level)
    mark = _tip_slots(n0, tip)
    ring_idx = Vector{Vector{Int}}(undef, nr + 1)
    for r in 1:(nr + 1)
        idx = Int[]
        r <= nr && append!(idx, _corner_indices(r, M, level))
        r > 1 && append!(idx, _corner_indices(r - 1, M, level))
        ring_idx[r] = sort!(unique(idx))
    end
    ids = Dict{Tuple{Int,Int},Int}()
    xy = Tuple{Float64,Float64}[(INCLUSION_L / 2, INCLUSION_L / 2)]
    for r in 1:(nr + 1), ia in ring_idx[r]
        push!(xy, _station(r, θ[ia + 1], nr_in, nr_out, growth))
        ids[(r, ia)] = length(xy)
    end
    xyz = Matrix{Float64}(undef, length(xy), 2)
    for (i, p) in pairs(xy)
        xyz[i, 1] = p[1]
        xyz[i, 2] = p[2]
    end
    nid(r, ia) = ids[(r, mod(ia, nf))]
    cells = RefineCell[]
    for j in 1:nr
        steps = j < nr_in ? (nr_in - 1 - j) : (j - nr_in)
        for s in 1:n0
            step = div(unit, M[j, s])
            a0 = (s - 1) * unit
            for t in 0:(M[j, s] - 1)
                ia = a0 + t * step
                ib = ia + step
                conn = Int[nid(j, ia), nid(j + 1, ia), nid(j + 1, ib), nid(j, ib)]
                mids = Int[]
                letters = Char[]
                if step > 1
                    mid = ia + div(step, 2)
                    if haskey(ids, (j + 1, mod(mid, nf)))
                        push!(letters, 'E')
                        push!(mids, nid(j + 1, mid))
                    end
                    if haskey(ids, (j, mod(mid, nf)))
                        push!(letters, 'W')
                        push!(mids, nid(j, mid))
                    end
                end
                append!(conn, mids)
                centre = sum(xyz[conn[1:4], :]; dims=1) ./ 4
                edges = canon_edges(String(letters))
                push!(cells, RefineCell(conn, edges,
                                         _inside_ellipse(centre[1], centre[2]),
                                         mark[s] && steps == 0))
            end
        end
    end
    idx1 = ring_idx[1]
    tris = Matrix{Int}(undef, length(idx1), 3)
    for k in eachindex(idx1)
        ia = idx1[k]
        ib = idx1[mod1(k + 1, length(idx1))]
        tris[k, :] .= (1, nid(1, ia), nid(1, ib))
    end
    left, bottom = Int[], Int[]
    traction_rows = Tuple{Int,Int}[]
    outer = ring_idx[nr + 1]
    for k in eachindex(outer)
        id = nid(nr + 1, outer[k])
        id2 = nid(nr + 1, outer[mod1(k + 1, length(outer))])
        xyz[id, 1] <= 1e-10 && push!(left, id)
        xyz[id, 2] <= 1e-10 && push!(bottom, id)
        if xyz[id, 1] >= INCLUSION_L - 1e-10 && xyz[id2, 1] >= INCLUSION_L - 1e-10
            push!(traction_rows, (id, id2))
        end
    end
    traction = Matrix{Int}(undef, length(traction_rows), 2)
    for (k, (a, b)) in pairs(traction_rows)
        traction[k, 1] = a
        traction[k, 2] = b
    end
    mesh = RefinedInclusion(xyz, cells, tris, left, bottom, traction, level, uniform, n0)
    for cell in cells
        _shoelace(xyz, cell.conn[1:4]) > 0 || throw(ArgumentError("inverted quad"))
    end
    for e in axes(tris, 1)
        _shoelace(xyz, tris[e, :]) > 0 || throw(ArgumentError("inverted triangle"))
    end
    return mesh
end

"""Isoparametric area of one transition or bilinear quad."""
function _cell_area(cell::RefineCell, xyz::AbstractMatrix)
    rule = qrule(cell.edges, 4)
    coords = xyz[cell.conn, :]
    area = 0.0
    for q in 1:rule.npts
        _, _, detJ = _quad_map(cell.edges, coords, rule.param_coords[q, 1], rule.param_coords[q, 2])
        area += rule.weights[q] * detJ
    end
    return area
end

"""Area of the refined square, quads plus the core fan."""
function refined_area(mesh::RefinedInclusion)
    area = sum(_cell_area(cell, mesh.xyz) for cell in mesh.cells)
    for e in axes(mesh.tris, 1)
        _, _, detJ = _tri_map(mesh.xyz[mesh.tris[e, :], :], 1 / 3, 1 / 3)
        area += 0.5 * detJ
    end
    return area
end

function _plane_D(young::Real, nu::Real)
    c = young / (1 - nu * nu)
    μ = young / (2 * (1 + nu))
    return [c c * nu 0.0; c * nu c 0.0; 0.0 0.0 μ]
end

"""Physical shape derivatives. `detJ` is the reference-square Jacobian."""
function _quad_map(edges::AbstractString, coords::AbstractMatrix, ξ::Real, η::Real)
    N, G = qshapes(edges, ξ, η)
    J = coords' * G
    return N, G / J, det(J)
end

function _tri_map(coords::AbstractMatrix, ξ::Real, η::Real)
    N = [1 - ξ - η, ξ, η]
    G = [-1.0 -1.0; 1.0 0.0; 0.0 1.0]
    J = coords' * G
    return N, G / J, det(J)
end

function _strain(dN::AbstractMatrix, u::AbstractMatrix)
    return [dot(dN[:, 1], u[:, 1]), dot(dN[:, 2], u[:, 2]),
            dot(dN[:, 2], u[:, 1]) + dot(dN[:, 1], u[:, 2])]
end

function _quad_stress(edges, coords, u, D, ξ, η)
    N, dN, detJ = _quad_map(edges, coords, ξ, η)
    return N, dN, detJ, D * _strain(dN, u)
end

"""Scaled Jacobian, worst-quadratic χ and the samples used for both."""
function _quality_chi(cell::RefineCell, xyz::AbstractMatrix, D::AbstractMatrix)
    coords = xyz[cell.conn, :]
    corners = coords[1:4, :]
    centre = vec(sum(corners; dims=1) ./ 4)
    samples = (-0.85, -0.25, 0.25, 0.85)
    qSJ = Inf
    for ξ in samples, η in samples
        _, G = qshapes(cell.edges, ξ, η)
        J = coords' * G
        d = det(J)
        d > 0 || return 0.0, Inf
        qSJ = min(qSJ, d / (norm(J[:, 1]) * norm(J[:, 2])))
    end
    rule = qrule(cell.edges, 4)
    pc, w = rule.param_coords, vec(rule.weights)
    grads = ((x, y) -> (2x, 0.0), (x, y) -> (y, x), (x, y) -> (0.0, 2y))
    Ggram = zeros(6, 6)
    Sgram = zeros(6, 6)
    nodal = zeros(size(coords, 1), 6)
    for (k, grad) in enumerate(grads)
        for a in axes(coords, 1)
            X, Y = coords[a, 1] - centre[1], coords[a, 2] - centre[2]
            p = k == 1 ? X^2 : (k == 2 ? X * Y : Y^2)
            nodal[a, k] = p
            nodal[a, k + 3] = p
        end
    end
    for q in eachindex(w)
        _, dN, detJ = _quad_map(cell.edges, coords, pc[q, 1], pc[q, 2])
        detJ > 0 || throw(ArgumentError("nonpositive Jacobian in χ"))
        N, = qshapes(cell.edges, pc[q, 1], pc[q, 2])
        x = dot(N, coords[:, 1]) - centre[1]
        y = dot(N, coords[:, 2]) - centre[2]
        exact = zeros(3, 6)
        interp = zeros(3, 6)
        for k in 1:3
            px, py = grads[k](x, y)
            exact[:, k] = [px, 0.0, py]
            exact[:, k + 3] = [0.0, py, px]
            interp[:, k] = _strain(dN, [nodal[:, k] zeros(size(coords, 1))])
            interp[:, k + 3] = _strain(dN, [zeros(size(coords, 1)) nodal[:, k + 3]])
        end
        residual = exact - interp
        weight = w[q] * detJ * INCLUSION_THICKNESS
        Ggram += weight * (residual' * D * residual)
        Sgram += weight * (exact' * D * exact)
    end
    λ = maximum(eigvals(Symmetric(Ggram), Symmetric(Sgram)))
    return qSJ, sqrt(max(λ, 0.0))
end

"""
    solve_refined(mesh; young_inclusion=INCLUSION_E, young_matrix=MATRIX_E)

Plane-stress solve plus the local estimator. `eta_*` are shares of the
Zienkiewicz–Zhu indicator. A distorted element has `q_SJ < DISTORTION_Q`.
"""
function solve_refined(mesh::RefinedInclusion; young_inclusion::Real=INCLUSION_E,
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
    materials = Dict(false => MatDeforElastIso(MR, young_matrix, MATRIX_NU),
                     true => MatDeforElastIso(MR, young_inclusion, INCLUSION_NU))
    Ds = Dict(false => _plane_D(young_matrix, MATRIX_NU),
              true => _plane_D(young_inclusion, INCLUSION_NU))
    K = nothing
    F = zeros(nalldofs(u))
    grouped = Dict{Tuple{String,Bool},Vector{Int}}()
    for (i, cell) in pairs(mesh.cells)
        push!(get!(grouped, (cell.edges, cell.inclusion), Int[]), i)
    end
    for ((edges, inclusion), ids) in grouped
        nn = length(mesh.cells[ids[1]].conn)
        conn = Matrix{Int}(undef, length(ids), nn)
        for (r, id) in pairs(ids)
            conn[r, :] = mesh.cells[id].conn
        end
        femm = FEMMDeforLinear(MR, IntegDomain(qset(edges, conn), qrule(edges, 2),
                                               INCLUSION_THICKNESS), materials[inclusion])
        Kg = stiffness(femm, geom, u)
        K = K === nothing ? Kg : K + Kg
    end
    if size(mesh.tris, 1) > 0
        femm = FEMMDeforLinear(MR, IntegDomain(FESetT3(mesh.tris), TriRule(1),
                                               INCLUSION_THICKNESS), materials[true])
        K = K + stiffness(femm, geom, u)
    end
    load = FEMMBase(IntegDomain(FESetL2(mesh.traction), GaussRule(1, 2), INCLUSION_THICKNESS))
    F += distribloads(load, geom, u, ForceIntensity([INCLUSION_TRACTION, 0.0]), 2)
    nfree = nfreedofs(u)
    Kff = matrix_blocked_ff(K, nfree)
    rhs = vector_blocked_f(F, nfree)
    Uf = Kff \ rhs
    residual = norm(Kff * Uf - rhs)
    scattersysvec!(u, Uf)
    # Recovered stress is averaged only inside one material. The interface
    # jump is physical, and a single nodal average would invent an error there.
    sigma = Dict(false => zeros(size(mesh.xyz, 1), 3), true => zeros(size(mesh.xyz, 1), 3))
    weight = Dict(false => zeros(size(mesh.xyz, 1)), true => zeros(size(mesh.xyz, 1)))
    for cell in mesh.cells
        coords = mesh.xyz[cell.conn, :]
        uu = u.values[cell.conn, :]
        D = Ds[cell.inclusion]
        rule = qrule(cell.edges, 2)
        for q in 1:rule.npts
            N, _, detJ, stress = _quad_stress(cell.edges, coords, uu, D,
                                              rule.param_coords[q, 1], rule.param_coords[q, 2])
            factor = rule.weights[q] * detJ * INCLUSION_THICKNESS
            for a in eachindex(cell.conn)
                sigma[cell.inclusion][cell.conn[a], :] .+= N[a] * factor * stress
                weight[cell.inclusion][cell.conn[a]] += N[a] * factor
            end
        end
    end
    for e in axes(mesh.tris, 1)
        conn = mesh.tris[e, :]
        coords = mesh.xyz[conn, :]
        N, dN, detJ = _tri_map(coords, 1 / 3, 1 / 3)
        stress = Ds[true] * _strain(dN, u.values[conn, :])
        factor = 0.5 * detJ * INCLUSION_THICKNESS
        for a in 1:3
            sigma[true][conn[a], :] .+= N[a] * factor * stress
            weight[true][conn[a]] += N[a] * factor
        end
    end
    for key in (false, true), i in eachindex(weight[key])
        weight[key][i] > 0 && (sigma[key][i, :] ./= weight[key][i])
    end
    records = NamedTuple[]
    for cell in mesh.cells
        coords = mesh.xyz[cell.conn, :]
        uu = u.values[cell.conn, :]
        D = Ds[cell.inclusion]
        qSJ, chi = _quality_chi(cell, mesh.xyz, D)
        eta2 = 0.0
        rule = qrule(cell.edges, 2)
        invD = inv(D)
        for q in 1:rule.npts
            N, _, detJ, stress = _quad_stress(cell.edges, coords, uu, D,
                                              rule.param_coords[q, 1], rule.param_coords[q, 2])
            recovered = sigma[cell.inclusion][cell.conn, :]' * N
            diff = recovered - stress
            eta2 += rule.weights[q] * detJ * INCLUSION_THICKNESS * dot(diff, invD * diff)
        end
        area = _cell_area(cell, mesh.xyz)
        push!(records, (edges=cell.edges, inclusion=cell.inclusion, tip=cell.tip,
                        qSJ=qSJ, chi=chi, eta2=max(eta2, 0.0), area=area,
                        transition=cell.edges != "", distorted=qSJ < DISTORTION_Q))
    end
    eta = sum(r -> r.eta2, records; init=0.0)
    share(pred) = eta == 0 ? 0.0 : sum(r -> pred(r) ? r.eta2 : 0.0, records; init=0.0) / eta
    area_sum = sum(r -> r.area, records; init=0.0)
    ashare(pred) = area_sum == 0 ? 0.0 : sum(r -> pred(r) ? r.area : 0.0, records; init=0.0) / area_sum
    function maxchi(pred)
        vals = [r.chi for r in records if pred(r)]
        return isempty(vals) ? NaN : maximum(vals)
    end
    energy = 0.5 * dot(Uf, rhs)
    paper = young_inclusion == INCLUSION_E && young_matrix == MATRIX_E
    return (level=mesh.level, uniform=mesh.uniform, n0=mesh.n0,
            elements=length(mesh.cells) + size(mesh.tris, 1),
            quads=length(mesh.cells),
            transitions=count(r -> r.transition, records),
            distorted=count(r -> r.distorted, records),
            nodes=size(mesh.xyz, 1), dofs=2 * size(mesh.xyz, 1), free_dofs=nfree,
            energy=energy,
            relative_gap=paper ? (INCLUSION_ENERGY - energy) / INCLUSION_ENERGY : NaN,
            algebraic_residual=residual,
            relative_algebraic_residual=residual / max(norm(rhs), 1e-30),
            eta2=eta,
            eta_transition=share(r -> r.transition),
            eta_distorted=share(r -> r.distorted),
            eta_both=share(r -> r.transition && r.distorted),
            eta_tip=share(r -> r.tip),
            area_transition=ashare(r -> r.transition),
            area_distorted=ashare(r -> r.distorted),
            area_tip=ashare(r -> r.tip),
            chi_transition=maxchi(r -> r.transition),
            chi_regular=maxchi(r -> !r.transition),
            chi_distorted=maxchi(r -> r.distorted),
            qSJ_min=minimum(r.qSJ for r in records),
            records=records)
end
