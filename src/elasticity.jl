# Small-strain isotropic elasticity on the wall, assembled with FinEtools.
# Error integrals use the same engineering strain energy as the stiffness.

const YOUNG = 1.0
const POISSON = 0.3

"""Lamé shear modulus for [`YOUNG`](@ref) and [`POISSON`](@ref)."""
shear_modulus() = YOUNG / (2 * (1 + POISSON))

"""Engineering elasticity matrix, shear entries equal to `μ`."""
function elastic_matrix()
    μ = shear_modulus()
    λ = YOUNG * POISSON / ((1 + POISSON) * (1 - 2 * POISSON))
    D = zeros(6, 6)
    D[1:3, 1:3] .= λ
    for i in 1:3
        D[i, i] += 2μ
    end
    for i in 4:6
        D[i, i] = μ
    end
    return D
end

"""`(u_x, u_y, u_z)` of a manufactured displacement. The factor `10^{-3}` matches Paper B."""
function displacement(field::Symbol, x::Real, y::Real, z::Real)
    s = 1e-3
    if field == :wall_x
        return (0.0, s * x * x, 0.0)
    elseif field == :wall_y
        return (s * y * y, 0.0, 0.0)
    elseif field == :affine
        return (s * (x + 2y - z), s * (-2x + y + z), s * (x - y + 3z))
    elseif field == :rigid
        return (s * (-y + 2z + 1), s * (x - 3z - 2), s * (-2x + 3y + 3))
    else
        throw(ArgumentError("unknown field $field"))
    end
end

"""Displacement gradient `g[i, j] = ∂u_i / ∂x_j`."""
function displacement_gradient(field::Symbol, x::Real, y::Real, z::Real)
    s = 1e-3
    g = zeros(3, 3)
    if field == :wall_x
        g[2, 1] = 2s * x
    elseif field == :wall_y
        g[1, 2] = 2s * y
    elseif field == :affine
        g .= s .* [1.0 2.0 -1.0; -2.0 1.0 1.0; 1.0 -1.0 3.0]
    elseif field == :rigid
        g .= s .* [0.0 -1.0 2.0; 1.0 0.0 -3.0; -2.0 3.0 0.0]
    else
        throw(ArgumentError("unknown field $field"))
    end
    return g
end

"""Navier body force. It is constant for the two quadratic wall fields."""
function body_force(field::Symbol)
    μ = shear_modulus()
    if field == :wall_x
        return [0.0, -μ * 2e-3, 0.0]
    elseif field == :wall_y
        return [-μ * 2e-3, 0.0, 0.0]
    elseif field in (:affine, :rigid)
        return [0.0, 0.0, 0.0]
    else
        throw(ArgumentError("unknown field $field"))
    end
end

"""Strain energy density `ε : σ` from a displacement gradient."""
function strain_energy(g::AbstractMatrix, D::AbstractMatrix=elastic_matrix())
    e = [g[1, 1], g[2, 2], g[3, 3],
         g[1, 2] + g[2, 1], g[2, 3] + g[3, 2], g[3, 1] + g[1, 3]]
    return dot(e, D * e)
end

"""
    physical_maps(edges, coords, order)

Shape values, physical shape derivatives, physical quadrature locations and
weights that already include `det J`.
"""
function physical_maps(edges::AbstractString, coords::AbstractMatrix, order::Integer)
    pc, wref = tensor_rule(edges, order)
    nq, nn = size(pc, 1), size(coords, 1)
    N = zeros(nq, nn)
    dN = zeros(nq, nn, 3)
    x = zeros(nq, 3)
    w = zeros(nq)
    for q in 1:nq
        Nv, G = shapes(edges, pc[q, 1], pc[q, 2], pc[q, 3])
        J = coords' * G
        detJ = det(J)
        detJ > 0 || throw(ArgumentError("Nonpositive Jacobian"))
        N[q, :] = Nv
        dN[q, :, :] = G / J
        x[q, :] = Nv' * coords
        w[q] = wref[q] * detJ
    end
    return N, dN, x, w
end

function _gradient(dNq::AbstractMatrix, values::AbstractMatrix)
    return values' * dNq
end

"""Squared elastic norms of the interpolation and finite-element errors on one cell."""
function cell_errors(cell::WallCell, xyz::AbstractMatrix, uh::AbstractMatrix,
                     field::Symbol, order::Integer)
    coords = xyz[cell.conn, :]
    _, dN, x, w = physical_maps(cell.edges, coords, order)
    nodal = zeros(size(coords, 1), 3)
    for a in axes(coords, 1)
        nodal[a, :] .= displacement(field, coords[a, 1], coords[a, 2], coords[a, 3])
    end
    computed = uh[cell.conn, :]
    EI = 0.0
    Eh = 0.0
    En = 0.0
    for q in axes(w, 1)
        exact = displacement_gradient(field, x[q, 1], x[q, 2], x[q, 3])
        EI += strain_energy(exact - _gradient(dN[q, :, :], nodal)) * w[q]
        Eh += strain_energy(exact - _gradient(dN[q, :, :], computed)) * w[q]
        En += strain_energy(exact) * w[q]
    end
    return EI, Eh, En
end

const QUADRATIC = ((2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2))

function _monomials(points::AbstractMatrix, exponents=QUADRATIC)
    n, m = size(points, 1), length(exponents)
    values = zeros(n, m)
    grads = zeros(n, m, 3)
    for (k, e) in enumerate(exponents)
        for p in 1:n
            values[p, k] = prod(points[p, d]^e[d] for d in 1:3)
            for d in 1:3
                e[d] == 0 && continue
                grads[p, k, d] = e[d] * prod(points[p, j]^(e[j] - (j == d)) for j in 1:3)
            end
        end
    end
    return values, grads
end

"""Elastic Gram matrix of scalar-field gradients packed as three displacement channels."""
function gram_from_gradients(gradients::AbstractArray{<:Real,3}, weights::AbstractVector)
    q, n, _ = size(gradients)
    nd = 3n
    D = elastic_matrix()
    G = zeros(nd, nd)
    B = zeros(6, nd)
    for iq in 1:q
        fill!(B, 0.0)
        for k in 1:n
            dx, dy, dz = gradients[iq, k, 1], gradients[iq, k, 2], gradients[iq, k, 3]
            ix, iy, iz = 3(k - 1) .+ (1, 2, 3)
            B[1, ix] = dx
            B[2, iy] = dy
            B[3, iz] = dz
            B[4, ix] = dy
            B[4, iy] = dx
            B[5, iy] = dz
            B[5, iz] = dy
            B[6, iz] = dx
            B[6, ix] = dz
        end
        G += (B' * (D * B)) * weights[iq]
    end
    return G
end

"""
    quadratic_gram(cell, xyz; order=8)

Elastic Gram of the eighteen homogeneous quadratic vector channels about the
mean of the eight corners, and the Gram of the channels themselves.
"""
function quadratic_gram(cell::WallCell, xyz::AbstractMatrix; order::Integer=8)
    coords = xyz[cell.conn, :]
    _, dN, x, w = physical_maps(cell.edges, coords, order)
    center = vec(sum(coords[1:8, :]; dims=1) ./ 8)
    mn, _ = _monomials(coords .- center')
    _, dm = _monomials(x .- center')
    R = copy(dm)
    for q in axes(w, 1), k in 1:6, d in 1:3
        R[q, k, d] -= dot(dN[q, :, d], mn[:, k])
    end
    return gram_from_gradients(R, w), gram_from_gradients(dm, w)
end

"""Number of positive eigenvalues of the quadratic residual Gram."""
function quadratic_rank(cell::WallCell, xyz::AbstractMatrix; order::Integer=8)
    G, _ = quadratic_gram(cell, xyz; order)
    ev = eigvals(Symmetric(G))
    return count(>(maximum(ev) * 1e-10), ev)
end

"""
    worst_quadratic(mesh; order=10)

Largest relative elastic interpolation error of a homogeneous quadratic on the
affected transition cells. `NaN` when the mesh has none.
"""
function worst_quadratic(mesh::WallMesh; order::Integer=10)
    chi = NaN
    for cell in mesh.cells
        cell.region == :transition && in_patch(cell) || continue
        G, S = quadratic_gram(cell, mesh.xyz; order)
        λ = maximum(eigvals(Symmetric(G), Symmetric(S)))
        chi = isnan(chi) ? sqrt(max(λ, 0.0)) : max(chi, sqrt(max(λ, 0.0)))
    end
    return chi
end

"""Minimum scaled Jacobian and inverse condition number on a tensor grid."""
function sampled_quality(mesh::WallMesh; points_per_axis::Integer=5)
    points_per_axis >= 2 || throw(ArgumentError("at least two sample points per axis"))
    grid = range(-1.0, 1.0; length=points_per_axis)
    qSJ = Inf
    qICN = Inf
    detmin = Inf
    for cell in mesh.cells
        coords = mesh.xyz[cell.conn, :]
        for ξ in grid, η in grid, ζ in grid
            _, G = shapes(cell.edges, ξ, η, ζ)
            J = coords' * G
            d = det(J)
            d > 0 || throw(ArgumentError("Quality requires a positive Jacobian"))
            columns = [norm(J[:, k]) for k in 1:3]
            sj = d / prod(columns)
            icn = 3 / (norm(J) * norm(inv(J)))
            qSJ = min(qSJ, sj)
            qICN = min(qICN, icn)
            detmin = min(detmin, d)
        end
    end
    return qSJ, qICN, detmin
end

"""Corner determinants of the unenriched geometry. The minimum is a certificate for this extrusion."""
function certified_det_min(mesh::WallMesh)
    detmin = Inf
    corners = H8_CORNERS
    for cell in mesh.cells
        coords = mesh.xyz[cell.conn, :]
        for a in axes(corners, 1)
            _, G = shapes(cell.edges, corners[a, 1], corners[a, 2], corners[a, 3])
            detmin = min(detmin, det(coords' * G))
        end
    end
    return detmin
end

"""Geometry indicators attached to one wall mesh."""
function wall_metrics(mesh::WallMesh; order::Integer=10, points_per_axis::Integer=5)
    qSJ, qICN, _ = sampled_quality(mesh; points_per_axis)
    return (q_SJ=qSJ, q_ICN=qICN, certified_det_min=certified_det_min(mesh),
            worst_transition_quadratic=worst_quadratic(mesh; order))
end

function _sets(mesh::WallMesh)
    groups = Dict{String,Vector{Int}}()
    for (i, cell) in pairs(mesh.cells)
        push!(get!(groups, cell.edges, Int[]), i)
    end
    sets = Tuple{String,Any}[]
    for (edges, ids) in groups
        nn = length(mesh.cells[first(ids)].conn)
        conn = Matrix{Int}(undef, length(ids), nn)
        for (r, id) in pairs(ids)
            conn[r, :] = mesh.cells[id].conn
        end
        push!(sets, (edges, element_set(edges, conn)))
    end
    return sets
end

"""
    solve_wall(mesh; field=:wall_x, order=6)

Dirichlet elasticity on every physical boundary node, including the opening
and the front and back faces. Returns global and patch elastic errors.
"""
function solve_wall(mesh::WallMesh; field::Symbol=:wall_x, order::Integer=6)
    fens = FENodeSet(mesh.xyz)
    geom = NodalField(fens.xyz)
    u = NodalField(zeros(size(mesh.xyz, 1), 3))
    for i in eachindex(mesh.boundary)
        mesh.boundary[i] || continue
        ux, uy, uz = displacement(field, mesh.xyz[i, 1], mesh.xyz[i, 2], mesh.xyz[i, 3])
        setebc!(u, i, true, 1, ux)
        setebc!(u, i, true, 2, uy)
        setebc!(u, i, true, 3, uz)
    end
    numberdofs!(u)
    material = MatDeforElastIso(DeforModelRed3D, YOUNG, POISSON)
    force = body_force(field)
    fi = ForceIntensity(force)
    K = nothing
    F = zeros(nalldofs(u))
    for (edges, fes) in _sets(mesh)
        femm = FEMMDeforLinear(DeforModelRed3D,
                               IntegDomain(fes, tensor_rule_fes(edges, order)), material)
        Kg = stiffness(femm, geom, u)
        K = K === nothing ? Kg : K + Kg
        if !iszero(force)
            F += distribloads(femm, geom, u, fi, 3)
        end
    end
    nfree = nfreedofs(u)
    Kff = matrix_blocked_ff(K, nfree)
    rhs = vector_blocked_f(F, nfree) - matrix_blocked_fd(K, nfree) * gathersysvec(u, :d)
    Uf = Kff \ rhs
    residual = norm(Kff * Uf - rhs)
    scattersysvec!(u, Uf)
    EI = Eh = En = 0.0
    pEI = pEh = pEn = 0.0
    for cell in mesh.cells
        ei, eh, en = cell_errors(cell, mesh.xyz, u.values, field, order)
        EI += ei
        Eh += eh
        En += en
        if in_patch(cell)
            pEI += ei
            pEh += eh
            pEn += en
        end
    end
    return (field=field, mesh=mesh.kind, n=mesh.n, distortion=mesh.distortion,
            order=order, elements=length(mesh.cells), dofs=3 * size(mesh.xyz, 1),
            free_dofs=nfree, E_I=sqrt(EI), E_h=sqrt(Eh), norm_exact=sqrt(En),
            relative_error=sqrt(Eh / En), patch_EI=sqrt(pEI), patch_Eh=sqrt(pEh),
            patch_relative_error=sqrt(pEh / pEn),
            algebraic_residual=residual,
            relative_algebraic_residual=residual / max(norm(rhs), 1e-30))
end
