# A twist of the cavity surface, relaxed over the mesh.
#
# The radial grading of `cavity_mesh` compresses the layers but leaves every cell
# a sheared parallelepiped, so it is a mild distortion for the quadratic spaces.
# This file adds a second knob that is tangential instead of radial: the nodes of
# the cavity surface are rotated rigidly by R, the nodes of the cube are held, and
# the interior nodes are relaxed. The rotation maps the sphere of radius a onto
# itself and carries the inscribed polyhedron to its own rigid image, so the
# meshed domain and the exact solution are unchanged; only the node pattern of
# the O-grid turns relative to the cube. The relaxation spreads one boundary
# rotation over all the layers, which is what makes the distortion a mesh-wide
# shear rather than a single damaged layer next to the cavity.
#
# On the quadratic meshes every node flagged as lying on the cavity is rotated,
# mid-edge and mid-face nodes included, so the surface nodes stay on the sphere
# exactly. The relaxation then runs on the edge graph of the element: for H20 the
# corner–mid-edge half-edges, for H27 those plus mid-edge–mid-face and
# mid-face–centre. The mid-side nodes are free unknowns of that problem
# (`midside=:free`, the default), not values carried along with their corners.
# The two choices agree exactly in the harmonic limit — the harmonic condition on
# a mid-edge node is that it be the average of its two corners, and a corner is
# adjacent to mid-side nodes only, so eliminating them returns the corner-graph
# Laplacian — and differ only for the under-relaxed `:sweeps` and for `:none`.
# `midside=:carried` is kept so that equivalence can be checked and so the
# under-relaxed variant has its counterpart.

const _H8_EDGES = ((1, 2), (2, 3), (3, 4), (4, 1), (5, 6), (6, 7), (7, 8), (8, 5),
                   (1, 5), (2, 6), (3, 7), (4, 8))

"""Rotation `R = R_y(θy) R_x(θx)`, angles in radians."""
function twist_rotation(θx::Real, θy::Real=0.0)
    cx, sx = cos(θx), sin(θx)
    cy, sy = cos(θy), sin(θy)
    Rx = [1.0 0.0 0.0; 0.0 cx -sx; 0.0 sx cx]
    Ry = [cy 0.0 sy; 0.0 1.0 0.0; -sy 0.0 cy]
    return Ry * Rx
end

"""Unit Euler axis and angle of a rotation; the axis is arbitrary when the angle is zero."""
function rotation_axis_angle(R::AbstractMatrix)
    c = clamp((tr(R) - 1) / 2, -1.0, 1.0)
    θ = acos(c)
    v = [R[3, 2] - R[2, 3], R[1, 3] - R[3, 1], R[2, 1] - R[1, 2]]
    nv = norm(v)
    nv < 1e-13 && return [0.0, 0.0, 1.0], θ
    return v ./ nv, θ
end

"""
    _mesh_laplacian(mesh; edges=cavity_space_edges(mesh.space))

Uniform-weight graph Laplacian of the mesh edges, as a sparse matrix, and the number
of distinct edges. `edges` is a list of local node pairs; the default is the edge
graph of the element space, and `_H8_EDGES` gives the corner graph of any of them.
"""
function _mesh_laplacian(mesh::CavityMesh; edges=cavity_space_edges(mesh.space))
    nn = size(mesh.xyz, 1)
    seen = Set{Tuple{Int,Int}}()
    rows, cols = Int[], Int[]
    for c in axes(mesh.conn, 1), (p, q) in edges
        i, j = mesh.conn[c, p], mesh.conn[c, q]
        key = i < j ? (i, j) : (j, i)
        key in seen && continue
        push!(seen, key)
        push!(rows, key[1]); push!(cols, key[2])
    end
    A = sparse(vcat(rows, cols), vcat(cols, rows), ones(2 * length(rows)), nn, nn)
    return spdiagm(0 => vec(sum(A; dims=2))) - A, length(rows)
end

"""
    cavity_corner_nodes(mesh)

Flags of the nodes that are corners of some cell. On a conforming mesh of one
element order a node is a corner in every cell that holds it or in none.
"""
function cavity_corner_nodes(mesh::CavityMesh)
    nn = size(mesh.xyz, 1)
    flag = falses(nn)
    for c in axes(mesh.conn, 1), a in 1:8
        flag[mesh.conn[c, a]] = true
    end
    return flag
end

"""
    cavity_midside_parents(mesh)

For every mid-side node of the mesh, the global corner nodes it sits between: the two
ends of its edge, the four corners of its face, or the eight corners of its cell.
Corner nodes get an empty list.
"""
function cavity_midside_parents(mesh::CavityMesh)
    par = cavity_space_parents(mesh.space)
    nn = size(mesh.xyz, 1)
    acc = [Int[] for _ in 1:nn]
    for c in axes(mesh.conn, 1), a in 9:size(mesh.conn, 2)
        node = mesh.conn[c, a]
        isempty(acc[node]) || continue
        acc[node] = sort([mesh.conn[c, p] for p in par[a]])
    end
    return acc
end

"""
    relax_displacement(mesh, d; relax=:harmonic, sweeps=20, omega=1.0, midside=:free)

Spread the prescribed nodal displacement `d` from the two boundaries over the
interior nodes. `:harmonic` solves the discrete Laplace problem on the mesh edge
graph exactly, which is the limit of smoothing to convergence; `:sweeps` applies
`sweeps` Jacobi passes with factor `omega`, an under-relaxed version of the same
operator; `:none` leaves `d` as it is, so the twist stays in the layer next to
the cavity. Boundary values are never modified, so the cavity nodes stay on the
sphere and the cube nodes stay put.

`midside` decides what the mid-edge, mid-face and centre nodes of a quadratic mesh
are: `:free` makes them unknowns of the graph problem, `:carried` solves on the
corner graph alone and then puts each interior mid-side node at the average of its
corners. For `:harmonic` the two coincide exactly; for `:sweeps` they do not.
"""
function relax_displacement(mesh::CavityMesh, d::AbstractMatrix;
                            relax::Symbol=:harmonic, sweeps::Integer=20, omega::Real=1.0,
                            midside::Symbol=:free)
    midside in (:free, :carried) ||
        throw(ArgumentError("midside must be :free or :carried"))
    relax in (:none, :harmonic, :sweeps) ||
        throw(ArgumentError("relax must be :harmonic, :sweeps or :none"))
    relax === :none && return copy(d)
    fixed = mesh.outer .| mesh.cavity
    corner = cavity_corner_nodes(mesh)
    carried = midside === :carried && mesh.space !== :H8
    free = carried ? findall(i -> !fixed[i] && corner[i], eachindex(fixed)) :
                     findall(!, fixed)
    L, _ = _mesh_laplacian(mesh; edges=carried ? _H8_EDGES : cavity_space_edges(mesh.space))
    out = copy(d)
    if relax === :harmonic
        held = setdiff(axes(mesh.xyz, 1), free)
        F = lu(L[free, free])
        out[free, :] = F \ (-(L[free, held] * out[held, :]))
    else
        deg = vec(diag(L))
        A = spdiagm(0 => deg) - L            # adjacency
        for _ in 1:sweeps
            nb = A * out
            for i in free, k in 1:3
                out[i, k] = (1 - omega) * out[i, k] + omega * nb[i, k] / deg[i]
            end
        end
    end
    if carried
        parents = cavity_midside_parents(mesh)
        for i in axes(out, 1)
            (fixed[i] || corner[i]) && continue
            out[i, :] = vec(sum(view(out, parents[i], :); dims=1)) ./ length(parents[i])
        end
    end
    return out
end

"""
    cavity_twist(mesh, θx, θy=0.0; relax=:harmonic, sweeps=20, omega=1.0, midside=:free)

Rotate the cavity nodes of `mesh` by `twist_rotation(θx, θy)`, hold the cube
nodes, and relax the interior. Returns the twisted mesh and the nodal
displacement that produced it. The connectivity, the cube, the cavity facets and
the cavity volume are unchanged up to the rigid rotation of the inner boundary.
Every node flagged as lying on the cavity is rotated, so on a quadratic mesh the
mid-edge and mid-face nodes of the surface stay on the sphere of radius `a`.
"""
function cavity_twist(mesh::CavityMesh, θx::Real, θy::Real=0.0;
                      relax::Symbol=:harmonic, sweeps::Integer=20, omega::Real=1.0,
                      midside::Symbol=:free)
    R = twist_rotation(θx, θy)
    nn = size(mesh.xyz, 1)
    d = zeros(nn, 3)
    for i in 1:nn
        mesh.cavity[i] || continue
        d[i, :] = R * mesh.xyz[i, :] .- mesh.xyz[i, :]
    end
    d = relax_displacement(mesh, d; relax, sweeps, omega, midside)
    xyz = mesh.xyz .+ d
    twisted = CavityMesh(xyz, mesh.conn, mesh.outer, mesh.cavity,
                         mesh.n, mesh.layers, mesh.a, mesh.grade, mesh.space)
    return twisted, d
end

"""
    twist_profile(mesh, d, R)

How much of the boundary rotation each node has taken up. For every node, the
radius of the untwisted mesh and the angle it turns about the Euler axis of `R`,
divided by the Euler angle. The ratio is one on the cavity, zero on the cube, and
the decay in between is the spreading that the relaxation produces.
"""
function twist_profile(mesh::CavityMesh, d::AbstractMatrix, R::AbstractMatrix)
    axis, θ = rotation_axis_angle(R)
    nn = size(mesh.xyz, 1)
    r = zeros(nn)
    frac = zeros(nn)
    for i in 1:nn
        x = mesh.xyz[i, :]
        y = x .+ d[i, :]
        r[i] = norm(x)
        θ <= 0 && continue
        px = x .- dot(x, axis) .* axis
        py = y .- dot(y, axis) .* axis
        n = norm(px) * norm(py)
        n < 1e-14 && continue
        s = dot(cross(px, py), axis)
        frac[i] = atan(s, dot(px, py)) / θ
    end
    return r, frac
end

"""
    cavity_twist_study(n, twists, loads; grade=1.0, a=0.4, order=5, space=:H8,
                       relax=:harmonic, midside=:free, keep)

One row per solve over the twist angles in `twists`, given in **degrees** as
`(θx, θy)` pairs. Each twisted mesh is checked for a positive Jacobian, factored
once, and carries every load. A nonpositive Jacobian is recorded instead of
raising, so a sweep can be pushed until the mesh fails.

With `solve=false` no system is assembled: the row keeps the mesh, the geometry,
`E_I`, the oracle and the correlations, and `E_h` is `NaN`. Use it for a mesh whose
factor does not fit in memory. `E_h` is also `NaN` when the solve does run but its
relative algebraic residual exceeds 1e-8, so a factorization that fails quietly
cannot be read as a discretisation error.
"""
function cavity_twist_study(n::Integer, twists, loads; grade::Real=1.0, a::Real=0.4,
                            order::Integer=5, space::Symbol=:H8,
                            relax::Symbol=:harmonic, sweeps::Integer=20,
                            omega::Real=1.0, midside::Symbol=:free,
                            points_per_axis::Integer=5, solve::Bool=true,
                            keep=(tx, ty, load) -> false)
    base = cavity_mesh(n; a, grade, space)
    rows = NamedTuple[]
    locals = Dict{Tuple{Float64,Float64,Symbol},NamedTuple}()
    profiles = Dict{Tuple{Float64,Float64},NamedTuple}()
    for (txd, tyd) in twists
        θx, θy = deg2rad(float(txd)), deg2rad(float(tyd))
        R = twist_rotation(θx, θy)
        mesh, d = cavity_twist(base, θx, θy; relax, sweeps, omega, midside)
        _, euler = rotation_axis_angle(R)
        geo = cavity_geometry(mesh; points_per_axis)
        rfile, frac = twist_profile(base, d, R)
        profiles[(float(txd), float(tyd))] = (r=rfile, frac=frac, dnorm=[norm(d[i, :]) for i in axes(d, 1)])
        valid = minimum(geo.detmin) > 0
        if !valid
            for load in loads
                push!(rows, _twist_row(n, grade, space, txd, tyd, euler, relax, midside,
                                       mesh, geo, d, load, nothing, nothing, false))
            end
            continue
        end
        system = solve ? assemble_cavity(mesh) : nothing
        for load in loads
            f = CavityField(cavity_load(load); a)
            if solve
                U, residual = solve_cavity(mesh, system, f)
            else
                # The interpolant of the exact field. Only `Eh` reads `U`, and the
                # residual guard in `_twist_row` discards it, so the row carries the
                # mesh, the geometry, `E_I`, the oracle and the correlations only.
                U = reduce(vcat, permutedims(cavity_displacement(f, mesh.xyz[i, :]))
                           for i in axes(mesh.xyz, 1))
                residual = NaN
            end
            e = cavity_errors(mesh, f, U; order)
            push!(rows, _twist_row(n, grade, space, txd, tyd, euler, relax, midside,
                                   mesh, geo, d, load, (e=e, residual=residual), f, true))
            if keep(float(txd), float(tyd), load)
                locals[(float(txd), float(tyd), load)] =
                    (EI=sqrt.(e.EI), Eh=sqrt.(e.Eh), oracle=sqrt.(e.oracle),
                     qSJ=geo.qSJ, qICN=geo.qICN, chi=geo.chi)
            end
        end
    end
    return rows, locals, profiles
end

function _twist_row(n, grade, space, txd, tyd, euler, relax, midside, mesh, geo, d, load,
                    sol, f, valid)
    dn = [norm(d[i, :]) for i in axes(d, 1)]
    common = (space=space, n=Int(n), grade=float(grade), theta_x=float(txd), theta_y=float(tyd),
              euler_deg=rad2deg(euler), relax=relax, midside=midside, load=load,
              cells=size(mesh.conn, 1), nodes=size(mesh.xyz, 1), valid=valid,
              d_max=maximum(dn), d_rms=sqrt(sum(abs2, dn) / length(dn)),
              d_max_interior=maximum(vcat(0.0, dn[.!(mesh.outer .| mesh.cavity)])),
              q_SJ=minimum(geo.qSJ), q_ICN=minimum(geo.qICN), det_min=minimum(geo.detmin),
              chi_max=maximum(geo.chi), rank_min=minimum(geo.rank), rank_max=maximum(geo.rank),
              bilinear_max=maximum(geo.bilinear), trilinear_max=maximum(geo.trilinear),
              curvature_max=maximum(geo.curvature))
    if !valid
        nan = NaN
        return merge(common, (free_dofs=0, E_I=nan, E_h=nan, norm_exact=nan, relative_error=nan,
                              oracle=nan, diagonal=nan, rho_oracle=nan, rho_SJ=nan, rho_ICN=nan,
                              rho_chi=nan, relative_algebraic_residual=nan))
    end
    e = sol.e
    # `E_h` is the only quantity that reads the finite element solution, so it is the
    # only one a bad solve invalidates. A relative algebraic residual above 1e-8 means
    # the factorization did not deliver (on this machine the quadratic spaces run out
    # of memory at n = 16); `NaN` for the residual means no solve was asked for. Both
    # fail the test below, and `E_I`, the oracle and the correlations stand either way.
    solved = sol.residual <= 1e-8
    return merge(common,
                 (free_dofs=count(!, mesh.outer) * 3,
                  E_I=sqrt(sum(e.EI)),
                  E_h=solved ? sqrt(sum(e.Eh)) : NaN,
                  norm_exact=sqrt(sum(e.En)),
                  relative_error=solved ? sqrt(sum(e.Eh) / sum(e.En)) : NaN,
                  oracle=sqrt(sum(e.oracle)), diagonal=sqrt(sum(e.diagonal)),
                  rho_oracle=_pearson(sqrt.(e.EI), sqrt.(e.oracle)),
                  rho_SJ=_pearson(sqrt.(e.EI), 1 .- geo.qSJ),
                  rho_ICN=_pearson(sqrt.(e.EI), 1 .- geo.qICN),
                  rho_chi=_pearson(sqrt.(e.EI), geo.chi),
                  relative_algebraic_residual=sol.residual))
end

"""
    cavity_section_edges(mesh; axis=1, tol=1e-9)

Mesh edges that lie in the coordinate plane `x[axis] = 0`, as the two in-plane
coordinates of their endpoints. A twist about the same axis leaves that plane
invariant node by node, because the rotation does not touch `x[axis]`, so the
plane stays an exact section of the twisted mesh and the section can be drawn.
On a quadratic mesh the edges are the half-edges, so a section line passes through
the mid-side nodes.
"""
function cavity_section_edges(mesh::CavityMesh; axis::Integer=1, tol::Real=1e-9)
    keep = [i for i in axes(mesh.xyz, 1) if abs(mesh.xyz[i, axis]) < tol]
    inplane = falses(size(mesh.xyz, 1))
    inplane[keep] .= true
    other = [i for i in 1:3 if i != axis]
    seen = Set{Tuple{Int,Int}}()
    segs = Vector{NTuple{4,Float64}}()
    for c in axes(mesh.conn, 1), (p, q) in cavity_space_edges(mesh.space)
        i, j = mesh.conn[c, p], mesh.conn[c, q]
        (inplane[i] && inplane[j]) || continue
        key = i < j ? (i, j) : (j, i)
        key in seen && continue
        push!(seen, key)
        push!(segs, (mesh.xyz[i, other[1]], mesh.xyz[i, other[2]],
                     mesh.xyz[j, other[1]], mesh.xyz[j, other[2]]))
    end
    return segs
end
