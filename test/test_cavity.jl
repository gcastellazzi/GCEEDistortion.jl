# The spherical cavity must be an exact solution before it is used as a reference.

@testset "exact cavity field" begin
    rng = MersenneTwister(5)
    for ν in (0.2, 0.3, 0.45), a in (0.4, 1.0)
        A = randn(rng, 3, 3)
        f = CavityField((A + A') / 2; a, ν)
        # Traction vanishes on the cavity.
        for _ in 1:8
            d = normalize(randn(rng, 3))
            @test norm(cavity_stress(f, a * d) * d) < 1e-12 * norm(f.S)
        end
        # Equilibrium holds in the medium.
        for _ in 1:8
            x = (a * (1.1 + 3rand(rng))) * normalize(randn(rng, 3))
            J = GA.ForwardDiff.jacobian(y -> vec(cavity_stress(f, y)), x)
            dv = [sum(J[(j - 1) * 3 + i, j] for j in 1:3) for i in 1:3]
            @test norm(dv) < 1e-10 * norm(f.S) / a
        end
        # The remote stress is recovered.
        far = cavity_stress(f, 1e4 * a * normalize(randn(rng, 3)))
        @test norm(far - f.S) < 1e-8 * norm(f.S)
    end
    # Stress concentration at the equator under uniaxial tension.
    for ν in (0.2, 0.3)
        f = CavityField([0.0 0 0; 0 0 0; 0 0 1]; a=0.5, ν)
        @test cavity_stress(f, [0.5, 0.0, 0.0])[3, 3] ≈ (27 - 15ν) / (2 * (7 - 5ν)) rtol = 1e-12
    end
    # Hydrostatic case: the classical radial field, 3/2 at the cavity.
    f = CavityField(Matrix(1.0I, 3, 3); a=0.5)
    @test cavity_stress(f, [0.0, 0.5, 0.0])[3, 3] ≈ 1.5 rtol = 1e-12
end

@testset "cavity mesh" begin
    mesh = cavity_mesh(3; a=0.4, grade=1.5)
    @test size(mesh.conn, 1) == 6 * 27
    # The O-grid closes: every interior face is shared by two cells.
    faces = Dict{Vector{Int},Int}()
    for c in axes(mesh.conn, 1)
        v = mesh.conn[c, :]
        for f in ((1, 2, 3, 4), (5, 6, 7, 8), (1, 2, 6, 5), (2, 3, 7, 6), (3, 4, 8, 7), (4, 1, 5, 8))
            key = sort(v[collect(f)])
            faces[key] = get(faces, key, 0) + 1
        end
    end
    @test all(<=(2), values(faces))
    @test count(==(1), values(faces)) == 2 * 6 * 9
    @test all(abs.(norm.(eachrow(mesh.xyz[mesh.cavity, :]))) .≈ 0.4)
    @test all(maximum(abs, mesh.xyz[mesh.outer, :]; dims=2) .≈ 1.0)
    # Both boundaries are independent of the grading.
    other = cavity_mesh(3; a=0.4, grade=1.0)
    sortrows(M) = M[sortperm(collect(eachrow(round.(M; digits=9)))), :]
    @test sortrows(mesh.xyz[mesh.outer, :]) ≈ sortrows(other.xyz[other.outer, :])
    @test sortrows(mesh.xyz[mesh.cavity, :]) ≈ sortrows(other.xyz[other.cavity, :])
    geo = cavity_geometry(mesh; points_per_axis=3)
    @test minimum(geo.detmin) > 0
end

@testset "element spaces of the cavity benchmark" begin
    # Reference nodes agree with the FinEtools shape functions node for node.
    for space in CAVITY_SPACES
        ref = cavity_space_nodes(space)
        @test size(ref) == (cavity_space_nnodes(space), 3)
        for a in axes(ref, 1)
            N, _ = cavity_shapes(space, ref[a, 1], ref[a, 2], ref[a, 3])
            @test N ≈ [i == a ? 1.0 : 0.0 for i in axes(ref, 1)] atol = 1e-12
        end
        # Partition of unity, and the map of the reference cell is the identity.
        N, G = cavity_shapes(space, 0.13, -0.37, 0.61)
        @test sum(N) ≈ 1 atol = 1e-12
        @test ref' * N ≈ [0.13, -0.37, 0.61] atol = 1e-12
        @test ref' * G ≈ Matrix(1.0I, 3, 3) atol = 1e-12
    end
    # The edge graph: twelve corner edges for H8, the half-edges for the others.
    @test length(cavity_space_edges(:H8)) == 12
    @test length(cavity_space_edges(:H20)) == 24
    @test length(cavity_space_edges(:H27)) == 24 + 24 + 6
    # Mid-side nodes sit at the average of the corners they are listed for.
    for space in (:H20, :H27)
        ref = cavity_space_nodes(space)
        par = cavity_space_parents(space)
        for a in axes(ref, 1)
            if a <= 8
                @test isempty(par[a])
            else
                @test length(par[a]) in (2, 4, 8)
                @test vec(sum(ref[par[a], :]; dims=1)) ./ length(par[a]) ≈ ref[a, :]
            end
        end
    end
    @test_throws ArgumentError cavity_space_nodes(:H64)
    @test_throws ArgumentError cavity_mesh(2; space=:H64)
end

@testset "cavity mesh of the quadratic spaces" begin
    for space in CAVITY_SPACES
        nn = cavity_space_nnodes(space)
        mesh = cavity_mesh(3; a=0.4, grade=1.5, space)
        @test size(mesh.conn) == (6 * 27, nn)
        @test mesh.space === space
        # The O-grid closes. The corner faces are the faces of the mesh whatever
        # the order, so the same count holds for the three spaces.
        faces = Dict{Vector{Int},Int}()
        for c in axes(mesh.conn, 1)
            v = mesh.conn[c, 1:8]
            for f in ((1, 2, 3, 4), (5, 6, 7, 8), (1, 2, 6, 5), (2, 3, 7, 6), (3, 4, 8, 7), (4, 1, 5, 8))
                key = sort(v[collect(f)])
                faces[key] = get(faces, key, 0) + 1
            end
        end
        @test all(<=(2), values(faces))
        @test count(==(1), values(faces)) == 2 * 6 * 9
        # Every node of the cavity is on the sphere and every node of the cube on
        # the cube, mid-edge and mid-face nodes included: they are placed by the
        # block map, not by averaging corners.
        @test all(norm.(eachrow(mesh.xyz[mesh.cavity, :])) .≈ 0.4)
        @test all(maximum(abs, mesh.xyz[mesh.outer, :]; dims=2) .≈ 1.0)
        @test count(mesh.cavity) == (space === :H8 ? 56 : (space === :H20 ? 164 : 218))
        # Positive Jacobian and a full-rank residual Gram of the leading degree.
        geo = cavity_geometry(mesh; points_per_axis=3)
        @test minimum(geo.detmin) > 0
        want = 3 * length(cavity_chi_exponents(space))
        @test geo.rank == fill(want, size(mesh.conn, 1))
        @test want == (space === :H8 ? 18 : 30)
        # Only a quadratic space can curve an edge.
        if space === :H8
            @test maximum(geo.curvature) < 1e-12
        else
            @test maximum(geo.curvature) > 0.05
        end
        # Corners and mid-side nodes partition the nodes, and no node is both.
        corner = cavity_corner_nodes(mesh)
        parents = cavity_midside_parents(mesh)
        @test count(corner) == 224
        @test all(i -> corner[i] == isempty(parents[i]), axes(mesh.xyz, 1))
        for i in findall(.!corner)
            @test length(parents[i]) in (2, 4, 8)
            # A cavity mid-side node is on the sphere, so it is not the average of
            # its corners; an interior one of a graded mesh is not either.
            mesh.cavity[i] || continue
            avg = vec(sum(mesh.xyz[parents[i], :]; dims=1)) ./ length(parents[i])
            @test norm(avg) < 0.4 - 1e-6
        end
        # The boundaries do not depend on the grading.
        other = cavity_mesh(3; a=0.4, grade=1.0, space)
        sortrows(M) = M[sortperm(collect(eachrow(round.(M; digits=9)))), :]
        @test sortrows(mesh.xyz[mesh.outer, :]) ≈ sortrows(other.xyz[other.outer, :])
        @test sortrows(mesh.xyz[mesh.cavity, :]) ≈ sortrows(other.xyz[other.cavity, :])
    end
end

@testset "every space reproduces an affine field exactly" begin
    # A rigid motion and a uniform strain are in the element space, so the nodal
    # interpolant has their gradient at every quadrature point of every cell, and
    # the elastic interpolation error of the mesh vanishes.
    grads = ("strain" => [0.0 0.3 -0.2; 0.3 0.0 0.11; -0.2 0.11 0.0] .* 1e-3,
             "rotation" => [0.0 0.4 -0.1; -0.4 0.0 0.25; 0.1 -0.25 0.0] .* 1e-3)
    b = [0.01, -0.02, 0.03] .* 1e-3
    for space in CAVITY_SPACES
        mesh = cavity_mesh(2; a=0.4, grade=1.7, space)
        r = GA.cell_rule(space, 3)
        for (_, g) in grads
            nodal = reduce(vcat, permutedims.(g * mesh.xyz[i, :] .+ b for i in axes(mesh.xyz, 1)))
            worst = 0.0
            for c in axes(mesh.conn, 1)
                X = mesh.xyz[mesh.conn[c, :], :]
                V = nodal[mesh.conn[c, :], :]
                for q in eachindex(r.w)
                    dN = r.G[q] / (X' * r.G[q])
                    worst = max(worst, maximum(abs, V' * dN .- g))
                end
            end
            @test worst < 1e-12 * maximum(abs, g)
        end
    end
end

@testset "taylor coefficients of any degree" begin
    # The truncated series of degree four is fifth-order accurate, which checks the
    # indexing of the derivative tower that the quadratic oracles rely on.
    f = CavityField(cavity_load(:edge); a=0.4)
    exps = (GA._exponents(1)..., GA._exponents(2)..., GA._exponents(3)..., GA._exponents(4)...)
    c = taylor_coefficients(f, [0.5, 0.3, -0.6]; exponents=exps)
    x0 = [0.5, 0.3, -0.6]
    dir = normalize([0.3, -0.7, 0.2])
    err(h) = begin
        p = cavity_displacement(f, x0)
        for (k, α) in enumerate(exps)
            p = p .+ c[k, :] .* prod((h * dir[d])^α[d] for d in 1:3)
        end
        norm(cavity_displacement(f, x0 .+ h .* dir) .- p)
    end
    @test err(0.02) / err(0.01) > 20
    @test err(0.01) < 1e-9 * norm(cavity_displacement(f, x0))
    # Degrees two and three are the default set and the same numbers.
    c23 = taylor_coefficients(f, x0)
    @test c23 ≈ c[4:19, :]
end

@testset "cavity contraction and solver" begin
    mesh = cavity_mesh(2; a=0.4)
    system = assemble_cavity(mesh)
    # An affine displacement under the same Dirichlet path is not a cavity solution,
    # so test the contraction directly: a quadratic-free field has no oracle.
    f = CavityField(cavity_load(:axis); a=0.4)
    U, residual = solve_cavity(mesh, system, f)
    @test residual < 1e-10
    @test U[mesh.outer, :] ≈ reduce(vcat, permutedims.(cavity_displacement(f, mesh.xyz[i, :]) for i in findall(mesh.outer)))
    # The oracle tracks the integrated interpolation error of the smooth field.
    e4 = cavity_errors(cavity_mesh(4; a=0.4), f, zeros(size(cavity_mesh(4; a=0.4).xyz)); order=4)
    e8 = cavity_errors(cavity_mesh(8; a=0.4), f, zeros(size(cavity_mesh(8; a=0.4).xyz)); order=4)
    @test abs(sqrt(sum(e4.oracle) / sum(e4.EI)) - 1) < 0.02
    @test abs(sqrt(sum(e8.oracle) / sum(e8.EI)) - 1) < 0.02
    # A positive-definite material gives a positive, symmetric reduced stiffness.
    @test issymmetric(round.(system.Kff; digits=10))
end

@testset "cavity twist rotates the surface and the relaxation spreads it" begin
    # The rotation itself.
    for (tx, ty) in ((0.3, 0.0), (0.0, 0.7), (0.4, -0.6))
        R = twist_rotation(tx, ty)
        @test R' * R ≈ I atol = 1e-14
        @test det(R) ≈ 1 atol = 1e-14
        axis, θ = rotation_axis_angle(R)
        @test norm(axis) ≈ 1 atol = 1e-14
        @test R * axis ≈ axis atol = 1e-13
        # Rodrigues' formula reproduces R from the axis and the angle.
        K = [0.0 -axis[3] axis[2]; axis[3] 0.0 -axis[1]; -axis[2] axis[1] 0.0]
        @test R ≈ I + sin(θ) * K + (1 - cos(θ)) * K * K atol = 1e-13
    end
    @test twist_rotation(0.0, 0.0) ≈ Matrix(1.0I, 3, 3) atol = 1e-15

    base = cavity_mesh(4; a=0.4)
    fixed = base.outer .| base.cavity
    interior = findall(!, fixed)

    # A zero twist leaves the mesh untouched, whatever the relaxation.
    for relax in (:none, :sweeps, :harmonic)
        mesh, d = cavity_twist(base, 0.0, 0.0; relax)
        @test d == zeros(size(d))
        @test mesh.xyz == base.xyz
    end
    @test_throws ArgumentError cavity_twist(base, 0.1, 0.0; relax=:spread)

    for (tx, ty) in ((15.0, 0.0), (45.0, 0.0), (30.0, 30.0))
        θx, θy = deg2rad(tx), deg2rad(ty)
        R = twist_rotation(θx, θy)
        mesh, d = cavity_twist(base, θx, θy)
        # The cavity nodes are the rigid image of the old ones, so the inscribed
        # polyhedron and its volume are unchanged, and they stay on the sphere.
        for i in findall(base.cavity)
            @test mesh.xyz[i, :] ≈ R * base.xyz[i, :] atol = 1e-14
            @test norm(mesh.xyz[i, :]) ≈ base.a atol = 1e-14
        end
        # The cube is held.
        @test mesh.xyz[base.outer, :] == base.xyz[base.outer, :]
        # The boundary displacement has the closed form 2a sin(θ/2) at its largest.
        _, euler = rotation_axis_angle(R)
        @test maximum(norm(d[i, :]) for i in findall(base.cavity)) <=
              2 * base.a * sin(euler / 2) + 1e-12

        # The harmonic relaxation makes every interior node the average of its
        # neighbours, which is what spreads one boundary rotation over the layers.
        L, _ = GA._mesh_laplacian(base)
        @test norm((L*d)[interior, :]) < 1e-9 * norm(d)
        # It moves interior nodes, and the unrelaxed twist does not.
        _, dnone = cavity_twist(base, θx, θy; relax=:none)
        @test norm(dnone[interior, :]) == 0
        @test norm(d[interior, :]) > 0.1 * norm(d[base.cavity, :])

        # The profile: all of the rotation at the cavity, none at the cube. Nodes
        # on the Euler axis itself do not turn and are reported as zero.
        axis, _ = rotation_axis_angle(R)
        r, frac = twist_profile(base, d, R)
        off = [i for i in findall(base.cavity)
               if norm(base.xyz[i, :] .- dot(base.xyz[i, :], axis) .* axis) > 1e-6]
        @test length(off) > 0.5 * count(base.cavity)
        @test all(frac[off] .≈ 1)
        @test all(iszero, frac[base.outer])
        @test all(-1e-9 .<= frac[interior] .<= 1 + 1e-9)
        @test r[base.cavity] ≈ fill(base.a, count(base.cavity)) atol = 1e-14
    end

    # Relaxing is what keeps the mesh usable: at 45 degrees the unrelaxed twist
    # inverts cells next to the cavity and the harmonic one does not.
    θ = deg2rad(45.0)
    plain, _ = cavity_twist(base, θ, 0.0; relax=:none)
    spread, _ = cavity_twist(base, θ, 0.0; relax=:harmonic)
    @test minimum(cavity_geometry(plain; points_per_axis=3, order=3).detmin) < 0
    gs = cavity_geometry(spread; points_per_axis=3, order=3)
    @test minimum(gs.detmin) > 0
    @test maximum(gs.chi) < maximum(cavity_geometry(plain; points_per_axis=3, order=3).chi)

    # The study records an unusable mesh instead of raising, and keeps the exact
    # solution: a twist of the node pattern does not change the field.
    # Two layers cannot absorb 45 degrees even relaxed, so this uses four.
    rows, _, profiles = cavity_twist_study(4, [(0.0, 0.0), (45.0, 0.0)], (:hydrostatic,))
    @test length(rows) == 2
    @test all(r -> r.valid, rows)
    # The hydrostatic energy density is radial and the cavity polyhedron is only
    # rotated, so the exact energy of the meshed domain is the same number.
    @test rows[1].norm_exact ≈ rows[2].norm_exact rtol = 1e-8
    @test rows[1].d_max == 0
    @test rows[2].d_max > 0
    @test haskey(profiles, (45.0, 0.0))
    bad, _, _ = cavity_twist_study(4, [(45.0, 0.0)], (:axis,); relax=:none)
    @test !bad[1].valid
    @test isnan(bad[1].E_h)
    @test bad[1].det_min < 0
end

@testset "solver and oracle on the quadratic spaces" begin
    f = CavityField(cavity_load(:axis); a=0.4)
    rel = Dict{Symbol,Float64}()
    for space in CAVITY_SPACES
        mesh = cavity_mesh(3; a=0.4, space)
        system = assemble_cavity(mesh)
        U, residual = solve_cavity(mesh, system, f)
        @test residual < 1e-10
        @test issymmetric(round.(system.Kff; digits=10))
        @test U[mesh.outer, :] ≈ reduce(vcat, permutedims.(cavity_displacement(f, mesh.xyz[i, :])
                                                           for i in findall(mesh.outer)))
        e = cavity_errors(mesh, f, U; order=4)
        rel[space] = sqrt(sum(e.Eh) / sum(e.En))
        # The interpolant is its own best: feeding it back gives E_h = E_I.
        nodal = reduce(vcat, permutedims.(cavity_displacement(f, mesh.xyz[i, :])
                                          for i in axes(mesh.xyz, 1)))
        en = cavity_errors(mesh, f, nodal; order=4)
        @test sum(en.Eh) ≈ sum(en.EI) rtol = 1e-12
        @test sum(en.EI) ≈ sum(e.EI) rtol = 1e-12
        # Galerkin: the computed solution is no worse than the interpolant.
        @test sum(e.Eh) <= sum(e.EI) * (1 + 1e-10)
        # The oracle is the leading degree the space misses, so it has the right
        # channel count and it tracks the interpolation error.
        @test length(cavity_taylor_exponents(space)) == (space === :H8 ? 16 : 25)
        @test GA._pearson(sqrt.(e.EI), sqrt.(e.oracle)) > 0.9
        @test 0.5 < sqrt(sum(e.oracle) / sum(e.EI)) < 2.0
    end
    # The quadratic spaces are more accurate than H8 on the same O-grid.
    @test rel[:H20] < 0.5 * rel[:H8]
    @test rel[:H27] < rel[:H20]
end

@testset "cavity twist on the quadratic spaces" begin
    for space in CAVITY_SPACES
        base = cavity_mesh(4; a=0.4, space)
        fixed = base.outer .| base.cavity
        interior = findall(!, fixed)
        corner = cavity_corner_nodes(base)

        # A zero twist leaves the mesh untouched, node for node, whatever the
        # relaxation and whatever the mid-side rule.
        for relax in (:none, :sweeps, :harmonic), midside in (:free, :carried)
            mesh, d = cavity_twist(base, 0.0, 0.0; relax, midside)
            @test d == zeros(size(d))
            @test mesh.xyz == base.xyz
            @test mesh.space === space
        end
        @test_throws ArgumentError cavity_twist(base, 0.1, 0.0; relax=:spread)
        @test_throws ArgumentError cavity_twist(base, 0.1, 0.0; midside=:glued)

        for (tx, ty) in ((15.0, 0.0), (45.0, 0.0), (30.0, 30.0))
            θx, θy = deg2rad(tx), deg2rad(ty)
            R = twist_rotation(θx, θy)
            mesh, d = cavity_twist(base, θx, θy)
            # Every node of the cavity is the rigid image of the old one, mid-edge
            # and mid-face nodes included, so they stay on the sphere exactly.
            for i in findall(base.cavity)
                @test mesh.xyz[i, :] ≈ R * base.xyz[i, :] atol = 1e-14
                @test norm(mesh.xyz[i, :]) ≈ base.a atol = 1e-14
            end
            @test mesh.xyz[base.outer, :] == base.xyz[base.outer, :]
            # The relaxation is harmonic on the edge graph of the element.
            L, _ = GA._mesh_laplacian(base)
            @test norm((L * d)[interior, :]) < 1e-9 * norm(d)
            @test norm(d[interior, :]) > 0.1 * norm(d[base.cavity, :])
            _, dnone = cavity_twist(base, θx, θy; relax=:none)
            @test norm(dnone[interior, :]) == 0

            # Carrying the mid-side nodes with their corners instead of relaxing
            # them as free unknowns: for H20 a mid-edge node has exactly its two
            # corners as graph neighbours, so the harmonic limit is the same
            # problem; for H27 the cell-centre node couples back into the
            # mid-face equations and the two differ by under a percent.
            _, dcar = cavity_twist(base, θx, θy; midside=:carried)
            tol = space === :H27 ? 3e-2 : 1e-12
            @test norm(d - dcar) <= tol * norm(d)
            if space !== :H8
                # Under-relaxed smoothing does distinguish them.
                _, df = cavity_twist(base, θx, θy; relax=:sweeps, sweeps=20)
                _, dc = cavity_twist(base, θx, θy; relax=:sweeps, sweeps=20, midside=:carried)
                @test norm(df - dc) > 0.05 * norm(df)
            end

            # The profile is one on the cavity and zero on the cube.
            axis, _ = rotation_axis_angle(R)
            r, frac = twist_profile(base, d, R)
            off = [i for i in findall(base.cavity)
                   if norm(base.xyz[i, :] .- dot(base.xyz[i, :], axis) .* axis) > 1e-6]
            @test all(frac[off] .≈ 1)
            @test all(iszero, frac[base.outer])
            # The harmonic limit bounds each Cartesian component of the nodal
            # displacement, not the azimuthal angle, so an interior node can turn
            # marginally the wrong way: four nodes of the H27 compound twist do, by
            # half a percent of the Euler angle.
            @test all(-0.01 .<= frac[interior] .<= 1 + 1e-9)
            @test count(frac[interior] .< -1e-9) <= 0.01 * length(interior)
            @test r[base.cavity] ≈ fill(base.a, count(base.cavity)) atol = 1e-14
        end

        # The twisted mesh still closes, has a positive Jacobian, and is usable
        # only because of the relaxation.
        θ = deg2rad(45.0)
        plain, _ = cavity_twist(base, θ, 0.0; relax=:none)
        spread, _ = cavity_twist(base, θ, 0.0; relax=:harmonic)
        @test minimum(cavity_geometry(plain; points_per_axis=3).detmin) < 0
        gs = cavity_geometry(spread; points_per_axis=3)
        @test minimum(gs.detmin) > 0
        @test maximum(gs.chi) < maximum(cavity_geometry(plain; points_per_axis=3).chi)
        @test gs.rank == fill(3 * length(cavity_chi_exponents(space)), size(base.conn, 1))

        # A section of the twisted mesh is drawable, and a quadratic mesh has the
        # half-edges in it.
        segs = cavity_section_edges(spread; axis=1)
        @test length(segs) > 0
        # The twist about axis 1 keeps the plane x1 = 0 invariant node for node,
        # so the section has the same edges before and after.
        @test length(cavity_section_edges(base; axis=1)) == length(segs)
    end
end

@testset "twist study over the three spaces" begin
    for space in CAVITY_SPACES
        rows, _, profiles = cavity_twist_study(4, [(0.0, 0.0), (45.0, 0.0)], (:hydrostatic,); space)
        @test length(rows) == 2
        @test all(r -> r.valid, rows)
        @test all(r -> r.space === space, rows)
        # The hydrostatic energy density is radial and the cavity polyhedron is only
        # rotated, so the exact energy of the meshed domain is the same number.
        @test rows[1].norm_exact ≈ rows[2].norm_exact rtol = 1e-8
        @test rows[1].d_max == 0
        @test rows[2].d_max > 0
        @test haskey(profiles, (45.0, 0.0))
        bad, _, _ = cavity_twist_study(4, [(45.0, 0.0)], (:axis,); space, relax=:none)
        @test !bad[1].valid
        @test isnan(bad[1].E_h)
        @test bad[1].det_min < 0
    end
end

@testset "a skipped solve keeps everything the solve does not touch" begin
    # `E_h` is the only reported quantity built from the finite element solution, so
    # it is the only one a skipped or failed solve may invalidate. Everything else is
    # built from the exact field and its interpolant. That is what lets the n = 16
    # quadratic rows be reported on a machine whose memory their Cholesky factor
    # exceeds: `solve=false` drops `E_h` and leaves the rest to the last digit.
    for space in CAVITY_SPACES
        full, _, _ = cavity_twist_study(4, [(30.0, 0.0)], (:axis,); space)
        bare, _, _ = cavity_twist_study(4, [(30.0, 0.0)], (:axis,); space, solve=false)
        @test full[1].valid
        @test bare[1].valid
        @test isfinite(full[1].E_h)
        @test full[1].relative_algebraic_residual < 1e-8
        @test isnan(bare[1].E_h)
        @test isnan(bare[1].relative_error)
        @test isnan(bare[1].relative_algebraic_residual)
        for k in (:E_I, :norm_exact, :oracle, :diagonal, :rho_oracle, :rho_SJ, :rho_ICN,
                  :rho_chi, :q_SJ, :q_ICN, :det_min, :chi_max, :curvature_max,
                  :d_max, :d_rms, :free_dofs, :cells, :nodes)
            @test getfield(bare[1], k) == getfield(full[1], k)
        end
    end
end

@testset "an affine cell reproduces what its space contains" begin
    # One cell, the affine image of the reference cube. Mid-side nodes then sit at
    # the averages of their corners, the map has no non-affine content, and the
    # space reproduces every field it contains: affine for H8, quadratic for H20
    # and H27. This is the completeness check that the O-grid cannot give, because
    # the O-grid map is not affine.
    A = [1.3 0.2 -0.4; -0.1 0.9 0.25; 0.3 -0.2 1.1]
    t = [0.7, -0.3, 0.2]
    quadratics = GA._exponents(2)
    for space in CAVITY_SPACES
        ref = cavity_space_nodes(space)
        X = reduce(vcat, permutedims.(A * ref[a, :] .+ t for a in axes(ref, 1)))
        @test all(abs.(collect(cell_nonaffinity(X; space))) .< 1e-12)
        qSJ, _, detmin = cell_quality(X; space, points_per_axis=3)
        @test detmin ≈ det(A) rtol = 1e-12
        @test qSJ > 0
        # The leading degree the space misses is still missed, but on an affine
        # cell the only monomials of that degree it misses are the three pure
        # powers: ξ², η², ζ² for H8, ξ³, η³, ζ³ for H20 and H27, which both
        # contain every mixed cubic. So the residual Gram has rank nine out of
        # eighteen for H8 and nine out of thirty for the quadratic spaces, and the
        # full rank of the O-grid cells is the distortion, not the degree.
        chi, rank = cell_chi(X; space)
        @test chi > 0.01
        @test rank == 9
        # The quadratics are lost by H8 and reproduced exactly by H20 and H27.
        chi2, _ = cell_chi(X; space, exponents=quadratics)
        if space === :H8
            @test chi2 > 0.01
        else
            @test chi2 < 1e-10
        end
        # A physical quadratic field, interpolated at the nodes: the quadratic
        # spaces have its gradient at every point of the cell.
        g = [0.4, -0.7, 0.25]
        v = [a_ for a_ in (0.3, -0.5, 0.8)]
        u(x) = (dot(g, x)^2) .* v
        du(x) = 2 * dot(g, x) .* (v * g')
        nodal = reduce(vcat, permutedims.(u(X[a, :]) for a in axes(X, 1)))
        r = GA.cell_rule(space, 4)
        worst = 0.0
        for q in eachindex(r.w)
            dN = r.G[q] / (X' * r.G[q])
            worst = max(worst, maximum(abs, nodal' * dN .- du(vec(r.N[q]' * X))))
        end
        if space === :H8
            @test worst > 1e-3
        else
            @test worst < 1e-10
        end
    end
end

@testset "the radial grading a quadratic O-grid tolerates" begin
    # The mid-edge node of the first radial layer is placed by the block map at
    # s = 1/(2 layers), so it takes a fraction 2^-grade of that layer instead of
    # half of it. A one-dimensional quadratic through 0, m, 1 has a vanishing
    # derivative at the first node when m = 1/4, so grade = 2 is the limit: the
    # triquadratic cell is singular at the cavity there and folded beyond it. The
    # trilinear cell never sees this, because its layers are straight.
    @test 0.5^2.0 == 0.25
    for (space, limit) in ((:H8, nothing), (:H20, 1.9), (:H27, 1.99))
        @test minimum(cavity_geometry(cavity_mesh(4; a=0.4, grade=1.75, space);
                                      points_per_axis=3).detmin) > 0
        limit === nothing && continue
        @test minimum(cavity_geometry(cavity_mesh(4; a=0.4, grade=limit, space);
                                      points_per_axis=3).detmin) > 0
        @test minimum(cavity_geometry(cavity_mesh(4; a=0.4, grade=2.5, space);
                                      points_per_axis=3).detmin) < 0
    end
    # H8 is still valid where the quadratic spaces are not.
    @test minimum(cavity_geometry(cavity_mesh(4; a=0.4, grade=3.0); points_per_axis=3).detmin) > 0
    # The study records the unusable mesh instead of raising.
    rows, _ = cavity_study((4,), (1.75, 3.0), (:axis,); space=:H20)
    @test length(rows) == 2
    @test rows[1].valid && rows[1].grade == 1.75
    @test !rows[2].valid && rows[2].grade == 3.0
    @test isnan(rows[2].E_h) && rows[2].det_min < 0
    @test keys(rows[1]) == keys(rows[2])
end
