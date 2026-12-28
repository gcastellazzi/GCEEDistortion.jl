using Test
using LinearAlgebra
using Random
using GCEEDistortion

const GA = GCEEDistortion

function _trace(edges, points, values)
    out = zeros(size(points, 1), 3)
    for i in axes(points, 1)
        N, _ = shapes(edges, points[i, 1], points[i, 2], points[i, 3])
        out[i, :] = N' * values
    end
    return out
end

@testset "reference rule integrates a smooth cube" begin
    # Energy density of u = 10^{-3} x² e_y is 4 μ 10^{-6} x².
    μ = GA.shear_modulus()
    exact = 4μ * 1e-6 / 3
    pc, w = GA.tensor_rule("", 6)
    acc = 0.0
    for q in axes(pc, 1)
        x = (pc[q, 1] + 1) / 2
        acc += 4μ * 1e-6 * x^2 * w[q] * 0.125
    end
    @test acc ≈ exact rtol = 1e-12
end

@testset "transition basis is nodal and reproduces linears" begin
    for edges in ("", "S", "N", "SN")
        nodes = reference_nodes(edges)
        N = zeros(size(nodes, 1), size(nodes, 1))
        for a in axes(nodes, 1)
            Nv, G = shapes(edges, nodes[a, 1], nodes[a, 2], nodes[a, 3])
            N[a, :] = Nv
            @test sum(G; dims=1) ≈ zeros(1, 3) atol = 1e-14
        end
        @test N ≈ I atol = 1e-14
        rng = MersenneTwister(17)
        points = rand(rng, 12, 3) .* 2 .- 1
        for i in axes(points, 1)
            Nv, G = shapes(edges, points[i, 1], points[i, 2], points[i, 3])
            @test sum(Nv) ≈ 1 atol = 1e-14
            @test sum(G; dims=1) ≈ zeros(1, 3) atol = 1e-14
            @test Nv' * nodes ≈ points[i, :]' atol = 1e-12
        end
    end
end

@testset "unrefined shapes match FinEtools H8" begin
    fes = GA.FESetH8([1 2 3 4 5 6 7 8])
    rng = MersenneTwister(1)
    for _ in 1:8
        pc = rand(rng, 3) .* 2 .- 1
        Nv, G = shapes("", pc...)
        @test Nv ≈ vec(GA.bfun(fes, pc)) atol = 1e-14
        @test G ≈ GA.bfundpar(fes, pc) atol = 1e-14
    end
end

@testset "coarse face matches both fine faces" begin
    rng = MersenneTwister(42)
    for (edge, sy) in (("S", -1.0), ("N", 1.0))
        values = randn(rng, GA.transition_nnodes(edge), 3)
        for lo in (-1.0, 0.0)
            p = rand(rng, 20, 3) .* 2 .- 1
            p[:, 2] .= sy
            p[:, 1] = (p[:, 1] .+ 1) ./ 2 .+ lo
            coarse = _trace(edge, p, values)
            fine_nodes = reference_nodes("")
            fine_nodes[:, 1] = (fine_nodes[:, 1] .+ 1) ./ 2 .+ lo
            fine_nodes[:, 2] .= sy
            fine_values = _trace(edge, fine_nodes, values)
            q = copy(p)
            q[:, 1] = 2 .* (p[:, 1] .- lo) .- 1
            @test _trace("", q, fine_values) ≈ coarse atol = 1e-12
        end
    end
end

@testset "wall mesh has one domain and a positive map" begin
    a = wall_mesh(1; distortion=0.0)
    b = wall_mesh(1; distortion=0.98)
    @test length(a.cells) == 272
    @test size(a.xyz, 1) == 528
    @test length(b.cells) == 272
    fine = wall_mesh(1; kind=:fine)
    @test length(fine.cells) == 320
    @test size(fine.xyz, 1) == 600
    @test count(a.boundary) > 0
    outside = [abs(a.logical[i, 1] - 0.5) >= 0.5 - 1e-12 ||
               abs(a.logical[i, 2] - 1.0) >= 0.5 - 1e-12 for i in axes(a.logical, 1)]
    @test a.xyz[outside, :] ≈ b.xyz[outside, :] atol = 1e-12
    @test wall_map([0.5 1.0 0.1]; distortion=0.4)[1, 1] ≈ 0.7 atol = 1e-12
    @test_throws ArgumentError wall_mesh(1; distortion=1.0)
    qSJ, qICN, _ = GA.sampled_quality(a)
    @test qSJ ≈ 0.95782628522115 rtol = 1e-8
    @test qICN ≈ 0.49581728539278436 rtol = 1e-8
    @test GA.certified_det_min(a) ≈ 0.0008203125 rtol = 1e-8
    @test GA.certified_det_min(b) > 0
end

@testset "quadratic rank drops when the coarse cell becomes affine" begin
    expected = (0.0 => 12, 0.15 => 9, 0.5 => 12)
    for (δ, rank) in expected
        mesh = wall_mesh(1; distortion=δ)
        cell = mesh.cells[findfirst(GA.cancellation_cell, mesh.cells)]
        @test GA.quadratic_rank(cell, mesh.xyz; order=8) == rank
    end
    mesh = wall_mesh(1; distortion=0.0)
    @test GA.worst_quadratic(mesh; order=10) ≈ 2.528312606593604 rtol = 1e-6
end

@testset "FinEtools accepts the transition element" begin
    nodes = reference_nodes("SN") * [0.5 0.0 0.0; 0.0 0.4 0.0; 0.0 0.0 0.15] .+ [1.0 2.0 0.0]
    fes = GA.element_set("SN", reshape(collect(1:12), 1, 12))
    fens = GA.FENodeSet(nodes)
    geom = GA.NodalField(fens.xyz)
    u = GA.NodalField(zeros(12, 3))
    GA.numberdofs!(u)
    material = GA.MatDeforElastIso(GA.DeforModelRed3D, 1.0, 0.3)
    femm = GA.FEMMDeforLinear(GA.DeforModelRed3D,
                              GA.IntegDomain(fes, GA.tensor_rule_fes("SN", 3)), material)
    K = GA.stiffness(femm, geom, u)
    ev = sort(eigvals(Symmetric(Matrix(K))))
    @test count(<(1e-9), ev) == 6
    @test ev[7] > 1e-6
end

@testset "affine and rigid fields are reproduced on the distorted wall" begin
    mesh = wall_mesh(1; distortion=0.85)
    for field in (:affine, :rigid)
        row = solve_wall(mesh; field, order=2)
        @test row.E_I < 1e-12
        @test row.E_h < 1e-10
        @test row.relative_algebraic_residual < 1e-8
    end
end

@testset "planar transition is nodal and matches two fine edges" begin
    for edges in ("", "E", "W", "EW", "S", "N")
        nodes = GA.qnodes(edges)
        for a in axes(nodes, 1)
            N, G = qshapes(edges, nodes[a, 1], nodes[a, 2])
            @test N[a] ≈ 1 atol = 1e-12
            @test sum(N) ≈ 1 atol = 1e-12
            @test sum(G; dims=1) ≈ zeros(1, 2) atol = 1e-12
            @test N' * nodes ≈ nodes[a:a, :] atol = 1e-12
        end
    end
    # W edge, ξ = -1: the hat is piecewise linear between the corner and the midside.
    Nw, _ = qshapes("W", -1.0, 0.0)
    @test Nw[5] ≈ 1 atol = 1e-12
    @test Nw[1:4] ≈ zeros(4) atol = 1e-12
    Nw, _ = qshapes("W", -1.0, -0.5)
    @test Nw[1] ≈ 0.5 atol = 1e-12
    @test Nw[5] ≈ 0.5 atol = 1e-12
end

@testset "tip refinement: transition share against distorted elements" begin
    coarse = refine_inclusion(0)
    @test refined_area(coarse) ≈ 4 atol = 1e-8
    @test all(cell.edges == "" for cell in coarse.cells)
    band = refine_inclusion(2)
    @test refined_area(band) ≈ 4 atol = 1e-8
    @test any(cell.edges != "" for cell in band.cells)
    plain = solve_refined(refine_inclusion(1); young_inclusion=GA.MATRIX_E)
    @test plain.energy ≈ homogeneous_energy() rtol = 1e-12
    @test plain.eta2 < 1e-18
    base = solve_refined(coarse)
    local_ = solve_refined(band)
    full = solve_refined(refine_inclusion(2; uniform=true))
    @test base.transitions == 0
    @test base.eta_distorted > 0.25
    @test local_.eta_transition > base.eta_transition
    @test local_.eta_transition > 0.15
    @test local_.area_transition < 0.05
    @test local_.eta_both > 0.1
    @test full.relative_gap < local_.relative_gap
    @test full.transitions == 0
end

@testset "inclusion mesh fills the square and lies on the ellipse" begin
    mesh = inclusion_mesh(32, 4; nr_in=2)
    @test GA.mesh_area(mesh) ≈ GA.INCLUSION_L^2 atol = 1e-10
    @test GA.INCLUSION_RX ≈ sqrt(0.125)
    @test GA.INCLUSION_RY ≈ 0.15 * GA.INCLUSION_RX
    centre = GA.INCLUSION_L / 2
    for i in 0:(mesh.nθ - 1)
        id = 1 + (mesh.nr_in - 1) * mesh.nθ + i + 1
        x = (mesh.xyz[id, 1] - centre) / GA.INCLUSION_RX
        y = (mesh.xyz[id, 2] - centre) / GA.INCLUSION_RY
        @test x^2 + y^2 ≈ 1 atol = 1e-10
    end
    for corner in ((0.0, 0.0), (0.0, 2.0), (2.0, 0.0), (2.0, 2.0))
        @test any(row -> hypot(mesh.xyz[row, 1] - corner[1], mesh.xyz[row, 2] - corner[2]) < 1e-10,
                  axes(mesh.xyz, 1))
    end
    origin = findfirst(row -> hypot(mesh.xyz[row, 1], mesh.xyz[row, 2]) < 1e-10, axes(mesh.xyz, 1))
    @test origin in mesh.left
    @test origin in mesh.bottom
end

@testset "homogeneous plate energy is exact" begin
    row = solve_inclusion(inclusion_mesh(24, 3); young_inclusion=GA.MATRIX_E)
    @test row.energy ≈ homogeneous_energy() rtol = 1e-12
    @test row.relative_algebraic_residual < 1e-10
end

@testset "inclusion energy approaches the extrapolated reference" begin
    coarse = solve_inclusion(inclusion_mesh(24, 3; nr_in=2))
    fine = solve_inclusion(inclusion_mesh(48, 6; nr_in=2))
    @test coarse.energy < fine.energy < INCLUSION_ENERGY
    @test abs(fine.energy - INCLUSION_ENERGY) / INCLUSION_ENERGY < 2e-3
    @test fine.relative_algebraic_residual < 1e-9
end

@testset "undistorted wall matches the Python elasticity solve" begin
    mesh = wall_mesh(1; distortion=0.0)
    row = solve_wall(mesh; field=:wall_x, order=10)
    @test row.elements == 272
    @test row.free_dofs == 312
    @test row.E_I ≈ 0.00019665708282502119 rtol = 1e-6
    @test row.E_h ≈ 0.00019439266432989146 rtol = 1e-6
    @test row.relative_error ≈ 0.03891207156591932 rtol = 1e-6
    @test row.patch_Eh ≈ 8.298520241403396e-5 rtol = 1e-6
end

include("test_channels.jl")
include("test_cavity.jl")
