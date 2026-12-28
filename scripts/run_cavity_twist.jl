using GCEEDistortion
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "cavity_options.jl"))

# Twist campaign of the spherical cavity: the cavity nodes are rotated and the
# interior is relaxed, so the distortion is tangential rather than radial.
#
#   julia --project=. scripts/run_cavity_twist.jl               # H8
#   julia --project=. scripts/run_cavity_twist.jl --space H20
#   julia --project=. scripts/run_cavity_twist.jl --space H27 --quick
#
# `--quick` runs the n = 8 part only. `--n` is the base refinement of parts 1 to 3
# and `--refined` the one of part 4. The mid-side nodes of a quadratic mesh are
# free unknowns of the relaxation; part 5 compares that with carrying them along
# with their corners.
#
# `--parts 4` runs one part only, and `--suffix _n16` keeps its rows in files of
# their own, so a targeted run cannot overwrite a full campaign.
#
# `--no-solve` skips the finite element solve and reports the mesh, the geometry,
# `E_I`, the oracle and the correlations only (`E_h` is written as NaN). It is for
# the sizes whose Cholesky factor does not fit in memory: on a 24 GB machine the
# quadratic spaces at n = 16 need roughly 19 GB (H20) and 28 GB (H27).
space = cli_space(ARGS)
quick = "--quick" in ARGS
solve = !("--no-solve" in ARGS)
parts = cli_ints(ARGS, "parts", "1,2,3,4,5")
tag = space_tag(space) * cli_option(ARGS, "suffix", "")
n = first(cli_ints(ARGS, "n", "8"))
refined = first(cli_ints(ARGS, "refined", "16"))
root = normpath(joinpath(@__DIR__, ".."))
mkpath(joinpath(root, "data"))

loads = cli_symbols(ARGS, "loads", "axis,edge,corner,hydrostatic,shear")
@printf("space=%s n=%d refined=%d loads=%s quick=%s\n", space, n, refined, loads, quick)
flush(stdout)

# (1) theta_x sweep at the base refinement, harmonic relaxation, every load.
sweep = [(t, 0.0) for t in 0.0:5.0:45.0]
keep = (tx, ty, load) -> ty == 0.0 && (tx == 0.0 || tx == 45.0) && load === :axis
rows1, locals1, prof1 = NamedTuple[], Dict(), Dict()
if 1 in parts
    rows1, locals1, prof1 = cavity_twist_study(n, sweep, loads; space, keep)
    @printf("sweep done: %d rows\n", length(rows1))
    flush(stdout)
end

# (2) combinations of theta_x and theta_y.
grid = [(tx, ty) for tx in (0.0, 15.0, 30.0, 45.0), ty in (0.0, 15.0, 30.0, 45.0)]
rows2 = NamedTuple[]
if 2 in parts
    rows2, _, _ = cavity_twist_study(n, vec(grid), (:axis, :shear); space)
    @printf("grid done: %d rows\n", length(rows2))
    flush(stdout)
end

# (3) what the relaxation buys: the same twist with none, 20 Jacobi sweeps, and
# the harmonic limit.
rows3 = NamedTuple[]
for relax in (3 in parts ? (:none, :sweeps, :harmonic) : ())
    r, _, _ = cavity_twist_study(n, [(20.0, 0.0), (30.0, 0.0), (45.0, 0.0)],
                                 (:axis, :hydrostatic); space, relax, sweeps=20)
    append!(rows3, r)
end
@printf("relaxation comparison done: %d rows\n", length(rows3))
flush(stdout)

# (4) one refinement, to see whether the twist effect survives it.
rows4 = NamedTuple[]
prof4 = Dict()
if !quick && 4 in parts
    rows4, _, prof4 = cavity_twist_study(refined, [(0.0, 0.0), (20.0, 0.0), (45.0, 0.0)],
                                         (:axis, :hydrostatic); space, solve)
    @printf("n=%d done: %d rows\n", refined, length(rows4))
    flush(stdout)
end

# (5) the mid-side rule of a quadratic mesh: free unknowns of the edge graph, or
# carried along with the corners. The harmonic limits coincide for H20; the
# under-relaxed smoothing distinguishes them for both quadratic spaces.
rows5 = NamedTuple[]
if space !== :H8 && 5 in parts
    for midside in (:free, :carried), relax in (:harmonic, :sweeps)
        r, _, _ = cavity_twist_study(n, [(20.0, 0.0), (45.0, 0.0)], (:axis, :hydrostatic);
                                     space, relax, midside, sweeps=20)
        append!(rows5, r)
    end
    @printf("mid-side comparison done: %d rows\n", length(rows5))
    flush(stdout)
end

main = vcat(rows1, rows2, rows4)
isempty(main) || write_study(joinpath(root, "data", "cavity_twist_$(tag).csv"), main)
isempty(rows3) || write_study(joinpath(root, "data", "cavity_twist_relax_$(tag).csv"), rows3)
isempty(rows5) || write_study(joinpath(root, "data", "cavity_twist_midside_$(tag).csv"), rows5)

# The spreading profile: how much of the boundary rotation each node took up.
isempty(prof1) && isempty(prof4) || open(joinpath(root, "data", "cavity_twist_profile_$(tag).csv"), "w") do io
    println(io, "space,n,theta_x,theta_y,r,fraction,d")
    for (level, prof) in ((n, prof1), (refined, prof4))
        for ((tx, ty), v) in prof
            (tx == 0.0 && ty == 0.0) && continue
            for i in eachindex(v.r)
                @printf(io, "%s,%d,%.1f,%.1f,%.9f,%.9f,%.9f\n", space, level, tx, ty,
                        v.r[i], v.frac[i], v.dnorm[i])
            end
        end
    end
end

for ((tx, ty, load), v) in locals1
    path = joinpath(root, "data", "cavity_twist_local_$(tag)_n$(n)_tx$(tx)_$(load).csv")
    open(path, "w") do io
        println(io, "E_I,E_h,oracle,q_SJ,q_ICN,chi")
        for c in eachindex(v.EI)
            println(io, join((v.EI[c], v.Eh[c], v.oracle[c], v.qSJ[c], v.qICN[c], v.chi[c]), ","))
        end
    end
end

hdr = "spc   n  tx   ty euler rlx       mid      load      E_I        E_h      rel.err  th/E_I  diag/E_I  rho_th  rho_SJ  rho_ICN rho_chi  qSJ    qICN   chimax   dint   curv"
println(hdr)
for r in vcat(rows1, rows2, rows3, rows4, rows5)
    if !r.valid
        @printf("%-4s%2d %4.1f %4.1f %5.1f %-9s %-8s %-11s  INVALID: detmin = %+.3e, qSJ = %+.4f\n",
                r.space, r.n, r.theta_x, r.theta_y, r.euler_deg, r.relax, r.midside, r.load,
                r.det_min, r.q_SJ)
        continue
    end
    @printf("%-4s%2d %4.1f %4.1f %5.1f %-9s %-8s %-11s %.4e %.4e %.4f  %.4f  %.4f  %6.4f %6.3f %6.3f %6.3f %.4f %.4f %8.2f %.4f %.4f\n",
            r.space, r.n, r.theta_x, r.theta_y, r.euler_deg, r.relax, r.midside, r.load,
            r.E_I, r.E_h, r.relative_error, r.oracle / r.E_I, r.diagonal / r.E_I, r.rho_oracle,
            r.rho_SJ, r.rho_ICN, r.rho_chi, r.q_SJ, r.q_ICN, r.chi_max, r.d_max_interior,
            r.curvature_max)
end
