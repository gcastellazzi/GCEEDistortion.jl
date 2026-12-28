using GCEEDistortion
using Printf

include(joinpath(@__DIR__, "cavity_options.jl"))

# Campaign of the spherical cavity example, for one element space.
#
#   julia --project=. scripts/run_cavity.jl                     # H8, levels 4 8 16
#   julia --project=. scripts/run_cavity.jl --space H20
#   julia --project=. scripts/run_cavity.jl --space H27 --levels 4,8
#
# `--quick` stops at n = 8. `--levels`, `--grades` and `--loads` take comma lists.
space = cli_space(ARGS)
quick = "--quick" in ARGS
levels = cli_ints(ARGS, "levels", space === :H8 ? "4,8,16" : "4,8")
quick && (levels = Tuple(filter(<=(8), collect(levels))))
grades = cli_floats(ARGS, "grades", "1.0,1.5,2.0,3.0")
loads = cli_symbols(ARGS, "loads", "axis,edge,corner,hydrostatic,shear")
tag = space_tag(space)

keep_level = minimum((8, maximum(levels)))
keep = (n, g, load) -> n == keep_level && g == 1.0
@printf("space=%s levels=%s grades=%s loads=%s\n", space, levels, grades, loads)
flush(stdout)
rows, locals = cavity_study(levels, grades, loads; space, keep)

root = normpath(joinpath(@__DIR__, ".."))
mkpath(joinpath(root, "data"))
write_study(joinpath(root, "data", "cavity_$(tag).csv"), rows)
for ((n, g, load), v) in locals
    path = joinpath(root, "data", "cavity_local_$(tag)_n$(n)_g$(g)_$(load).csv")
    open(path, "w") do io
        println(io, "E_I,E_h,oracle,q_SJ,q_ICN,chi")
        for c in eachindex(v.EI)
            println(io, join((v.EI[c], v.Eh[c], v.oracle[c], v.qSJ[c], v.qICN[c], v.chi[c]), ","))
        end
    end
end

println("spc  n grade load          E_I        E_h      rel.err  θ/E_I   θ/E_h   diag/E_I ρθ      ρSJ     ρICN    ρχ      qSJ   qICN  χmax  rank     bil    tri    curv")
for r in rows
    if !r.valid
        @printf("%-4s%2d %.1f %-11s INVALID: detmin = %+.3e, qSJ = %+.4f\n",
                r.space, r.n, r.grade, r.load, r.det_min, r.q_SJ)
        continue
    end
    @printf("%-4s%2d %.1f %-11s %.4e %.4e %.4f  %.4f  %.4f  %.4f  %6.3f %6.3f %6.3f %6.3f  %.3f %.3f %.2f %2d-%2d %.3f %.3f %.3f\n",
            r.space, r.n, r.grade, r.load, r.E_I, r.E_h, r.relative_error, r.oracle / r.E_I, r.oracle / r.E_h,
            r.diagonal / r.E_I, r.rho_oracle, r.rho_SJ, r.rho_ICN, r.rho_chi, r.q_SJ, r.q_ICN,
            r.chi_max, r.rank_min, r.rank_max, r.bilinear_max, r.trilinear_max, r.curvature_max)
end
