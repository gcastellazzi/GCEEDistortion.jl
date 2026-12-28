using GCEEDistortion
include(joinpath(@__DIR__, "palette.jl"))
paper_defaults()
using Printf

function parse_args(args)
    n = 1
    order = 6
    full = false
    for arg in args
        if arg == "--full"
            full = true
        elseif startswith(arg, "--order=")
            order = parse(Int, split(arg, "=")[2])
        elseif startswith(arg, "--n=")
            n = parse(Int, split(arg, "=")[2])
        end
    end
    return n, order, full
end

n, order, full = parse_args(ARGS)
distortions = PAPER_DISTORTIONS

levels = full ? (1, 2) : (n,)
root = normpath(joinpath(@__DIR__, ".."))
data = joinpath(root, "data")
mkpath(data)

rows = NamedTuple[]
for level in levels
    append!(rows, distortion_study(level; distortions, order))
end
csv_path = joinpath(data, full ? "wall_transition_full.csv" : "wall_transition.csv")
write_study(csv_path, rows)
@printf("wrote %s (%d solves)\n", csv_path, length(rows))

println("n  mesh         field    δ     q_SJ    q_ICN   rel.err   A_Ω     A_P")
for row in rows
    row.field == :wall_x || continue
    @printf("%d  %-12s %-7s %4.2f  %6.3f  %6.3f  %8.5f  %6.3f  %6.3f\n",
            row.n, row.mesh, row.field, row.distortion, row.q_SJ, row.q_ICN,
            row.relative_error, row.global_amplification, row.patch_amplification)
end

try
    using Plots
    figures = joinpath(root, "figures")
    mkpath(figures)
    plt1 = plot(xlabel="δ", ylabel="E_h(δ) / E_h(0)", title="Global amplification, n = $(levels[1])")
    plt2 = plot(xlabel="δ", ylabel="patch ratio", title="Affected-patch amplification")
    for kind in (:transition, :fine), field in (:wall_x, :wall_y)
        sel = [r for r in rows if r.n == levels[1] && r.mesh == kind && r.field == field]
        isempty(sel) && continue
        sort!(sel; by=r -> r.distortion)
        label = string(kind) * ", " * (field == :wall_x ? "x² e_y" : "y² e_x")
        plot!(plt1, [r.distortion for r in sel], [r.global_amplification for r in sel],
              label=label, marker=:circle)
        plot!(plt2, [r.distortion for r in sel], [r.patch_amplification for r in sel],
              label=label, marker=:circle)
    end
    hline!(plt1, [1.2], label="20%", linestyle=:dot, color=:gray)
    hline!(plt2, [1.2], label="20%", linestyle=:dot, color=:gray)
    savefig(plot(plt1, plt2; layout=(1, 2), size=(900, 360)),
            joinpath(figures, "wall_distortion.pdf"))
    @printf("wrote %s\n", joinpath(figures, "wall_distortion.pdf"))
catch err
    @warn "Plot skipped" exception = err
end
