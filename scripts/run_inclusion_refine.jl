using GCEEDistortion
include(joinpath(@__DIR__, "palette.jl"))
paper_defaults()
using Printf

# Three tip bisections, each compared with the mesh that refines every sector.
const LEVELS = 0:3

function write_row(io, row)
    relchi(x) = isnan(x) ? "" : @sprintf("%.8e", x)
    @printf(io, "%d,%s,%d,%d,%d,%d,%d,%.16e,%.16e,%.16e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%s,%.8e,%.8e\n",
            row.level, row.uniform ? "uniform" : "transition",
            row.elements, row.transitions, row.distorted, row.dofs, row.free_dofs,
            row.energy, INCLUSION_ENERGY, row.relative_gap, row.eta2,
            row.eta_transition, row.eta_distorted, row.eta_both, row.eta_tip,
            row.area_transition, relchi(row.chi_transition), row.chi_regular, row.qSJ_min)
end

function main()
    root = normpath(joinpath(@__DIR__, ".."))
    data = joinpath(root, "data")
    mkpath(data)
    rows = NamedTuple[]
    for level in LEVELS, uniform in (false, true)
        level == 0 && uniform && continue
        push!(rows, solve_refined(refine_inclusion(level; uniform)))
    end
    path = joinpath(data, "inclusion_refinement.csv")
    open(path, "w") do io
        println(io, "level,mesh,elements,transitions,distorted,dofs,free_dofs,energy,reference,relative_gap,eta2,eta_transition,eta_distorted,eta_both,eta_tip,area_transition,chi_transition,chi_regular,qSJ_min")
        for row in rows
            write_row(io, row)
        end
    end
    @printf("wrote %s\n", path)
    println("level  mesh         dofs   gap        eta trans  eta dist   both    tip     area trans")
    for row in rows
        @printf("%d      %-11s %5d  %+.4e  %6.3f     %6.3f   %6.3f  %6.3f   %6.3f\n",
                row.level, row.uniform ? "uniform" : "transition", row.dofs,
                row.relative_gap, row.eta_transition, row.eta_distorted,
                row.eta_both, row.eta_tip, row.area_transition)
    end
    return root, rows
end

function polylines(xyz, cells, keep)
    xs, ys = Float64[], Float64[]
    for cell in cells
        keep(cell) || continue
        idx = cell.conn[1:4]
        append!(xs, xyz[idx, 1])
        append!(ys, xyz[idx, 2])
        push!(xs, xyz[idx[1], 1], NaN)
        push!(ys, xyz[idx[1], 2], NaN)
    end
    return xs, ys
end

function triangle_lines(xyz, tris)
    xs, ys = Float64[], Float64[]
    for e in axes(tris, 1)
        idx = tris[e, :]
        append!(xs, xyz[idx, 1])
        append!(ys, xyz[idx, 2])
        push!(xs, xyz[idx[1], 1], NaN)
        push!(ys, xyz[idx[1], 2], NaN)
    end
    return xs, ys
end

function plot_study(root, rows)
    mesh = refine_inclusion(2)
    solved = only(row for row in rows if row.level == 2 && !row.uniform)
    kinds = [(cell, rec) -> !rec.transition && !rec.distorted,
             (cell, rec) -> rec.distorted && !rec.transition,
             (cell, rec) -> rec.transition]
    colors = [C_TMOP, C_ACCENT, C_GCEE]
    labels = ["regular", "distorted", "transition"]
    plt = plot(; aspect_ratio=:equal, xlims=(-0.05, 2.05), ylims=(-0.05, 2.05),
               xlabel="x", ylabel="y", title="level 2, tip bands", legend=:topright)
    for (keep, color, label) in zip(kinds, colors, labels)
        chosen = [mesh.cells[i] for i in eachindex(mesh.cells) if keep(mesh.cells[i], solved.records[i])]
        xs, ys = polylines(mesh.xyz, chosen, _ -> true)
        plot!(plt, xs, ys; color=color, linewidth=label == "regular" ? 0.3 : 0.8, label=label)
    end
    xs, ys = triangle_lines(mesh.xyz, mesh.tris)
    plot!(plt, xs, ys; color=C_GCEE, linewidth=0.3, label="")
    trans = [row for row in rows if !row.uniform]
    bars = plot(; xlabel="bisection", ylabel="share of the indicator",
                title="local error", ylims=(0, 1), legend=:topleft)
    plot!(bars, [row.level for row in trans], [row.eta_transition for row in trans];
          marker=:circle, label="transition", color=C_GCEE)
    plot!(bars, [row.level for row in trans], [row.eta_distorted for row in trans];
          marker=:diamond, label="distorted", color=C_ACCENT)
    plot!(bars, [row.level for row in trans], [row.eta_both for row in trans];
          marker=:square, label="both", color=:black)
    figures = joinpath(root, "figures")
    mkpath(figures)
    out = joinpath(figures, "inclusion_refinement.pdf")
    savefig(plot(plt, bars; layout=(1, 2), size=(980, 460)), out)
    @printf("wrote %s\n", out)
end

root, rows = main()

try
    using Plots
    plot_study(root, rows)
catch err
    @warn "Plot skipped" exception = err
end
