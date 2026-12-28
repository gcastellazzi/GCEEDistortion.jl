using GCEEDistortion
include(joinpath(@__DIR__, "palette.jl"))
paper_defaults()
using Printf

# Schröder et al. 2021, §5.2. Rings are graded toward the interface.
const LEVELS = ((32, 2, 4), (48, 2, 6), (64, 3, 8), (96, 3, 12), (128, 4, 16))

function polylines(xyz, conn)
    xs = Float64[]
    ys = Float64[]
    for e in axes(conn, 1)
        idx = conn[e, :]
        append!(xs, xyz[idx, 1])
        append!(ys, xyz[idx, 2])
        push!(xs, xyz[idx[1], 1], NaN)
        push!(ys, xyz[idx[1], 2], NaN)
    end
    return xs, ys
end

function plot_mesh(root)
    mesh = inclusion_mesh(64, 8; nr_in=3, growth=2.0)
    matrix = mesh.quads[.!mesh.quad_inclusion, :]
    inc_quads = mesh.quads[mesh.quad_inclusion, :]
    c_matrix = C_TMOP
    c_inclusion = C_GCEE
    panels = []
    for (xlim, ylim, title) in (
        ((-0.04, 2.04), (-0.04, 2.04), "plate"),
        ((1.22, 1.46), (0.94, 1.06), "right tip"),
    )
        plt = plot(; aspect_ratio=:equal, xlims=xlim, ylims=ylim, title=title,
                   xlabel="x", ylabel="y", legend=:topright)
        xs, ys = polylines(mesh.xyz, matrix)
        plot!(plt, xs, ys; color=c_matrix, linewidth=0.35, label="matrix")
        xs, ys = polylines(mesh.xyz, inc_quads)
        plot!(plt, xs, ys; color=c_inclusion, linewidth=0.45, label="inclusion")
        xs, ys = polylines(mesh.xyz, mesh.tris)
        plot!(plt, xs, ys; color=c_inclusion, linewidth=0.45, label="")
        push!(panels, plt)
    end
    figures = joinpath(root, "figures")
    mkpath(figures)
    out = joinpath(figures, "elliptical_inclusion.pdf")
    savefig(plot(panels...; layout=(1, 2), size=(980, 460)), out)
    @printf("wrote %s\n", out)
    return out
end

function main()
    root = normpath(joinpath(@__DIR__, ".."))
    data = joinpath(root, "data")
    mkpath(data)
    rows = NamedTuple[]
    for (nθ, nr_in, nr_out) in LEVELS
        push!(rows, solve_inclusion(inclusion_mesh(nθ, nr_out; nr_in)))
    end
    path = joinpath(data, "elliptical_inclusion.csv")
    open(path, "w") do io
        println(io, "n_theta,nr_in,nr_out,elements,nodes,dofs,free_dofs,energy,reference,relative_error,algebraic_residual")
        for row in rows
            rel = (row.energy - INCLUSION_ENERGY) / INCLUSION_ENERGY
            @printf(io, "%d,%d,%d,%d,%d,%d,%d,%.16e,%.16e,%.16e,%.16e\n",
                    row.nθ, row.nr_in, row.nr_out, row.elements, row.nodes, row.dofs,
                    row.free_dofs, row.energy, INCLUSION_ENERGY, rel, row.algebraic_residual)
        end
    end
    @printf("wrote %s\n", path)
    println("nθ   nr   dofs    energy            relative gap")
    for row in rows
        rel = (row.energy - INCLUSION_ENERGY) / INCLUSION_ENERGY
        @printf("%3d  %2d  %5d  %.12e  %+.4e\n", row.nθ, row.nr_out, row.dofs, row.energy, rel)
    end
    return root
end

root = main()

try
    using Plots
    plot_mesh(root)
catch err
    @warn "Plot skipped" exception = err
end
