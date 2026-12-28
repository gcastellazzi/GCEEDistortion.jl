using GCEEDistortion
using Printf

include(joinpath(@__DIR__, "cavity_options.jl"))

# The section x = 0 of the twisted O-grid, for the figure. The twist is about the
# x axis, which leaves that plane invariant, so the section is exact. On a
# quadratic mesh the segments are the half-edges, so a drawn line passes through
# the mid-side nodes.
#
#   julia --project=. scripts/export_twist_section.jl [--space H20]
space = cli_space(ARGS)
suffix = space === :H8 ? "" : "_" * space_tag(space)
root = normpath(joinpath(@__DIR__, ".."))
mkpath(joinpath(root, "data"))
base = cavity_mesh(8; space)
cases = [(0.0, :harmonic), (25.0, :harmonic), (45.0, :harmonic), (45.0, :none), (45.0, :sweeps)]
open(joinpath(root, "data", "cavity_twist_section$(suffix).csv"), "w") do io
    println(io, "theta_x,relax,y0,z0,y1,z1")
    for (tx, relax) in cases
        mesh, _ = cavity_twist(base, deg2rad(tx), 0.0; relax, sweeps=20)
        segs = cavity_section_edges(mesh; axis=1)
        for s in segs
            @printf(io, "%.1f,%s,%.9f,%.9f,%.9f,%.9f\n", tx, relax, s[1], s[2], s[3], s[4])
        end
        @printf("theta_x=%4.1f %-9s %d segments\n", tx, relax, length(segs))
    end
end
