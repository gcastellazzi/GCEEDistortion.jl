# Fixed-domain distortion sweep. Geometric scores are computed once per mesh.
# The two quadratic fields then share them, which is the comparison in Paper B:
# identical geometry, different approximation error.

const PAPER_DISTORTIONS = (0.0, 0.25, 0.5, 0.7, 0.85, 0.95, 0.98)

"""
    distortion_study(n=1; distortions=PAPER_DISTORTIONS, kinds=(:transition, :fine),
                     fields=(:wall_x, :wall_y), order=6)

One row per solve. Amplification is the error divided by the undistorted
error of the same mesh, field and level. `fine_penalty` is the transition
error divided by the fine-mesh error at the same distortion.
"""
function distortion_study(n::Integer=1; distortions=PAPER_DISTORTIONS,
                          kinds=(:transition, :fine), fields=(:wall_x, :wall_y),
                          order::Integer=6)
    rows = NamedTuple[]
    metrics = Dict{Tuple{Int,Float64,Symbol},NamedTuple}()
    for kind in kinds, δ in distortions
        mesh = wall_mesh(n; distortion=δ, kind)
        metrics[(n, float(δ), kind)] = wall_metrics(mesh; order)
        for field in fields
            row = solve_wall(mesh; field, order)
            push!(rows, merge(row, metrics[(n, float(δ), kind)]))
        end
    end
    return _with_ratios(rows)
end

function _with_ratios(rows)
    out = NamedTuple[]
    for row in rows
        base = findfirst(r -> r.n == row.n && r.mesh == row.mesh &&
                               r.field == row.field && r.distortion == 0, rows)
        fine = findfirst(r -> r.n == row.n && r.mesh == :fine &&
                               r.field == row.field && r.distortion == row.distortion, rows)
        base === nothing && error("missing undistorted baseline for $(row.field)")
        fine === nothing && error("missing fine mesh for $(row.field) at δ = $(row.distortion)")
        push!(out, merge(row, (global_amplification=row.E_h / rows[base].E_h,
                               patch_amplification=row.patch_Eh / rows[base].patch_Eh,
                               fine_penalty=row.E_h / rows[fine].E_h)))
    end
    return out
end

"""Write the study as CSV. Missing spectral values are left blank."""
function write_study(path::AbstractString, rows)
    names = collect(keys(first(rows)))
    open(path, "w") do io
        println(io, join(string.(names), ","))
        for row in rows
            println(io, join(_csv.(values(row)), ","))
        end
    end
    return path
end

_csv(x::AbstractFloat) = isnan(x) ? "" : string(x)
_csv(x::Symbol) = string(x)
_csv(x) = string(x)
