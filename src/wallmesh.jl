# The perforated wall of Paper B. Logical coordinates are built first. The
# physical map then skews the opening and, through δ, slides the mesh inside
# the left pier. Break lines of the map are mesh lines, so every cell stays a
# straight-edged extrusion of a bilinear quadrilateral.

"""One cell of the wall mesh."""
struct WallCell
    edges::String
    region::Symbol
    conn::Vector{Int}
    logical::Matrix{Float64}
end

"""
    WallMesh

Physical node coordinates in `xyz`, with the logical coordinates retained so
the distortion can be varied without changing the connectivity.
"""
struct WallMesh
    xyz::Matrix{Float64}
    logical::Matrix{Float64}
    boundary::BitVector
    cells::Vector{WallCell}
    n::Int
    kind::Symbol
    distortion::Float64
    opening_skew::Float64
end

"""Image of logical wall coordinates. `distortion` must lie in `[0, 1)`."""
function wall_map(logical::AbstractMatrix; distortion::Real=0.0, opening_skew::Real=0.3)
    0 <= distortion < 1 || throw(ArgumentError("Require 0 <= distortion < 1"))
    0 <= opening_skew < 1 || throw(ArgumentError("Require 0 <= opening_skew < 1"))
    xyz = Matrix{Float64}(logical)
    for i in axes(xyz, 1)
        x, y = xyz[i, 1], xyz[i, 2]
        phi = min(x, 4 - x, 1)
        psi = max(0.0, min(y - 1, 3 - y, 1))
        hx = max(0.0, 1 - abs(x - 0.5) / 0.5)
        hy = max(0.0, 1 - abs(y - 1) / 0.5)
        xyz[i, 1] = x + opening_skew * phi * psi + 0.5 * distortion * hx * hy
    end
    return xyz
end

function _rectangles(n::Integer, kind::Symbol)
    kind in (:transition, :fine) || throw(ArgumentError("kind must be :transition or :fine"))
    rects = NamedTuple{(:x0, :x1, :y0, :y1, :edges, :region),
                       Tuple{Float64,Float64,Float64,Float64,String,Symbol}}[]
    specs = (
        (y0=0.0, y1=1.0, ny=4n, pier=false),
        (y0=1.0, y1=2.0, ny=(kind == :transition ? 2n : 4n), pier=true),
        (y0=2.0, y1=3.0, ny=4n, pier=false),
    )
    for spec in specs
        ys = range(spec.y0, spec.y1; length=spec.ny + 1)
        spans = spec.pier ? ((0.0, 1.0), (3.0, 4.0)) : ((0.0, 4.0),)
        denom = spec.pier && kind == :transition ? 2n : 4n
        for (xa, xb) in spans
            nx = round(Int, (xb - xa) * denom)
            xs = range(xa, xb; length=nx + 1)
            for i in 1:nx, j in 1:spec.ny
                edges = ""
                if spec.pier && kind == :transition
                    j == 1 && (edges *= "S")
                    j == spec.ny && (edges *= "N")
                end
                region = isempty(edges) ? (spec.pier ? :pier : :band) : :transition
                push!(rects, (x0=xs[i], x1=xs[i + 1], y0=ys[j], y1=ys[j + 1],
                              edges=edges, region=region))
            end
        end
    end
    return rects
end

function _boundary_node(x, y, z)
    outer = isapprox(x, 0; atol=1e-10) || isapprox(x, 4; atol=1e-10) ||
            isapprox(y, 0; atol=1e-10) || isapprox(y, 3; atol=1e-10)
    onx = isapprox(x, 1; atol=1e-10) || isapprox(x, 3; atol=1e-10)
    ony = isapprox(y, 1; atol=1e-10) || isapprox(y, 2; atol=1e-10)
    hole = (onx && 1 - 1e-10 <= y <= 2 + 1e-10) || (ony && 1 - 1e-10 <= x <= 3 + 1e-10)
    return outer || hole || isapprox(z, 0; atol=1e-10) || isapprox(z, 0.3; atol=1e-10)
end

"""
    wall_mesh(n=1; distortion=0, kind=:transition, opening_skew=0.3)

Wall `(0,4)×(0,3)×(0,0.3)` with opening `[1,3]×[1,2]`.

`:transition` uses pier step `1/(2n)` and band step `1/(4n)`. `:fine` uses
`1/(4n)` everywhere in the wall plane. Both have `2n` layers through the
thickness and the same physical map, so they describe one domain.
"""
function wall_mesh(n::Integer=1; distortion::Real=0.0, kind::Symbol=:transition,
                   opening_skew::Real=0.3)
    n >= 1 || throw(ArgumentError("n must be a positive integer"))
    logical_nodes = NTuple{3,Float64}[]
    lookup = Dict{NTuple{3,Float64},Int}()
    cells = WallCell[]
    zs = range(0.0, 0.3; length=2n + 1)
    for rect in _rectangles(n, kind)
        ref = reference_nodes(rect.edges)
        lo = (rect.x0, rect.y0)
        hi = (rect.x1, rect.y1)
        for k in 1:(2n)
            z0, z1 = zs[k], zs[k + 1]
            conn = Vector{Int}(undef, size(ref, 1))
            logical = Matrix{Float64}(undef, size(ref, 1), 3)
            for a in axes(ref, 1)
                logical[a, 1] = lo[1] + (ref[a, 1] + 1) * (hi[1] - lo[1]) / 2
                logical[a, 2] = lo[2] + (ref[a, 2] + 1) * (hi[2] - lo[2]) / 2
                logical[a, 3] = z0 + (ref[a, 3] + 1) * (z1 - z0) / 2
                key = ntuple(d -> round(logical[a, d]; digits=12), 3)
                conn[a] = get!(lookup, key) do
                    push!(logical_nodes, ntuple(d -> logical[a, d], 3))
                    return length(logical_nodes)
                end
            end
            push!(cells, WallCell(rect.edges, rect.region, conn, logical))
        end
    end
    logical = Matrix{Float64}(undef, length(logical_nodes), 3)
    for (i, p) in pairs(logical_nodes)
        logical[i, :] .= p
    end
    boundary = BitVector(_boundary_node(logical[i, 1], logical[i, 2], logical[i, 3])
                          for i in axes(logical, 1))
    xyz = wall_map(logical; distortion, opening_skew)
    return WallMesh(xyz, logical, boundary, cells, Int(n), kind, float(distortion),
                    float(opening_skew))
end

"""Logical bounding box lies in the pier patch that contains the distortion."""
function in_patch(cell::WallCell)
    lo = vec(minimum(cell.logical; dims=1))
    hi = vec(maximum(cell.logical; dims=1))
    return lo[1] >= -1e-10 && hi[1] <= 1 + 1e-10 &&
           lo[2] >= 0.5 - 1e-10 && hi[2] <= 1.5 + 1e-10
end

"""The cell on which the bilinear coefficient cancels at `δ = 0.15` when `n = 1`."""
function cancellation_cell(cell::WallCell)
    lo = vec(minimum(cell.logical; dims=1))
    hi = vec(maximum(cell.logical; dims=1))
    return all(isapprox.(lo, [0.0, 1.0, 0.0]; atol=1e-8)) &&
           all(isapprox.(hi, [0.5, 1.5, 0.15]; atol=1e-8))
end
