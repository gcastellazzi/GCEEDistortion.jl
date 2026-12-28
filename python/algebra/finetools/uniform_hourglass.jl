# Can a conforming mesh put every element on the cancellation locus?
#
# Two things have to hold simultaneously:
#   (a) the symmetric tangential mode tau_b = tau_t in every element;
#   (b) the hourglass amplitude dy with the SAME sign in every element.
#
# (a) is easy and we got it wrong before: shifting *every* horizontal midside
# node by the same amount along x gives each element both its bottom and its
# top node shifted, hence tau_b = tau_t.
#
# (b) looks impossible with the usual checkerboard, but the element hourglass
# is a second difference of the nodal displacement, so a bilinear displacement
# field d(i,j) = alpha*i*j makes it constant.

using FinEtools, LinearAlgebra, Printf

exact_u(x, y)  = x^2 * y
exact_gu(x, y) = [2x*y, x^2]

"""Per-element modal parameters, read off the nodal coordinates."""
function element_params(xy)
    # corners 1..4, midsides 5..8 (S, E, N, W) in FinEtools Q8 ordering
    c = xy[1:4, :]
    a1 = 0.25 * (-c[1,:] + c[2,:] + c[3,:] - c[4,:])
    a2 = 0.25 * (-c[1,:] - c[2,:] + c[3,:] + c[4,:])
    e  = 0.25 * ( c[1,:] - c[2,:] + c[3,:] - c[4,:])
    hK = 2sqrt(abs(det(hcat(a1, a2))))
    dx, dy = 2e[1]/hK, 2e[2]/hK
    # tangential offsets: midside node minus the midpoint of its edge,
    # projected on the edge direction
    function tang(nmid, p, q)
        mid = 0.5 * (c[p,:] + c[q,:])
        t = c[q,:] - c[p,:]; t ./= norm(t)
        return 2 * dot(xy[nmid,:] - mid, t) / hK
    end
    taub = tang(5, 1, 2)      # S edge
    taut = tang(7, 4, 3)      # N edge, oriented the same way as S
    return hK, dx, dy, taub, taut
end

function build(n, m, L, H, alpha, tau)
    fens, fes = Q8block(L, H, n, m)
    xy = deepcopy(fens.xyz)
    hx, hy = L/n, H/m
    isnode(v, s) = abs(v/s - round(v/s)) < 1e-7
    vert = [isnode(xy[k,1], hx) && isnode(xy[k,2], hy) for k in axes(xy,1)]

    # 1. twist the vertices: a bilinear y-displacement makes the element
    #    hourglass (a second difference) constant across the mesh
    for k in axes(xy, 1)
        if vert[k]
            i, j = round(Int, xy[k,1]/hx), round(Int, xy[k,2]/hy)
            xy[k,2] += alpha * i * j
        end
    end

    # 2. put every midside node back at the midpoint of its (now moved) edge,
    #    otherwise the twist leaves it with a spurious tangential offset
    conns = connasarray(fes)
    for i in axes(conns, 1)
        c = conns[i, :]
        for (mid, p, q) in ((5,1,2), (6,2,3), (7,3,4), (8,4,1))
            xy[c[mid], :] = 0.5 * (xy[c[p], :] + xy[c[q], :])
        end
    end

    # 3. now apply the intended symmetric tangential offset, along each
    #    horizontal edge, in its own direction
    shifted = Set{Int}()
    for i in axes(conns, 1)
        c = conns[i, :]
        for (mid, p, q) in ((5,1,2), (7,4,3))     # S and N, same orientation
            c[mid] in shifted && continue
            t = xy[c[q], :] - xy[c[p], :]
            xy[c[mid], :] += tau * t / 2
            push!(shifted, c[mid])
        end
    end
    fens.xyz = xy
    return fens, fes
end

function interp_error2(fens, fes)
    idom = IntegDomain(fes, GaussRule(2, 6))
    npts, Ns, gradNparams, w, pc = integrationdata(idom)
    conns = connasarray(fes)
    acc = 0.0
    for i in axes(conns, 1)
        c = conns[i, :]
        xe = fens.xyz[c, :]
        ue = [exact_u(xe[a,1], xe[a,2]) for a in axes(xe,1)]
        for j in 1:npts
            J = transpose(xe) * gradNparams[j]
            gradN = gradNparams[j] / J
            xq = transpose(xe) * Ns[j]
            g = transpose(gradN) * ue
            e = exact_gu(xq[1], xq[2]) - vec(g)
            acc += dot(e, e) * det(J) * w[j]
        end
    end
    return acc
end

function report(n, m, L, H, alpha, tau, tag)
    fens, fes = build(n, m, L, H, alpha, tau)
    conns = connasarray(fes)
    ps = [element_params(fens.xyz[conns[i,:], :]) for i in axes(conns,1)]
    dys  = [p[3] for p in ps]; tbs = [p[4] for p in ps]; tts = [p[5] for p in ps]
    resid = [p[3] - 2*0.5*(p[4]+p[5]) for p in ps]       # dy - (tau_b + tau_t)
    @printf("%-26s dy in [%+.4f,%+.4f]  tau_b in [%+.4f,%+.4f]  tau_t in [%+.4f,%+.4f]\n",
            tag, minimum(dys), maximum(dys), minimum(tbs), maximum(tbs),
            minimum(tts), maximum(tts))
    @printf("%-26s  |dy - (tau_b+tau_t)| max = %.5f    errore^2 = %.6e\n",
            "", maximum(abs.(resid)), interp_error2(fens, fes))
end

L, H, n, m = 2.0, 1.0, 4, 2          # square elements: hx = hy = 0.5

println("="^92)
println("elementi quadrati; scansione fine dell'offset tangenziale per ogni twist")
println("="^92)
for alpha in [0.01, 0.02, 0.03, 0.04]
    fens0, fes0 = build(n, m, L, H, alpha, 0.0)
    conns0 = connasarray(fes0)
    ps0 = [element_params(fens0.xyz[conns0[i,:], :]) for i in axes(conns0,1)]
    dy0 = sum(p[3] for p in ps0) / length(ps0)
    base = interp_error2(fens0, fes0)

    best = (Inf, 0.0)
    for tau in range(0.0, 0.05; length = 251)
        e2 = interp_error2(build(n, m, L, H, alpha, tau)...)
        e2 < best[1] && (best = (e2, tau))
    end
    fensb, fesb = build(n, m, L, H, alpha, best[2])
    connsb = connasarray(fesb)
    psb = [element_params(fensb.xyz[connsb[i,:], :]) for i in axes(connsb,1)]
    tbar = sum(p[4] + p[5] for p in psb) / length(psb)
    @printf("\n  alpha=%.3f  dy medio=%+.5f   tau ottimo (applicato)=%.5f\n",
            alpha, dy0, best[2])
    @printf("     a quel tau:  (tau_b+tau_t) medio = %+.5f   contro dy = %+.5f   rapporto = %.3f\n", tbar, dy0, tbar/dy0)
    @printf("     errore^2:  %.6e -> %.6e      riduzione %.1f%%\n",
            base, best[1], 100*(1 - best[1]/base))
end
