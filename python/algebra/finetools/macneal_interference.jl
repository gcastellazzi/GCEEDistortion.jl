# Real finite-element test of the predicted interference between two
# distortion mechanisms, built on FinEtools primitives.
#
# The symbolic analysis says that the hourglass mode and a tangential midside
# offset feed the SAME unabsorbed mode of the serendipity space, so their
# contributions to the x^2 y channel subtract.  On the cancellation locus the
# channel vanishes although neither distortion is zero.
#
# Manufactured Poisson problem with u = x^2 y, which a Q8 element reproduces
# exactly on an affine mesh: the whole error is therefore geometry-induced,
# which is what we want to measure.

using FinEtools
using LinearAlgebra
using SparseArrays
using Printf

exact_u(x, y)  = x^2 * y
exact_gu(x, y) = [2x*y, x^2]
source_f(x, y) = -2y                     # -Laplacian(u)

"""Q8 mesh of `[0,L]x[0,H]`, n by 2 elements, then distorted.

`dy` is the hourglass amplitude applied to the interior (mid-height) vertices,
alternating along x so that the mesh stays conforming; `tau` shifts the
boundary horizontal midside nodes along their own edge, which leaves the edge
geometrically straight and so preserves the domain.
"""
function distorted_mesh(n, L, H, dy, tau)
    fens, fes = Q8block(L, H, n, 2)
    xy = deepcopy(fens.xyz)
    hx, hy = L / n, H / 2
    tol = 1.0e-9
    for k in axes(xy, 1)
        x, y = xy[k, 1], xy[k, 2]
        onvert = abs(y - hy) < tol                      # mid-height line
        isvertex = abs(x / hx - round(x / hx)) < tol
        if onvert && isvertex && x > tol && x < L - tol
            s = iseven(round(Int, x / hx)) ? 1.0 : -1.0
            xy[k, 2] += s * dy * hy / 2
        end
        onbnd = abs(y) < tol || abs(y - H) < tol
        ismid = abs(x / hx - round(x / hx)) > 0.25 && abs(x / hx - round(x / hx)) < 0.75
        if onbnd && ismid
            icell = floor(Int, x / hx)
            s = iseven(icell) ? 1.0 : -1.0
            xy[k, 1] += s * tau * hx / 2
        end
    end
    fens.xyz = xy
    return fens, fes
end

"""Assemble and solve -Laplacian(u) = f with exact Dirichlet data."""
function solve_poisson(fens, fes)
    geom = NodalField(fens.xyz)
    T = NodalField(zeros(count(fens), 1))
    # every boundary node is prescribed from the exact solution
    bfes = meshboundary(fes)
    bnl = connectednodes(bfes)
    setebc!(T, bnl, true, 1, [exact_u(fens.xyz[k, 1], fens.xyz[k, 2]) for k in bnl])
    applyebc!(T)
    numberdofs!(T)

    idom = IntegDomain(fes, GaussRule(2, 4))
    nall = nalldofs(T)
    K = spzeros(nall, nall)
    F = zeros(nall)

    npts, Ns, gradNparams, w, pc = integrationdata(idom)
    conns = connasarray(fes)
    for i in axes(conns, 1)
        c = conns[i, :]
        xe = fens.xyz[c, :]
        nen = length(c)
        Ke = zeros(nen, nen); Fe = zeros(nen)
        for j in 1:npts
            J = transpose(xe) * gradNparams[j]
            Jac = det(J)
            gradN = gradNparams[j] / J
            xq = transpose(xe) * Ns[j]
            Ke .+= (gradN * transpose(gradN)) * (Jac * w[j])
            Fe .+= vec(Ns[j]) * (source_f(xq[1], xq[2]) * Jac * w[j])
        end
        dofs = [T.dofnums[k, 1] for k in c]
        for a in 1:nen, b in 1:nen
            K[dofs[a], dofs[b]] += Ke[a, b]
        end
        for a in 1:nen
            F[dofs[a]] += Fe[a]
        end
    end

    nf = nfreedofs(T)
    fr = 1:nf
    pr = (nf + 1):nall
    up = zeros(length(pr))
    for k in 1:count(fens)
        d = T.dofnums[k, 1]
        d > nf && (up[d - nf] = T.values[k, 1])
    end
    rhs = F[fr] - K[fr, pr] * up
    uf = K[fr, fr] \ rhs
    # scattersysvec! takes the free part only; the prescribed values are
    # already in place from applyebc!
    scattersysvec!(T, uf)
    return T, idom, conns
end

"""H1 seminorm of the error, by quadrature on the same mesh."""
function h1_error(fens, fes, T)
    idom = IntegDomain(fes, GaussRule(2, 5))
    npts, Ns, gradNparams, w, pc = integrationdata(idom)
    conns = connasarray(fes)
    acc = 0.0
    for i in axes(conns, 1)
        c = conns[i, :]
        xe = fens.xyz[c, :]
        ue = [T.values[k, 1] for k in c]
        for j in 1:npts
            J = transpose(xe) * gradNparams[j]
            Jac = det(J)
            gradN = gradNparams[j] / J
            xq = transpose(xe) * Ns[j]
            g = transpose(gradN) * ue
            e = exact_gu(xq[1], xq[2]) - vec(g)
            acc += dot(e, e) * Jac * w[j]
        end
    end
    return sqrt(acc)
end

"""Nodal-interpolation error: this is what the channel analysis predicts.
Since u = x^2 y is a single monomial, u - Pi u is exactly the x^2 y residual,
so the squared error is the sum of the per-element x^2 y channels."""
function interp_error(fens, fes)
    idom = IntegDomain(fes, GaussRule(2, 5))
    npts, Ns, gradNparams, w, pc = integrationdata(idom)
    conns = connasarray(fes)
    acc = 0.0
    for i in axes(conns, 1)
        c = conns[i, :]
        xe = fens.xyz[c, :]
        ue = [exact_u(xe[a, 1], xe[a, 2]) for a in axes(xe, 1)]
        for j in 1:npts
            J = transpose(xe) * gradNparams[j]
            Jac = det(J)
            gradN = gradNparams[j] / J
            xq = transpose(xe) * Ns[j]
            g = transpose(gradN) * ue
            e = exact_gu(xq[1], xq[2]) - vec(g)
            acc += dot(e, e) * Jac * w[j]
        end
    end
    return sqrt(acc)
end

function run(; n = 8, L = 2.0, H = 1.0, d0 = 0.3)
    @printf("%-34s %14s %14s\n", "mesh", "interpolazione", "Galerkin")
    base = nothing
    for (tag, dy, tau) in [("indistorta", 0.0, 0.0),
                           ("solo hourglass  dy=$(d0)", d0, 0.0),
                           ("solo tangenziale tau=$(d0)", 0.0, d0),
                           ("combinata  dy=tau=$(d0)", d0, d0)]
        fens, fes = distorted_mesh(n, L, H, dy, tau)
        T, = solve_poisson(fens, fes)
        e = h1_error(fens, fes, T)
        ei = interp_error(fens, fes)
        @printf("%-34s %14.6e %14.6e\n", tag, ei, e)
    end
end

run()
