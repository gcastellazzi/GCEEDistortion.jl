# Direct check of the interference prediction on a single Q8 element, with the
# nodes placed exactly as the symbolic map prescribes.  This is what the theory
# is about: the channel is a per-element quantity.
#
#   x = h/2 (xi  + tau_b N5 + tau_t N7)
#   y = h/2 (eta + dy xi eta)
#
# Prediction (serendipity space, H1 seminorm, u = x^2 y):
#   tau_b = tau_t = tau :  G = 3 h^6 (dy - 2 tau)^2 / 140      <- exact zero
#   tau_b = tau, tau_t = 0 : G = h^6 (135 dy^2 - 270 dy tau + 238 tau^2)/6300

using FinEtools, LinearAlgebra, Printf

exact_u(x, y)  = x^2 * y
exact_gu(x, y) = [2x*y, x^2]

function element_nodes(h, dy, taub, taut)
    N5(xi, eta) = 0.5 * (1 - xi^2) * (1 - eta)
    N7(xi, eta) = 0.5 * (1 - xi^2) * (1 + eta)
    ref = [(-1.0,-1.0), (1.0,-1.0), (1.0,1.0), (-1.0,1.0),
           (0.0,-1.0), (1.0,0.0), (0.0,1.0), (-1.0,0.0)]
    xy = zeros(8, 2)
    for (a, (xi, eta)) in enumerate(ref)
        xy[a, 1] = h/2 * (xi + taub*N5(xi,eta) + taut*N7(xi,eta))
        xy[a, 2] = h/2 * (eta + dy*xi*eta)
    end
    return xy
end

function interp_error2(xy)
    fens = FENodeSet(xy)
    fes = FESetQ8(reshape(collect(1:8), 1, 8))
    idom = IntegDomain(fes, GaussRule(2, 6))
    npts, Ns, gradNparams, w, pc = integrationdata(idom)
    ue = [exact_u(xy[a,1], xy[a,2]) for a in 1:8]
    acc = 0.0
    for j in 1:npts
        J = transpose(xy) * gradNparams[j]
        Jac = det(J)
        gradN = gradNparams[j] / J
        xq = transpose(xy) * Ns[j]
        g = transpose(gradN) * ue
        e = exact_gu(xq[1], xq[2]) - vec(g)
        acc += dot(e, e) * Jac * w[j]
    end
    return acc
end

h = 1.0
pred_sym(dy, tau)  = 3*h^6*(dy - 2tau)^2 / 140
pred_asym(dy, tau) = h^6*(135dy^2 - 270dy*tau + 238tau^2) / 6300

println("="^76)
println("modo tangenziale SIMMETRICO  tau_b = tau_t = tau ;  previsto zero a dy = 2 tau")
println("="^76)
@printf("%8s %8s %16s %16s %10s\n", "dy", "tau", "misurato", "previsto", "rapporto")
for (dy, tau) in [(0.3,0.0), (0.0,0.15), (0.3,0.15), (0.3,0.05), (0.2,0.1), (0.4,0.2)]
    m = interp_error2(element_nodes(h, dy, tau, tau))
    p = pred_sym(dy, tau)
    @printf("%8.2f %8.2f %16.8e %16.8e %10s\n", dy, tau, m, p,
            p > 1e-14 ? @sprintf("%.4f", m/p) : "-")
end

println()
println("="^76)
println("modo ASIMMETRICO  tau_b = tau, tau_t = 0 ;  nessuno zero reale previsto")
println("="^76)
@printf("%8s %8s %16s %16s %10s\n", "dy", "tau", "misurato", "previsto", "rapporto")
for (dy, tau) in [(0.3,0.0), (0.0,0.3), (0.3,0.3), (0.3,0.15)]
    m = interp_error2(element_nodes(h, dy, tau, 0.0))
    p = pred_asym(dy, tau)
    @printf("%8.2f %8.2f %16.8e %16.8e %10.4f\n", dy, tau, m, p, m/p)
end
