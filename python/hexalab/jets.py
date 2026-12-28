"""Truncated multivariate Taylor series in 3 variables (batched), for exact
Taylor coefficients D^a u / a! of the analytic fields."""
import numpy as np
from math import comb
def exps_upto(D):
    out=[]
    for d in range(D+1):
        out+= [(i,j,d-i-j) for i in range(d,-1,-1) for j in range(d-i,-1,-1)]
    return out
class Algebra:
    def __init__(s,D):
        s.D=D; s.E=exps_upto(D); s.idx={e:k for k,e in enumerate(s.E)}; s.M=len(s.E)
        a,b,c=[],[],[]
        for i,e in enumerate(s.E):
            for j,f in enumerate(s.E):
                g=(e[0]+f[0],e[1]+f[1],e[2]+f[2])
                if sum(g)<=s.D: a.append(i);b.append(j);c.append(s.idx[g])
        s.pa,s.pb,s.pc=map(np.array,(a,b,c))
    def const(s,v):
        v=np.asarray(v,float); z=np.zeros(v.shape+(s.M,)); z[...,0]=v; return J(s,z)
    def var(s,x0,d):
        z=np.zeros(np.shape(x0)+(s.M,)); z[...,0]=x0; e=[0,0,0]; e[d]=1
        if s.D>=1: z[...,s.idx[tuple(e)]]=1.0
        return J(s,z)
class J:
    def __init__(s,A,c): s.A=A; s.c=c
    def __add__(s,o): return J(s.A,s.c+(o.c if isinstance(o,J) else _c(s,o)))
    __radd__=__add__
    def __sub__(s,o): return J(s.A,s.c-(o.c if isinstance(o,J) else _c(s,o)))
    def __rsub__(s,o): return J(s.A,_c(s,o)-s.c)
    def __neg__(s): return J(s.A,-s.c)
    def __mul__(s,o):
        if not isinstance(o,J): return J(s.A,s.c*np.asarray(o)[...,None])
        A=s.A; out=np.zeros(np.broadcast_shapes(s.c.shape,o.c.shape))
        np.add.at(out.T, A.pc, (s.c[...,A.pa]*o.c[...,A.pb]).T) if False else None
        prod=s.c[...,A.pa]*o.c[...,A.pb]
        for k in range(A.M):
            m=A.pc==k
            out[...,k]=prod[...,m].sum(-1)
        return J(A,out)
    __rmul__=__mul__
    def pow(s,p):
        """(a+h)^p = a^p sum_k binom(p,k) (h/a)^k, h nilpotent of order D+1."""
        a=s.c[...,0]; h=J(s.A,s.c.copy()); h.c[...,0]=0
        q=h*(1.0/a); term=s.A.const(np.ones_like(a)); acc=s.A.const(np.ones_like(a)); coef=1.0
        for k in range(1,s.A.D+1):
            coef*= (p-k+1)/k; term=term*q; acc=acc+term*coef
        return acc*(a**p)
def _c(s,v):
    z=np.zeros(s.c.shape); z[...,0]=v; return z
