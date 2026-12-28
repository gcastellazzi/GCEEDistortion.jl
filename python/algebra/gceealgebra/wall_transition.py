"""Straight-edged, extruded 2:1 h-transition elements for a perforated wall.

Piecewise bilinear traces exactly match two fine faces. These are not the
polynomial edge bubbles used for p-transitions elsewhere in this repository.
"""
from functools import lru_cache
from itertools import product
import numpy as np
from .numerical import Mesh


class WallReference:
    def __init__(self, edges):
        self.edges=edges
        self.name='WT_'+edges
        self.planar=[(-1,-1),(1,-1),(1,1),(-1,1)]
        self.planar += [(0,-1 if e=='S' else 1) for e in edges]
        self.nodes=np.array([(x,y,z) for x,y in self.planar for z in (-1,1)],float)

    def evaluate(self, points):
        p=np.atleast_2d(points);x,y,z=p.T
        m=len(self.planar);N=np.zeros((len(p),m));D=np.zeros((len(p),m,2))
        for a,(sx,sy) in enumerate(self.planar[:4]):
            N[:,a]=(1+sx*x)*(1+sy*y)/4
            D[:,a,0]=sx*(1+sy*y)/4;D[:,a,1]=sy*(1+sx*x)/4
        for a,edge in enumerate(self.edges,4):
            sy=-1 if edge=='S' else 1
            h=1-np.abs(x);dh=-np.sign(x)
            N[:,a]=h*(1+sy*y)/2
            D[:,a,0]=dh*(1+sy*y)/2;D[:,a,1]=sy*h/2
            ends=(0,1) if edge=='S' else (2,3)
            for j in ends:N[:,j]-=N[:,a]/2;D[:,j]-=D[:,a]/2
        V=np.zeros((len(p),2*m));G=np.zeros((len(p),2*m,3))
        for k,sz in enumerate((-1,1)):
            V[:,k::2]=N*(1+sz*z[:,None])/2
            G[:,k::2,:2]=D*(1+sz*z[:,None,None])/2
            G[:,k::2,2]=N*sz/2
        return V,G

    @lru_cache(None)
    def quadrature(self, order):
        p,w=np.polynomial.legendre.leggauss(order)
        # Integrate on both sides of the derivative jump at xi=0.
        px=np.r_[(p-1)/2,(p+1)/2] if self.edges else p
        wx=np.r_[w/2,w/2] if self.edges else w
        ids=np.array(list(product(range(len(px)),range(order),range(order))))
        return np.column_stack((px[ids[:,0]],p[ids[:,1]],p[ids[:,2]])),wx[ids[:,0]]*w[ids[:,1]]*w[ids[:,2]]


@lru_cache(None)
def wall_reference(edges):
    if edges not in ('','S','N','SN'):raise ValueError(edges)
    return WallReference(edges)


def wall_map(points, distortion=0., opening_skew=.3):
    p=np.array(points,float,copy=True);x,y=p[:,:2].T
    phi=np.minimum(np.minimum(x,4-x),1)
    psi=np.maximum(0,np.minimum(np.minimum(y-1,3-y),1))
    hx=np.maximum(0,1-np.abs(x-.5)/.5)
    hy=np.maximum(0,1-np.abs(y-1)/.5)
    p[:,0]+=opening_skew*phi*psi + .5*distortion*hx*hy
    return p


def wall_mesh(n=1, distortion=0., kind='transition', opening_skew=.3):
    """4x3x0.3 wall, opening (1,3)x(1,2), fixed skewed opening.

    Transition: coarse piers of step 1/(2n), bands of step 1/(4n).
    Fine control: step 1/(4n) throughout. Extrusion has 2n layers.
    Distortion moves the interior vertex (.5,1) rightwards by distortion/2;
    its tensor hat extension preserves every point of the physical boundary.
    Both controls use the same piecewise bilinear map and physical domain.
    """
    if n<1 or int(n)!=n:raise ValueError('n must be a positive integer')
    if not 0<=distortion<1:raise ValueError('Require 0 <= distortion < 1')
    if not 0<=opening_skew<1:raise ValueError('Require 0 <= opening_skew < 1')
    if kind not in ('transition','fine'):raise ValueError(kind)
    bands=[(0,1,4*n),(1,2,2*n if kind=='transition' else 4*n),(2,3,4*n)]
    rects=[]
    for band,(y0,y1,ny) in enumerate(bands):
        ys=np.linspace(y0,y1,ny+1)
        ranges=[(0,1),(3,4)] if band==1 else [(0,4)]
        step=1/(2*n) if band==1 and kind=='transition' else 1/(4*n)
        for xa,xb in ranges:
            xs=np.linspace(xa,xb,round((xb-xa)/step)+1)
            for i,j in product(range(len(xs)-1),range(ny)):
                edges=''
                if band==1 and kind=='transition':
                    if j==0:edges+='S'
                    if j==ny-1:edges+='N'
                rects.append((xs[i],xs[i+1],ys[j],ys[j+1],edges))
    points=[];lookup={};elements=[];boundary=[];regions=[]
    zs=np.linspace(0,.3,2*n+1)
    for x0,x1,y0,y1,edges in rects:
        ref=wall_reference(edges)
        for k in range(2*n):
            lo=np.array([x0,y0,zs[k]]);hi=np.array([x1,y1,zs[k+1]])
            xyz=lo+(ref.nodes+1)*(hi-lo)/2;conn=[]
            for p in xyz:
                key=tuple(np.round(p,12))
                if key not in lookup:
                    lookup[key]=len(points);points.append(p)
                    x,y,z=p
                    outer=np.isclose(x,0) or np.isclose(x,4) or np.isclose(y,0) or np.isclose(y,3)
                    hole=((np.isclose(x,1) or np.isclose(x,3)) and 1-1e-10<=y<=2+1e-10) or ((np.isclose(y,1) or np.isclose(y,2)) and 1-1e-10<=x<=3+1e-10)
                    boundary.append(outer or hole or np.isclose(z,0) or np.isclose(z,.3))
                conn.append(lookup[key])
            elements.append((ref.name,np.array(conn)))
            regions.append('transition' if edges else ('pier' if y0>=1 and y1<=2 else 'band'))
    logical=np.array(points);physical=wall_map(logical,distortion,opening_skew)
    mesh=Mesh(physical,elements,np.array(boundary),n,3,'wall_'+kind,distortion,min(1-distortion,1-opening_skew))
    mesh.logical_points=logical;mesh.regions=regions;mesh.opening_skew=opening_skew
    return mesh
