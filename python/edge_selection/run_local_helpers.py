import numpy as np, json
from hier import *; from design import *
def rect(nx,ny,Lx,Ly):
    x=np.linspace(0,Lx,nx+1); y=np.linspace(0,Ly,ny+1); X,Y=np.meshgrid(x,y,indexing='ij'); V=np.stack([X.ravel(),Y.ravel()],1)
    C=np.array([[i*(ny+1)+j,(i+1)*(ny+1)+j,(i+1)*(ny+1)+j+1,i*(ny+1)+j+1] for i in range(nx) for j in range(ny)])
    bd=np.flatnonzero((V[:,0]<1e-12)|(V[:,0]>Lx-1e-12)|(V[:,1]<1e-12)|(V[:,1]>Ly-1e-12))
    return Mesh(V,C),bd
