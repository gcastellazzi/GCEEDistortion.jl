import numpy as np, gzip, re, sys
def _open(f): return gzip.open(f,'rt') if f.endswith('.gz') else open(f)
def read_mesh(f):
    tok=_open(f).read().split()
    i=0; V=H=None
    while i<len(tok):
        t=tok[i]
        if t=='Vertices':
            n=int(tok[i+1]); a=np.array(tok[i+2:i+2+4*n],float).reshape(n,4); V=a[:,:3]; i+=2+4*n
        elif t=='Hexahedra':
            n=int(tok[i+1]); a=np.array(tok[i+2:i+2+9*n],int).reshape(n,9); H=a[:,:8]-1; i+=2+9*n
        else: i+=1
    return V,H
def read_vtk(f):
    tok=_open(f).read().split()
    i=tok.index('POINTS'); n=int(tok[i+1]); V=np.array(tok[i+3:i+3+3*n],float).reshape(n,3)
    j=tok.index('CELLS'); m=int(tok[j+1]); k=j+3; cells=[]
    # legacy format: count followed by ids
    if tok[j+3]=='OFFSETS' or 'OFFSETS' in tok[j:j+5]:
        raise SystemExit('new vtk format')
    for _ in range(m):
        c=int(tok[k]); cells.append(tok[k+1:k+1+c]); k+=1+c
    ct=tok.index('CELL_TYPES'); types=np.array(tok[ct+2:ct+2+m],int)
    H=np.array([c for c,t in zip(cells,types) if t==12],int)
    return V,H
def read(f): return read_mesh(f) if '.mesh' in f else read_vtk(f)
# VTK/MEDIT hex ordering: bottom 0123 ccw, top 4567
CORN=[(0,(1,3,4)),(1,(2,0,5)),(2,(3,1,6)),(3,(0,2,7)),(4,(7,5,0)),(5,(4,6,1)),(6,(5,7,2)),(7,(6,4,3))]
def corner_sj(V,H):
    P=V[H]  # n,8,3
    out=np.empty((len(H),8))
    for c,(a,b,d) in CORN:
        e1=P[:,a]-P[:,c]; e2=P[:,b]-P[:,c]; e3=P[:,d]-P[:,c]
        det=np.einsum('ij,ij->i',np.cross(e1,e2),e3)
        out[:,c]=det/(np.linalg.norm(e1,axis=1)*np.linalg.norm(e2,axis=1)*np.linalg.norm(e3,axis=1))
    return out
