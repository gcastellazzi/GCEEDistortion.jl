import numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
exec(open('run_local.py').read().split('res=[]')[0])
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':9,'pdf.fonttype':42})
E2=None
out=[]
def sel(m,u,B):
    gains=channel_gains(m,fd_hess(u))
    return select_obstruction(m,B,gains),select_no_transition(m,B,gains)
def tcells(m,eq):
    E=edges_along(m); return np.array([any(0<eq[E[c][d]].sum()<len(E[c][d]) for d in range(2)) for c in range(len(m.C))])
def draw(ax,m,eq,title,grid_lw=0.15):
    tc=tcells(m,eq)
    ax.add_collection(PolyCollection([m.V[m.C[c]] for c in np.flatnonzero(tc)],facecolors='#F2D9A0',edgecolors='none'))
    ax.add_collection(LineCollection([m.V[[a,b]] for e,(a,b) in enumerate(m.edges) if not eq[e]],colors='0.85',linewidths=grid_lw,rasterized=True))
    ax.add_collection(LineCollection([m.V[[a,b]] for e,(a,b) in enumerate(m.edges) if eq[e]],colors='#A8372C',linewidths=0.8))
    ax.set_aspect('equal'); ax.autoscale(); ax.axis('off'); ax.set_title(title,fontsize=8.5,pad=2)
fig=plt.figure(figsize=(7.2,4.6))
gs=fig.add_gridspec(3,2,height_ratios=[2.3,0.55,0.55],hspace=0.35,wspace=0.08)
ms,bds=rect(32,32,1.0,1.0); us=lambda X: np.stack([np.exp(-100*((X[:,0]-0.5)**2+(X[:,1]-0.5)**2)),0*X[:,0]],1)
a,b=sel(ms,us,211)
draw(fig.add_subplot(gs[0,0]),ms,a,'(a) square, 211 edges, with transition cells',0.25)
draw(fig.add_subplot(gs[0,1]),ms,b,'(b) square, 211 edges, without',0.25)
mt,bdt=rect(320,32,10.0,1.0); ut=lambda X: np.stack([np.exp(-100*((X[:,0]-5)**2+(X[:,1]-0.5)**2)),0*X[:,0]],1)
a,b=sel(mt,ut,800)
draw(fig.add_subplot(gs[1,:]),mt,a,'(c) strip $[0,10]\\times[0,1]$, 800 edges, with transition cells',0.08)
draw(fig.add_subplot(gs[2,:]),mt,b,'(d) strip, 800 edges, without transition cells',0.08)
import os,sys; fig.savefig(os.path.join(sys.argv[1] if len(sys.argv)>1 else '.','locality.pdf'),dpi=300)
