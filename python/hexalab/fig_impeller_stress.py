"""Figure 4, panel c, of the article, and the field behind the impeller example (tangential Kelvin force, rim
source, original mesh). (a) von Mises stress of the exact field on the surface;
(b) translucent view with the top-1% cells by Gram indicator density and by
1 - q_SJ. Needs impeller_cells.npz from run_impeller.py for theta."""
import sys,os,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from hexio import read, corner_sj
from fields import kelvin_series, value_grad
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.colors as mcol
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.transforms import Bbox
from collections import defaultdict
plt.rcParams.update({'font.family':'serif','font.serif':['Latin Modern Roman','DejaVu Serif'],'mathtext.fontset':'cm','font.size':8})
ROOT=os.environ.get('HEXALAB','hexalab')+'/datasets/2026 - HexOpt - Efficient and Robust Hexahedral Mesh Optimization/'
CELLS=os.environ.get('IMPELLER_CELLS','impeller_cells.npz')
V,H=read(ROOT+'impeller.vtk')
F=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
own=defaultdict(list)
for e,h in enumerate(H):
    for f in F:
        q=tuple(h[list(f)]); own[tuple(sorted(q))].append((e,q))
bf=[v[0] for v in own.values() if len(v)==1]; bcell=np.array([e for e,_ in bf]); bq=np.array([q for _,q in bf])
blue=np.array([0x1C,0x5C,0x8C])/255; red=np.array([0xA8,0x37,0x2C])/255; purple=np.array([0x6A,0x4A,0x8C])/255
EL,AZ=18,70; el,az=np.radians(EL),np.radians(AZ)
light=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])+np.array([0.3,-0.3,0.6]); light/=np.linalg.norm(light)
rad=np.hypot(V[:,1],V[:,2]); i=np.argmax(rad); p_rim=V[i]; er=np.array([0,p_rim[1],p_rim[2]])/rad[i]; x_rim=p_rim+0.4*er
et=np.cross([1.,0,0],er)
mu,lam=1/(2*1.3),0.3/(1.3*0.4)
_,g=value_grad(lambda A,X: kelvin_series(A,X,x_rim,1e-2*et),V[H].mean(1))
e=0.5*(g+np.swapaxes(g,-1,-2)); s=2*mu*e+lam*np.trace(e,axis1=-2,axis2=-1)[...,None,None]*np.eye(3)
dv=s-np.trace(s,axis1=-2,axis2=-1)[...,None,None]*np.eye(3)/3; vm=np.sqrt(1.5*np.einsum('...ij,...ij',dv,dv))
q=corner_sj(V,H).min(1)
Z=np.load(CELLS); th=Z['orig_rim_tangential_theta']/Z['orig_rim_tangential_vol']
k=int(round(0.01*len(H))); T=set(np.argsort(-th)[:k]); W=set(np.argsort(q)[:k])
def shade(P,rgb):
    n=np.cross(P[:,2]-P[:,0],P[:,3]-P[:,1]); n/=np.linalg.norm(n,axis=1)[:,None]
    return np.clip(rgb*(0.55+0.45*np.abs(n@light))[:,None],0,1)
def frame(ax):
    ax.plot([V[:,0].min()-0.15,V[:,0].max()+0.15],[0,0],[0,0],ls=(0,(6,2,1,2)),color=blue,lw=0.6,zorder=5)
    ax.plot([p_rim[0],x_rim[0]],[0,x_rim[1]],[0,x_rim[2]],ls=(0,(3,2)),color=blue,lw=0.6,zorder=5)
    ax.scatter(*x_rim,facecolor=blue,edgecolor=blue,s=22,depthshade=False,zorder=10)
    ax.text(*(x_rim+np.array([0,0.06,-0.08])),'rim source',color=blue,fontsize=7,zorder=11)
    ax.set_xlim(-1.0,1.0); ax.set_ylim(-1.2,1.3); ax.set_zlim(-1.15,1.15)
    ax.set_box_aspect((2.0,2.5,2.3)); ax.view_init(elev=EL,azim=AZ); ax.set_axis_off()
def save(fig,fname):
    fig.canvas.draw(); img=np.asarray(fig.canvas.buffer_rgba())[...,:3]
    ys,xs=np.where(img.min(-1)<245); h,w=img.shape[:2]; dpi=fig.dpi; pad=4
    bb=Bbox([[max(xs.min()-pad,0)/dpi,(h-min(ys.max()+pad,h))/dpi],[min(xs.max()+pad,w)/dpi,(h-max(ys.min()-pad,0))/dpi]])
    fig.savefig(fname,dpi=300,bbox_inches=bb); fig.savefig(fname.replace('.pdf','.png'),dpi=150,bbox_inches=bb); plt.close(fig)
# (a) von Mises on the surface
fig=plt.figure(figsize=(3.6,3.4)); ax=fig.add_axes([-0.12,-0.12,1.24,1.24],projection='3d',computed_zorder=False)
cm=plt.get_cmap('viridis'); r=vm/vm.max(); nv=mcol.LogNorm(0.03,1.0)
P=V[bq]; ax.add_collection3d(Poly3DCollection(P,facecolors=shade(P,cm(nv(np.clip(r[bcell],0.03,1)))[:,:3]),edgecolors=(0,0,0,0.12),linewidths=0.06,zorder=1))
frame(ax)
ca=fig.add_axes([0.80,0.70,0.03,0.22]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=nv,cmap=cm),cax=ca)
cb.set_label(r'$\sigma_{\rm VM}/\sigma_{\rm VM}^{\max}$',fontsize=7); cb.ax.tick_params(labelsize=6)
cb.ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); cb.set_ticks([0.03,0.1,0.3,1]); cb.set_ticklabels(['0.03','0.1','0.3','1'])
save(fig,'impeller_stress.pdf')
# (b) x-ray: top-1% by Gram indicator density (blue), worst-1% q_SJ (red), both (purple)
fig=plt.figure(figsize=(3.6,3.4)); ax=fig.add_axes([-0.12,-0.12,1.24,1.24],projection='3d',computed_zorder=False)
ax.add_collection3d(Poly3DCollection(P,facecolors=(0.55,0.55,0.55,0.035),edgecolors=(0,0,0,0.035),linewidths=0.08,zorder=1))
cells=sorted(T|W); col=np.array([purple if c in T and c in W else (blue if c in T else red) for c in cells])
Q=np.array([V[H[c][list(f)]] for c in cells for f in F]); C=np.repeat(col,6,axis=0)
ax.add_collection3d(Poly3DCollection(Q,facecolors=shade(Q,C),edgecolors=(0,0,0,0.5),linewidths=0.15,zorder=3))
frame(ax)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=blue,label=r'top 1\% by $\vartheta_{3,K}^2/|K|$'.replace('\\%','%')),Patch(color=red,label=r'worst 1\% by $q_{SJ}$'.replace('\\%','%')),Patch(color=purple,label='both')],
           loc='upper right',bbox_to_anchor=(0.98,0.97),frameon=False,fontsize=6.5)
save(fig,'impeller_errorcells.pdf')
imax=np.argmax(vm)
print('cells',k,'overlap',len(T&W),'max-stress cell q_SJ',round(q[imax],3),'in T',imax in T,'in W',imax in W,'vm min/max',vm.min(),vm.max())
