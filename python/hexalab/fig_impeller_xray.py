"""Figure 4, panels a and b, of the article: translucent views of the impeller (shell at low
opacity, selected cells opaque) and the distribution of the corner scaled Jacobian.
Writes impeller_orig.pdf, impeller_opt.pdf, impeller_delta.pdf, impeller_hist.pdf."""
import sys,os,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from hexio import read, corner_sj
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.colors as mcol
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.transforms import Bbox
from collections import defaultdict
plt.rcParams.update({'font.family':'serif','font.serif':['Latin Modern Roman','DejaVu Serif'],'mathtext.fontset':'cm','font.size':8})
ROOT=os.environ.get('HEXALAB','hexalab')+'/datasets/2026 - HexOpt - Efficient and Robust Hexahedral Mesh Optimization/'
V0,H=read(ROOT+'impeller.vtk'); V1,_=read(ROOT+'impellerOpt.vtk')
F=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
own=defaultdict(list)
for e,h in enumerate(H):
    for f in F:
        q=tuple(h[list(f)]); own[tuple(sorted(q))].append((e,q))
bq=np.array([v[0][1] for v in own.values() if len(v)==1])
blue=np.array([0x1C,0x5C,0x8C])/255
EL,AZ=18,70
el,az=np.radians(EL),np.radians(AZ)
light=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])+np.array([0.3,-0.3,0.6]); light/=np.linalg.norm(light)
rad=np.hypot(V0[:,1],V0[:,2]); i=np.argmax(rad); p_rim=V0[i]; er=np.array([0,p_rim[1],p_rim[2]])/rad[i]
x_rim=p_rim+0.4*er; xmin=V0[:,0].min(); x_axis=np.array([xmin-0.4,0,0])
s0=corner_sj(V0,H).min(1); s1=corner_sj(V1,H).min(1)
def shaded(P,rgb):
    n=np.cross(P[:,2]-P[:,0],P[:,3]-P[:,1]); n/=np.linalg.norm(n,axis=1)[:,None]
    return np.clip(rgb*(0.45+0.55*np.abs(n@light))[:,None],0,1)
def cell_faces(V,cells):
    return np.array([V[H[c][list(f)]] for c in cells for f in F])
def draw(V,cells,colors,fname,legend=None):
    fig=plt.figure(figsize=(3.6,3.4)); ax=fig.add_axes([-0.12,-0.12,1.24,1.24],projection='3d',computed_zorder=False)
    P=V[bq]
    ax.add_collection3d(Poly3DCollection(P,facecolors=(0.55,0.55,0.55,0.035),edgecolors=(0,0,0,0.035),linewidths=0.08,zorder=1))
    if len(cells):
        Q=cell_faces(V,cells); C=np.repeat(colors,6,axis=0)
        ax.add_collection3d(Poly3DCollection(Q,facecolors=shaded(Q,C),edgecolors=(0,0,0,0.5),linewidths=0.15,zorder=3))
    kw=dict(color=blue,lw=0.6,zorder=5)
    ax.plot([xmin-0.55,V0[:,0].max()+0.15],[0,0],[0,0],ls=(0,(6,2,1,2)),**kw)
    ax.plot([p_rim[0],x_rim[0]],[0,x_rim[1]],[0,x_rim[2]],ls=(0,(3,2)),**kw)
    ax.plot([p_rim[0]],[p_rim[1]],[p_rim[2]],marker='o',ms=2.0,color='k',zorder=6)
    ax.scatter(*x_rim,facecolor=blue,edgecolor=blue,s=22,depthshade=False,zorder=10)
    ax.scatter(*x_axis,facecolor='white',edgecolor=blue,s=22,depthshade=False,zorder=10,linewidths=1.0)
    ax.text(*(x_rim+np.array([0,0.06,-0.08])),'rim source',color=blue,fontsize=7,zorder=11)
    ax.text(*(x_axis+np.array([0,0.06,0.08])),'axis source',color=blue,fontsize=7,zorder=11)
    ax.text(V0[:,0].max()+0.18,0,0.03,'$x$',color=blue,fontsize=7,zorder=11)
    ax.set_xlim(-1.0,1.0); ax.set_ylim(-1.2,1.3); ax.set_zlim(-1.15,1.15)
    ax.set_box_aspect((2.0,2.5,2.3)); ax.view_init(elev=EL,azim=AZ); ax.set_axis_off()
    if legend: legend(fig)
    fig.canvas.draw(); img=np.asarray(fig.canvas.buffer_rgba())[...,:3]
    ys,xs=np.where(img.min(-1)<245); h,w=img.shape[:2]; dpi=fig.dpi; pad=4
    bb=Bbox([[max(xs.min()-pad,0)/dpi,(h-min(ys.max()+pad,h))/dpi],[min(xs.max()+pad,w)/dpi,(h-max(ys.min()-pad,0))/dpi]])
    fig.savefig(fname,dpi=300,bbox_inches=bb); fig.savefig(fname.replace('.pdf','.png'),dpi=150,bbox_inches=bb); plt.close(fig)
# (a),(b): cells with q_SJ < 0.5, colored by q_SJ
cmap=plt.get_cmap('YlOrRd_r'); norm=mcol.Normalize(0.15,0.5)
def cbar(fig):
    ca=fig.add_axes([0.80,0.70,0.03,0.22]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=ca)
    cb.set_label('$q_{SJ}$',fontsize=7); cb.ax.tick_params(labelsize=6); cb.set_ticks([0.2,0.3,0.4,0.5])
for V,s,fn in ((V0,s0,'impeller_orig.pdf'),(V1,s1,'impeller_opt.pdf')):
    c=np.flatnonzero(s<0.5); draw(V,c,cmap(norm(s[c]))[:,:3],fn,cbar)
# (c): where HexOpt acted, |Delta q_SJ| > 0.02, on the optimized mesh
d=s1-s0; c=np.flatnonzero(np.abs(d)>0.02)
cm2=plt.get_cmap('RdBu'); n2=mcol.TwoSlopeNorm(0,-0.3,0.3)
def cbar2(fig):
    ca=fig.add_axes([0.80,0.70,0.03,0.22]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=n2,cmap=cm2),cax=ca)
    cb.set_label(r'$\Delta q_{SJ}$',fontsize=7); cb.ax.tick_params(labelsize=6); cb.set_ticks([-0.3,0,0.3])
draw(V1,c,cm2(n2(d[c]))[:,:3],'impeller_delta.pdf',cbar2)
print('cells shown',np.sum(s0<0.5),np.sum(s1<0.5),len(c))

# distribution of the corner scaled Jacobian
red=np.array([0xA8,0x37,0x2C])/255
fig,a3=plt.subplots(figsize=(3.4,2.3)); fig.subplots_adjust(left=0.16,bottom=0.2,right=0.97,top=0.97)
bins=np.linspace(0.15,1.0,35)
a3.hist(s0,bins=bins,histtype='step',color='0.2',lw=1.0,label='original')
a3.hist(s1,bins=bins,histtype='step',color=red,lw=1.0,ls='--',label='HexOpt')
a3.set_yscale('log'); a3.axvline(0.5,color='0.5',lw=0.6,ls=':')
a3.set_xlabel('corner scaled Jacobian $q_{SJ}$'); a3.set_ylabel('cells')
a3.legend(frameon=False,fontsize=7,loc='upper left')
for sp in ('top','right'): a3.spines[sp].set_visible(False)
fig.savefig('impeller_hist.pdf'); fig.savefig('impeller_hist.png',dpi=150)
