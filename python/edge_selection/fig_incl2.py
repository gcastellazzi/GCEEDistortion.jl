import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from incl import *; from design import *
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':9,'pdf.fonttype':42})
n=16; V,C,mat,flag=mesh_inclusion(n); m=Mesh(V,C); Ecell=np.where(mat==1,10.0,1.0)
u_dir,eps=far_field(); dn=lambda W: np.flatnonzero(np.max(np.abs(W),1)>1-1e-9)
ref=Reference(m,Ecell,u_dir,dn,sref=4)
P=ref.P; f=ref.fine; Uv=ref.U.reshape(-1,2)
# stress at fine cell centres
N,dN=shapes(2,np.zeros((1,2))); Pc=f.V[f.C]
J=np.einsum('cad,ak->cdk',Pc,dN[0,:4,:]); Ji=np.linalg.inv(J)
G=np.einsum('bk,ckd->cbd',dN[0],Ji)
node=P.cb; Ue=np.where((node>=0)[...,None],Uv[np.maximum(node,0)],0.0)
gr=np.einsum('cbd,cbi->cid',G,Ue); e=0.5*(gr+gr.transpose(0,2,1))
mu=P.mu_c[:,None,None]; lam=P.lam_c[:,None]
sig=2*mu*e+(lam*np.trace(e,axis1=1,axis2=2)[:,None])[:,:,None]*np.eye(2)
nu=0.3; szz=nu*(sig[:,0,0]+sig[:,1,1])
vm=np.sqrt(0.5*((sig[:,0,0]-sig[:,1,1])**2+(sig[:,1,1]-szz)**2+(szz-sig[:,0,0])**2)+3*sig[:,0,1]**2)
w,vec=np.linalg.eigh(sig); vmax=vec[:,:,1]
gains=np.load('incl_gains.npy'); B=int(round(0.2*m.ne))
eqo=select_obstruction(m,B,gains); eqn=select_no_transition(m,B,gains)
X,T,h,vol=cell_frames(m); E=edges_along(m)
def tcells(eq): return np.array([any(0<eq[E[c][d]].sum()<len(E[c][d]) for d in range(2)) for c in range(len(C))])
fig,axs=plt.subplots(2,2,figsize=(6.4,6.2)); axs=axs.ravel(); lim=0.75
ell=np.linspace(0,2*np.pi,200)
# (a) stress
ax=axs[0]
pc=PolyCollection(f.V[f.C],array=vm/1e-3,cmap='magma',edgecolors='none'); ax.add_collection(pc)
cen=Pc.mean(1); sel=(np.abs(cen)<lim).all(1)
coarse_c=X; # principal directions on coarse cell centres: average fine
par=ref.parent; vdir=np.zeros((len(C),2)); 
for c in range(len(C)):
    s_=sig[par==c].mean(0); ww,vv=np.linalg.eigh(s_); vdir[c]=vv[:,1]
segs=[[X[c]-0.4*np.sqrt(vol[c])*vdir[c],X[c]+0.4*np.sqrt(vol[c])*vdir[c]] for c in range(len(C)) if (np.abs(X[c])<lim).all() and mat[c]==0]
ax.add_collection(LineCollection(segs,colors='w',linewidths=0.5))
cax=ax.inset_axes([0.08,0.12,0.5,0.035]); cb=fig.colorbar(pc,cax=cax,orientation='horizontal'); cb.set_label(r'$\sigma_{\rm vM}/\sigma$',fontsize=7,color='w',labelpad=1); cb.ax.tick_params(labelsize=6,colors='w')
a=np.deg2rad(30); d=np.array([np.cos(a),np.sin(a)])
for sgn in (1,-1):
    base=sgn*np.array([0.5,0.29]); ax.annotate('',xy=base+sgn*0.2*d,xytext=base,arrowprops=dict(arrowstyle='-|>',color='#4FC3F7',lw=1.6,mutation_scale=10))
ax.text(0.38,0.5,r'$\sigma$ at $30^\circ$',fontsize=8,color='#4FC3F7')
ax.set_title('(a) von Mises stress, max principal direction',fontsize=8.5,pad=3)
# (b) dominant direction
ax=axs[1]; dens=gains.max(1)/vol; dmax=gains.argmax(1)
segs=[[X[c]-0.35*np.sqrt(vol[c])*T[c,:,dmax[c]],X[c]+0.35*np.sqrt(vol[c])*T[c,:,dmax[c]]] for c in range(len(C))]
ax.add_collection(LineCollection([V[[a_,b_]] for a_,b_ in m.edges],colors='0.85',linewidths=0.3))
ax.add_collection(LineCollection(segs,array=np.log10(dens),cmap='viridis',linewidths=1.0)); ax.set_title('(b) dominant channel direction',fontsize=8.5,pad=3)
for ax,eq,ttl in ((axs[2],eqo,'(c) directional'),(axs[3],eqn,'(d) without transition cells')):
    tc=tcells(eq)
    ax.add_collection(PolyCollection([V[C[c]] for c in np.flatnonzero(tc)],facecolors='#F2D9A0',edgecolors='none'))
    ax.add_collection(LineCollection([V[[a_,b_]] for e_,(a_,b_) in enumerate(m.edges) if not eq[e_]],colors='0.8',linewidths=0.3))
    ax.add_collection(LineCollection([V[[a_,b_]] for e_,(a_,b_) in enumerate(m.edges) if eq[e_]],colors='#A8372C',linewidths=0.9))
    ax.set_title(ttl,fontsize=8.5,pad=3)
for ax in axs:
    ax.plot(0.4*np.cos(ell),0.1*np.sin(ell),color='k' if ax is not axs[0] else 'w',lw=0.6)
    ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim); ax.set_aspect('equal'); ax.axis('off')
fig.subplots_adjust(left=0.01,right=0.97,top=0.95,bottom=0.01,wspace=0.06,hspace=0.12)
import os,sys; fig.savefig(os.path.join(sys.argv[1] if len(sys.argv)>1 else '.','incl_edges.pdf'),dpi=300)
print('vm range',vm.min()/1e-3,vm.max()/1e-3)
