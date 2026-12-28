"""Reproduce the known-solution Poisson tests and single-cell 3D test."""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy
import sympy
import matplotlib
from gceealgebra.numerical import (structured_mesh, solve_poisson, reference,
                                  geometry, monomials)


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def spatial_channels(order=10):
    """A single xyz family: x=(xi+a xi eta zeta)/2, y=eta/2, z=zeta/2."""
    rows=[]
    for name in ('H8','H20','H27'):
        ref=reference(name)
        for a in (.0,.025,.05,.1,.2,.3):
            coords=ref.nodes.copy()/2
            coords[:,0] += a*np.prod(ref.nodes,axis=1)/2
            _,B,xq,w,det=geometry(ref,coords,order)
            exps=[(2,0,0),(0,2,0),(0,0,2),(1,1,0),(0,1,1),(1,0,1)]
            mv,dm=monomials(coords,exps)[0],monomials(xq,exps)[1]
            R=dm-np.einsum('qad,ak->qkd',B,mv)
            G=np.einsum('q,qid,qjd->ij',w,R,R)
            rows.append(dict(space=name,a=a,G_x2=G[0,0],G_y2=G[1,1],
                             G_z2=G[2,2],G_xy=G[3,3],G_yz=G[4,4],G_zx=G[5,5],
                             det_min=float(det.min())))
    return rows


def mesh_tikz(mesh):
    lines=[r'\begin{tikzpicture}[scale=4.6, every node/.style={font=\scriptsize}]']
    for name,conn in mesh.elements:
        ref=reference(name); pts=mesh.points[conn]
        corners=[next(i for i,p in enumerate(ref.nodes) if np.all(p==c))
                 for c in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        path=' -- '.join(f'({pts[i,0]:.7f},{pts[i,1]:.7f})' for i in corners)
        lines.append(r'\draw[blue!55!black,thin] '+path+' -- cycle;')
        for i,p in enumerate(ref.nodes):
            if 0 in p:
                x,y=pts[i]
                lines.append(r'\fill[red!75!black] '+f'({x-.005:.7f},{y-.005:.7f}) rectangle ({x+.005:.7f},{y+.005:.7f});')
    lines.append(r'\end{tikzpicture}')
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    parser.add_argument('--paper',type=Path)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for kind,ns,amp in [(k,(4,8,16),.2) for k in ('Q4','opposite','adjacent','mixed','S8')]+[
                        (k,(2,4,8),.12) for k in ('H8','H20','H27')]:
        for distortion in (0.,amp):
            for n in ns:
                mesh=structured_mesh(n,kind,distortion)
                summary,local,_=solve_poisson(mesh)
                rows.append(summary)
                write_csv(args.output/f'local_{kind}_{distortion:g}_{n}.csv',local)
                print(f'{kind:9s} a={distortion:.2f} n={n:2d} E_I={summary["E_I"]:.6g} '
                      f'E_h={summary["E_h"]:.6g} eta/E_I={summary["I_I"]:.6f} '
                      f'eta/E_h={summary["I_h"]:.6f}',flush=True)
    write_csv(args.output/'manufactured.csv',rows)
    channels=spatial_channels(); write_csv(args.output/'spatial_channels.csv',channels)
    checks=[]
    for kind,amp in [('mixed',.2),('opposite',.2),('adjacent',.2),('H8',.12),('H20',.12),('H27',.12)]:
        mesh=structured_mesh(4,kind,amp)
        a,_,_=solve_poisson(mesh,7); b,_,_=solve_poisson(mesh,9)
        checks.append(dict(space=kind,max_relative_change=max(abs(a[k]/b[k]-1) for k in ('E_I','E_h','eta'))))
    write_csv(args.output/'quadrature_check.csv',checks)
    metadata=dict(seed=17,quadrature=7,check_quadrature=9,python=sys.version,
                  numpy=np.__version__, scipy=scipy.__version__, sympy=sympy.__version__,
                  matplotlib=matplotlib.__version__, spaces_2d=['Q4','opposite','adjacent','mixed','S8'],
                  spaces_3d=['H8','H20','H27'],note='Exact Taylor derivatives; nodal exact Dirichlet data.')
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if args.paper:
        dest=args.paper/'generated'; dest.mkdir(exist_ok=True)
        labels={'opposite':r'T6$_{SN}$','adjacent':r'T6$_{\rm adj}$','mixed':r'Q4--T5--Q8','S8':'Q8'}
        for dim in (2,3):
            table=[r'\begin{tabular}{llrrrrr}',r'\toprule',
                   r'space & mesh & $n$ & $E_I$ & $E_h$ & $\vartheta_3/E_I$ & $\vartheta_3/E_h$\\',r'\midrule']
            for row in rows:
                if row['dim'] != dim or (dim==2 and row['space']=='Q4'): continue
                table.append(f'{labels.get(row["space"],row["space"])} & '+('regular' if row['amplitude']==0 else 'distorted')+
                             f' & {row["n"]} & {row["E_I"]:.3e} & {row["E_h"]:.3e} & {row["I_I"]:.4f} & {row["I_h"]:.4f}'+r'\\')
            table += [r'\bottomrule',r'\end{tabular}']
            (dest/f'table_{dim}d.tex').write_text('\n'.join(table)+'\n')
        for distortion in (0.,.2):
            (dest/('mesh_regular.tex' if distortion==0 else 'mesh_distorted.tex')).write_text(mesh_tikz(structured_mesh(4,'mixed',distortion)))
        # Space-separated data for pgfplots, with labels requiring no CSV filtering.
        for rowdim,ns in [(2,(4,8,16)),(3,(2,4,8))]:
            cases=[r for r in rows if r['dim']==rowdim and r['amplitude']>0]
            kinds=list(dict.fromkeys(r['space'] for r in cases))
            data=['n '+' '.join(f'{k}_{metric}' for k in kinds for metric in ('EI','Eh','eff'))]
            for n in ns:
                data.append(str(n)+' '+' '.join(f'{next(r for r in cases if r["n"]==n and r["space"]==k)[key]:.12g}' for k in kinds for key in ('E_I','E_h','I_I')))
            (dest/f'convergence_{rowdim}d.dat').write_text('\n'.join(data)+'\n')
        write_csv(dest/'spatial_channels.csv',channels)
        data=['a H8 H20 H27']
        for a in (.025,.05,.1,.2,.3):
            data.append(str(a)+' '+' '.join(f'{next(r for r in channels if r["space"]==k and r["a"]==a)["G_x2"]:.12g}' for k in ('H8','H20','H27')))
        (dest/'spatial_channels.dat').write_text('\n'.join(data)+'\n')

if __name__=='__main__':
    main()
