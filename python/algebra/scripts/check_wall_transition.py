"""Reproduce the wall tolerance bracket and extreme-distortion quadrature checks."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_wall_transition import experiment,metrics
from gceealgebra.wall_transition import wall_mesh
root=ROOT/'results'
base,_,=experiment(1,0,'transition','wall_x')
lo,hi=.5,.7;records=[]
for k in range(8):
 d=(lo+hi)/2;r,_=experiment(1,d,'transition','wall_x')
 A=r['patch_Eh']/base['patch_Eh'];records.append(dict(delta=d,patch_amplification=A))
 if A<=1.2:lo=d
 else:hi=d
print('Threshold bracket',lo,hi,flush=True)
qq,spectral=metrics(wall_mesh(1,lo))
(root/'wall_threshold.json').write_text(json.dumps(dict(criterion='20% increase in patch FEM energy error; n=1; wall_x; transition',bracket=[lo,hi],evaluations=records,q_SJ_at_lower=min(q['q_SJ'] for q in qq),q_ICN_at_lower=min(q['q_ICN'] for q in qq),worst_quadratic_at_lower=spectral),indent=2)+'\n')
checks=[]
for n,kind in [(1,'transition'),(1,'fine'),(2,'transition')]:
 a,_=experiment(n,.98,kind,'wall_x',10)
 b,_=experiment(n,.98,kind,'wall_x',16)
 keys=('E_I','E_h','eta','patch_EI','patch_Eh')
 check=dict(n=n,mesh=kind,distortion=.98,relative_changes={key:abs(a[key]/b[key]-1) for key in keys})
 checks.append(check);print(check,flush=True)
 (root/'wall_quadrature.json').write_text(json.dumps(checks,indent=2)+'\n')

# Independent exact integrals over the fixed physical domain.
import math
rows=json.loads((root/'wall_transition.json').read_text())
mu=1/2.6
exact={'wall_x':math.sqrt(4*mu*16.222/1e6),'wall_y':math.sqrt(4*mu*9.4/1e6)}
assert max(abs(r['norm_exact']/exact[r['field']]-1) for r in rows)<1e-12

from gceealgebra.numerical import reference
from gceealgebra.quality import sampled_quality
mesh=wall_mesh(1,.98);sampling=[]
for count in (5,9):
 q=[sampled_quality(reference(name),mesh.points[conn],count) for name,conn in mesh.elements]
 sampling.append(dict(samples=count,q_SJ=min(a['q_SJ'] for a in q),q_ICN=min(a['q_ICN'] for a in q)))
(root/'wall_sampling.json').write_text(json.dumps(sampling,indent=2)+'\n')
