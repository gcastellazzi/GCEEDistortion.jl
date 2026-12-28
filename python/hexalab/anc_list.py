import sys,os,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from hexio import read, corner_sj
R=os.environ.get('HEXALAB','hexalab')+'/datasets/'
ANC={'PolyCube 2011':'2011 - All-Hex Mesh Generation via Volumetric PolyCube Deformation/anc101_a1.mesh',
 'l1-PolyCube 2014':'2014 - l1-Based Construction of Polycube Maps from Complex Shapes/anc101/hex.mesh',
 'Octree 2019':'2019 - Feature Preserving Octree-Based Hexahedral Meshing/anc101.mesh',
 'Adaptive grid 2021':'2021 - Generalized Adaptive Refinement for Grid-based Hexahedral Meshing/anc101.mesh',
 'HexOpt input 2026':'2026 - HexOpt - Efficient and Robust Hexahedral Mesh Optimization/anc101.vtk.gz',
 'HexOpt output 2026':'2026 - HexOpt - Efficient and Robust Hexahedral Mesh Optimization/anc101Opt.vtk.gz'}
