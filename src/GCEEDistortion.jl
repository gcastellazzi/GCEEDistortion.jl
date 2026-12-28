"""
    GCEEDistortion

Transition hexahedra and the perforated-wall distortion benchmark.

The element is the straight-edged extrusion of the perforated-wall study: a
piecewise bilinear edge trace, not a polynomial bubble. Unrefined cells are
FinEtools `FESetH8`. One refined side is a 10-node element and two refined
sides are a 12-node element. Stiffness and body force are assembled by
FinEtoolsDeforLinear; the reference rule is split at the kink `ξ = 0`.

The manufactured Poisson and elasticity tests, the H8/H20/H27 catalogue and the
joint Gram ranks are in Python, in `python/algebra` of this repository.

`cavity.jl` and `cavitytwist.jl` are the spherical-cavity benchmark; they carry
the trilinear H8, the serendipity H20 and the triquadratic H27 hexahedron on the
same six-block O-grid.

`inclusion.jl` is the elliptical-inclusion benchmark of Schröder, Wick,
Reese, Wriggers et al., Arch. Comput. Methods Eng. 28:713–751 (2021), §5.2.
"""
module GCEEDistortion

using FinEtools
using FinEtoolsDeforLinear
using ForwardDiff
using LinearAlgebra
using LinearAlgebra: I
using Printf
using SparseArrays

import FinEtools: bfun, bfundpar

# Channel algebra: exact rational polynomials, element spaces, map families,
# the Gram operator, and the symmetry, obstruction and covariance machinery.
include("poly.jl")
include("linalg.jl")
include("elements.jl")
include("maps.jl")
include("channels.jl")
include("symmetry.jl")
include("obstruction.jl")
include("covariance.jl")

# Transition hexahedra and the finite element benchmarks.
include("quadrature.jl")
include("transition.jl")
include("wallmesh.jl")
include("elasticity.jl")
include("benchmark.jl")
include("inclusion.jl")
include("quadtransition.jl")
include("inclusion_refine.jl")
include("cavity.jl")
include("cavitytwist.jl")

export wall_mesh, wall_map, solve_wall, wall_metrics, distortion_study, write_study
export shapes, reference_nodes, displacement, PAPER_DISTORTIONS
export inclusion_mesh, solve_inclusion, interface_angles, homogeneous_energy
export INCLUSION_ENERGY
export CavityField, CavityMesh, cavity_displacement, cavity_gradient, cavity_stress
export cavity_mesh, cavity_geometry, assemble_cavity, solve_cavity, cavity_errors
export cavity_load, cavity_study, taylor_coefficients, cell_quality, cell_chi
export cell_nonaffinity, CAVITY_SPACES, cavity_space_nodes, cavity_space_nnodes
export cavity_space_edges, cavity_space_parents, cavity_shapes, cavity_feset
export cavity_chi_exponents, cavity_taylor_exponents, cell_rule
export cavity_twist, cavity_twist_study, twist_rotation, rotation_axis_angle
export relax_displacement, twist_profile, cavity_section_edges
export cavity_corner_nodes, cavity_midside_parents
export refine_inclusion, solve_refined, refined_area, qshapes, DISTORTION_Q

# Channel algebra.
export Poly, variable, derivative, substitute, substitute_simul, evaluate
export truncate_params, param_part, inv_series, exact_divide, integrate_box
export rref, nullspace_exact, column_intersection, collect_in, monomial_keys
export ξ, η, hsym, dx, dy, cb, ct, tb, tt
export ElementSpace, has_nodal_interpolant, transition_space, lagrange
export Q4, S8, Q9, Q4B, T5_S, T6_SN, T6_SE, T7_SNE, SPACES
export MapFamily, HOURGLASS, CURVED_S8, CURVED_Q9, TANGENTIAL, COMBINED
export TRANSITION_OFFSET, FAMILIES
export MONOMIALS, QUADRATIC_CHANNELS, CUBIC_CHANNELS, jacobian
export nodal_interpolant, h1_projection, channel_residual, gram_entry, gram_matrix
export Symmetry, GENERATORS, REFLECT_ETA, REFLECT_XI, SWAP_DIAG
export monomial_matrix, param_substitution, check_family_action
export space_is_invariant, check_gram_equivariance
export quotient_obstruction, leading_obstruction, obstruction_hierarchy
export first_obstruction, is_reachable
export parity_signature, selection_rules, admissible_space, predicted_leading_degree

end
