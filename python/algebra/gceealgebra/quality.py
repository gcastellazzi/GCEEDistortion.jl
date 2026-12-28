"""Sampled Jacobian-based shape metrics; these are not error estimators.

The Jacobian columns correspond to reference axes, with the cube as target.
Sampling includes the boundary but is not a certificate of map validity.
"""
from itertools import product
import numpy as np


def jacobian_quality(jacobians):
    """Pointwise scaled Jacobian and normalized inverse Frobenius condition.

    q_SJ=det(J)/prod(norm(J[:,i])); q_ICN=d/(norm(J)*norm(inv(J))).
    Valid, positively oriented square Jacobians are required. Certification
    between sample points is deliberately left to the caller.
    """
    J = np.asarray(jacobians, dtype=float)
    if J.ndim < 2 or J.shape[-2] != J.shape[-1]:
        raise ValueError('Expected square Jacobian matrices')
    det = np.linalg.det(J)
    if np.any(det <= 0):
        raise ValueError('Quality requires positive Jacobian determinants')
    scaled = det / np.prod(np.linalg.norm(J, axis=-2), axis=-1)
    inverse = J.shape[-1] / (np.linalg.norm(J, axis=(-2, -1)) *
                            np.linalg.norm(np.linalg.inv(J), axis=(-2, -1)))
    return scaled, inverse


def sampled_quality(ref, coords, points_per_axis=9):
    """Sample minima on an equispaced tensor grid including corners/faces."""
    if points_per_axis < 2:
        raise ValueError('At least two points per axis are required')
    d = coords.shape[1]
    points = np.array(list(product(np.linspace(-1, 1, points_per_axis), repeat=d)))
    _, dN = ref.evaluate(points)
    J = np.einsum('qad,ae->qed', dN, coords)
    sj, icn = jacobian_quality(J)
    return dict(q_SJ=float(sj.min()), q_ICN=float(icn.min()),
                sampled_det_min=float(np.linalg.det(J).min()))
