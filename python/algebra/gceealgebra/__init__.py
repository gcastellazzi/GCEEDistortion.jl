"""Algebraic structure of the GCEE monomial channels."""
from .elements import Q4, S8, Q9, Q4B, SPACES, xi, eta
from .maps import HOURGLASS, CURVED_S8, CURVED_Q9, TANGENTIAL, FAMILIES, h, dx, dy, cb, ct, tb, tt
from .channels import (MONOMIALS, QUADRATIC, CUBIC, residual, gram_entry,
                       gram_matrix)

__all__ = ['Q4', 'S8', 'Q9', 'Q4B', 'SPACES', 'xi', 'eta',
           'HOURGLASS', 'CURVED_S8', 'CURVED_Q9', 'TANGENTIAL', 'FAMILIES',
           'h', 'dx', 'dy', 'cb', 'ct', 'tb', 'tt',
           'MONOMIALS', 'QUADRATIC', 'CUBIC', 'residual', 'gram_entry',
           'gram_matrix']
