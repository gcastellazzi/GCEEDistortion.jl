"""The engine must reproduce the published catalogue before it is trusted.

Expected values are distortion Taylor coefficients from the first-paper
catalogue. Matching them is a regression, not an independent check of the
untruncated finite-distortion channel. There are 18 scalar checks.
"""
import sympy as sp
from gceealgebra import (Q4, S8, Q9, HOURGLASS, CURVED_S8, CURVED_Q9,
                         TANGENTIAL, gram_entry, h, dx, dy, cb, ct, tb, tt)

R = sp.Rational


def chk(got, want, tag):
    d = sp.simplify(sp.expand(got - want))
    assert d == 0, f"{tag}: atteso {sp.factor(want)}, ottenuto {sp.factor(sp.expand(got))}"
    return True


def test_q4_hourglass():
    chk(gram_entry('x2', 'x2', Q4, HOURGLASS, order=2),
        h**4 / 45 * (15 + 60 * dx**2), 'Q4 x2')
    chk(gram_entry('xy', 'xy', Q4, HOURGLASS, order=2),
        R(11, 45) * h**4 * (dx**2 + dy**2), 'Q4 xy')
    chk(gram_entry('y2', 'y2', Q4, HOURGLASS, order=2),
        h**4 / 45 * (15 + 60 * dy**2), 'Q4 y2')


def test_q8_hourglass():
    chk(gram_entry('x2', 'x2', S8, HOURGLASS, order=4),
        R(16, 45) * h**4 * dx**4, 'Q8 x2')
    chk(gram_entry('xy', 'xy', S8, HOURGLASS, order=4),
        R(16, 45) * h**4 * dx**2 * dy**2, 'Q8 xy')
    chk(gram_entry('x2y', 'x2y', S8, HOURGLASS, order=2),
        h**6 / 1260 * (448 * dx**2 + 27 * dy**2), 'Q8 x2y')
    chk(gram_entry('x3', 'x3', S8, HOURGLASS, order=2),
        h**6 / 420 * (21 + 105 * dx**2), 'Q8 x3')


def test_q9_hourglass():
    chk(gram_entry('x2', 'x2', Q9, HOURGLASS, order=4), sp.Integer(0), 'Q9 x2')
    chk(gram_entry('xy', 'xy', Q9, HOURGLASS, order=4), sp.Integer(0), 'Q9 xy')
    chk(gram_entry('x2y', 'x2y', Q9, HOURGLASS, order=2),
        R(3, 140) * h**6 * dy**2, 'Q9 x2y')


def test_curved_s8():
    chk(gram_entry('xy', 'xy', S8, CURVED_S8, order=2),
        h**4 * (5 * cb**2 + 4 * cb * ct + 5 * ct**2) / 70, 'S8 curved xy')
    chk(gram_entry('y2', 'y2', S8, CURVED_S8, order=2),
        R(16, 45) * h**4 * (cb - ct)**2, 'S8 curved y2')


def test_curved_q9():
    chk(gram_entry('xy', 'xy', Q9, CURVED_Q9, order=2),
        h**4 * (9163 * cb**2 - 2464 * cb * ct + 9163 * ct**2) / 242550,
        'Q9 curved xy')
    chk(gram_entry('y2', 'y2', Q9, CURVED_Q9, order=2),
        R(208, 1575) * h**4 * (cb + ct)**2, 'Q9 curved y2')
    chk(gram_entry('x3', 'x3', Q9, CURVED_Q9, order=2),
        h**6 * (315 + 75 * (ct - cb)) / 6300, 'Q9 curved x3')


def test_tangential():
    chk(gram_entry('x2', 'x2', S8, TANGENTIAL, order=2),
        2 * h**4 / 35 * (5 * tb**2 + 4 * tb * tt + 5 * tt**2), 'tang x2')
    chk(gram_entry('xy', 'xy', S8, TANGENTIAL, order=2),
        R(4, 45) * h**4 * (tb - tt)**2, 'tang xy')
    chk(gram_entry('x3', 'x3', S8, TANGENTIAL, order=2),
        h**6 / 2520 * (126 - 77 * tb**2 - 140 * tb * tt - 77 * tt**2), 'tang x3')


if __name__ == '__main__':
    import traceback
    ok = fail = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn(); ok += 1; print(f"  PASS  {name}")
            except AssertionError as e:
                fail += 1; print(f"  FAIL  {name}\n        {e}")
            except Exception:
                fail += 1; print(f"  ERR   {name}"); traceback.print_exc()
    print(f"\n{ok} passed, {fail} failed")
