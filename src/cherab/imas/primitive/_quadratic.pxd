cimport cython

from raysect.core.math.cython cimport solve_quadratic, swap_double


@cython.cdivision(True)
cdef inline bint ordered_roots(double a, double b, double c, double *lo, double *hi):
    """Solve a quadratic or linear equation and order its real roots."""
    if a == 0:
        if b == 0:
            return False
        lo[0] = hi[0] = -c / b
    elif c == 0:
        lo[0] = 0
        hi[0] = -b / a
    elif not solve_quadratic(a, b, c, lo, hi):
        return False
    if lo[0] > hi[0]:
        swap_double(lo, hi)
    return True
