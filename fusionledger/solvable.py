from math import sqrt

def right_solve(matrix, cov):
    """Solve X P = M through the Cholesky factors of P."""
    a = sqrt(cov.xx)
    b = cov.xv / a
    c = sqrt(cov.vv - b*b)
    result = []
    for x, y in matrix:
        u = x/a
        v = (y-b*u)/c
        second = v/c
        result.append(((u-b*second)/a, second))
    return tuple(result)
