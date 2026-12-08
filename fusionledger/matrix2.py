from .vector2 import dot

IDENTITY = ((1.0, 0.0), (0.0, 1.0))

def transpose(matrix):
    return tuple(zip(*matrix))

def product(left, right):
    return tuple(tuple(dot(row, col) for col in transpose(right)) for row in left)

def apply(matrix, vector):
    return tuple(dot(row, vector) for row in matrix)

def add(left, right, scale=1.0):
    return tuple(tuple(a + scale*b for a, b in zip(r, s)) for r, s in zip(left, right))

def outer(left, right):
    return tuple(tuple(a*b for b in right) for a in left)
