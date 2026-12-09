"""Gaussian tail and one-sided truncation moments used by inspection evidence.

A cumulative confirmation constrains the position at an inspection time to one
side of a warning line.  The constrained scalar position is therefore a
truncated normal; its mean and variance admit closed-form expressions built
from the standard normal density ``phi`` and distribution function ``Phi``.
Only the standard library is used.
"""
from math import erf, exp, pi, sqrt

SQRT_HALF = sqrt(0.5)
SQRT_TWO_PI = sqrt(2 * pi)


def phi(value):
    """Standard normal probability density."""
    return exp(-value * value / 2) / SQRT_TWO_PI


def phi_cdf(value):
    """Standard normal cumulative distribution function."""
    return 0.5 * (1 + erf(value * SQRT_HALF))


def tail_probability(value):
    """Probability that a standard normal variable exceeds ``value``."""
    return 1 - phi_cdf(value)


def truncate_above(mean, variance, boundary):
    """Moments of N(mean, variance) conditioned on being strictly above a line."""
    return _truncate(mean, variance, boundary, True)


def truncate_below(mean, variance, boundary):
    """Moments of N(mean, variance) conditioned on being strictly below a line."""
    return _truncate(mean, variance, boundary, False)


def _truncate(mean, variance, boundary, above):
    if variance <= 0:
        raise ValueError('truncation requires positive variance')
    sigma = sqrt(variance)
    standardized = (boundary - mean) / sigma
    if above:
        alpha = standardized
        retained = tail_probability(alpha)
        lam = phi(alpha) / retained
        shifted_mean = mean + sigma * lam
        shifted_variance = variance * (1 - lam * (lam - alpha))
    else:
        # Condition x < boundary: mirror the variable and reuse the above case.
        alpha = -standardized
        retained = phi_cdf(standardized)
        lam = phi(alpha) / retained
        shifted_mean = mean - sigma * lam
        shifted_variance = variance * (1 - lam * (lam - alpha))
    if shifted_variance <= 0 or retained <= 0:
        raise ValueError('inspection evidence is inconsistent with the predicted distribution')
    return shifted_mean, shifted_variance, retained
