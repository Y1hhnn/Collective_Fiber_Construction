"""Paired power calculation with a conservative family threshold."""
from scipy.stats import nct, t


def power(n, sd, effect, alpha, comparisons):
    """Two-sided paired t power at Holm's most stringent cutoff."""
    cutoff = t.ppf(1 - alpha/(2*comparisons), n-1)
    shift = effect*n**0.5/sd
    return float(nct.sf(cutoff, n-1, shift) + nct.cdf(-cutoff, n-1, shift))
