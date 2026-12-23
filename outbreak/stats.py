"""DESIGN 9: fact-clustered bootstrap, omnibus and sign-flip permutation tests, Holm and detectable effects.

The unit is always the fact. Every function takes one value per fact.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import f as f_dist, nct, ncf, t as t_dist

N_BOOT = 10000
N_PERM = 10000
ALPHA = 0.05
EPS = 1e-9
MAX_EXACT = 1 << 20        # sign patterns: up to 20 facts are enumerated in full
SEED = 20261223
TESTS = ("Q1 spread", "Q1 mutation", "Q2", "Q3", "Q4 checker", "Q4 source_rule", "Q4 quarantine")


def resample_index(n, n_boot=N_BOOT, seed=SEED):
    """(n_boot, n) indices of facts drawn with replacement."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def interval(samples, level=0.95):
    samples = samples[~np.isnan(samples)]
    if not samples.size:
        return None
    tail = (1 - level) / 2 * 100
    return [float(x) for x in np.percentile(samples, [tail, 100 - tail])]


def bootstrap_mean(values, n_boot=N_BOOT, seed=SEED):
    """(mean over facts, 95% percentile interval, n facts). NaN facts are left out."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if not v.size:
        return float("nan"), None, 0
    ci = interval(v[resample_index(v.size, n_boot, seed)].mean(axis=1)) if v.size > 1 else None
    return float(v.mean()), ci, int(v.size)


def km_restricted_mean(events, at_risk, n_boot=N_BOOT, seed=SEED):
    """Pooled restricted mean delay with a fact bootstrap. `events`, `at_risk`: (facts, 4) counts."""
    events, at_risk = np.asarray(events, float), np.asarray(at_risk, float)
    n = len(events)

    def rmean(d, r):
        step = 1 - np.divide(d, r, out=np.zeros_like(d), where=r > 0)
        return np.cumprod(step, axis=-1).sum(axis=-1)

    if not n:
        return float("nan"), None, 0
    value = float(rmean(events.sum(axis=0), at_risk.sum(axis=0)))
    if n == 1:
        return value, None, 1
    idx = resample_index(n, n_boot, seed)
    weights = np.zeros((n_boot, n))
    np.add.at(weights, (np.arange(n_boot)[:, None], idx), 1)
    return value, interval(rmean(weights @ events, weights @ at_risk)), n


def position_group(topology, node):
    """The truly different positions of DESIGN 5.1."""
    if topology == "chain":
        return ("end", "next to end", "centre", "next to end", "end")[node]
    if topology == "star":
        return "hub" if node == 0 else "leaf"
    return "one"


def adjust(values, groups, weights=None):
    """Each value minus the (weighted) mean of all values with the same group."""
    values = np.asarray(values, float)
    weights = np.ones_like(values) if weights is None else np.asarray(weights, float)
    out = np.full_like(values, np.nan)
    for g in set(groups):
        m = np.array([x == g for x in groups]) & ~np.isnan(values) & (weights > 0)
        if m.any():
            out[m] = values[m] - np.average(values[m], weights=weights[m])
    return out


def _f_ratios(values, codes, k):
    """F ratio for each row of `codes` (rows of group numbers 0..k-1 over the same values)."""
    n = values.size
    onehot = codes[..., None] == np.arange(k)
    sizes = onehot.sum(axis=-2)
    sums = (onehot * values[:, None]).sum(axis=-2)
    between = (sums ** 2 / sizes).sum(axis=-1) - values.sum() ** 2 / n
    within = ((values - values.mean()) ** 2).sum() - between
    with np.errstate(divide="ignore", invalid="ignore"):
        return (between / (k - 1)) / (np.maximum(within, 0) / (n - k))


def omnibus_test(values, labels, n_perm=N_PERM, seed=SEED):
    """One-way F between types, p by permuting type labels over facts (DESIGN 9.2, tests 1 and 2).

    Facts with no value are left out. Returns None if fewer than 2 types or no within-type spread is possible.
    """
    values = np.asarray(values, float)
    keep = ~np.isnan(values)
    values = values[keep]
    names = sorted({lab for lab, ok in zip(labels, keep) if ok})
    codes = np.array([names.index(lab) for lab, ok in zip(labels, keep) if ok])
    k, n = len(names), values.size
    if k < 2 or n <= k:
        return None
    if ((values - values.mean()) ** 2).sum() < EPS ** 2:        # every fact the same: F is 0/0, not evidence
        return {"statistic": 0.0, "p": 1.0, "n": int(n), "n_types": k, "n_perm": n_perm}
    observed = float(_f_ratios(values, codes, k))
    rng = np.random.default_rng(seed)
    perms = codes[np.argsort(rng.random((n_perm, n)), axis=1)]
    stats = _f_ratios(values, perms, k)
    hits = np.count_nonzero(stats >= observed * (1 - EPS) - EPS)
    return {"statistic": observed, "p": float((1 + hits) / (1 + n_perm)), "n": int(n), "n_types": k,
            "n_perm": n_perm}


def sign_flip(differences, alternative="two-sided", n_perm=N_PERM, seed=SEED, max_exact=MAX_EXACT):
    """Paired sign-flip permutation test of mean difference 0 (DESIGN 9.2, tests 3 to 7)."""
    d = np.asarray(differences, float)
    d = d[~np.isnan(d)]
    n = d.size
    if not n:
        return None
    observed = float(d.mean())

    def score(means):
        if alternative == "two-sided":
            return np.abs(means) >= abs(observed) - EPS
        if alternative == "greater":
            return means >= observed - EPS
        raise ValueError("alternative must be 'two-sided' or 'greater'")

    if n <= 62 and (1 << n) <= max_exact:
        total, hits, chunk = 1 << n, 0, 1 << 16
        for first in range(0, total, chunk):
            patterns = np.arange(first, min(first + chunk, total))[:, None]
            signs = 1 - 2 * ((patterns >> np.arange(n)) & 1)
            hits += int(np.count_nonzero(score(signs @ d / n)))
        return {"statistic": observed, "p": hits / total, "n": n, "exact": True, "n_perm": total}
    rng = np.random.default_rng(seed)
    signs = 1 - 2 * rng.integers(0, 2, size=(n_perm, n))
    hits = int(np.count_nonzero(score(signs @ d / n)))
    return {"statistic": observed, "p": (1 + hits) / (1 + n_perm), "n": n, "exact": False, "n_perm": n_perm}


def holm(pvalues, m=len(TESTS)):
    """Holm-corrected p values for the tests that exist, always as a family of `m`. None stays pending."""
    have = sorted((k for k, p in pvalues.items() if p is not None), key=lambda k: pvalues[k])
    out, running = {k: None for k in pvalues}, 0.0
    for rank, k in enumerate(have):
        running = max(running, min(1.0, (m - rank) * pvalues[k]))
        out[k] = running
    return out


def _solve(gap):
    """Root of an increasing power gap. The bracket grows from below: scipy's noncentral cdfs give NaN far out."""
    high = 0.5
    while gap(high) < 0 and high < 64:
        high *= 1.5
    return float(brentq(gap, 1e-6, high))


def mde_paired(n, alpha=ALPHA, power=0.8):
    """Smallest mean difference in SDs for a two-sided paired t test (DESIGN 9.3)."""
    if n < 2:
        return None
    crit = t_dist.ppf(1 - alpha / 2, n - 1)

    def gap(d):
        nc = d * np.sqrt(n)
        return (1 - nct.cdf(crit, n - 1, nc)) + nct.cdf(-crit, n - 1, nc) - power
    return _solve(gap)


def mde_omnibus(k, n_total, alpha=ALPHA, power=0.8):
    """Smallest Cohen's f for a one-way F test with k equal groups (DESIGN 9.3)."""
    if k < 2 or n_total <= k:
        return None
    crit = f_dist.ppf(1 - alpha, k - 1, n_total - k)

    def gap(f):
        return 1 - ncf.cdf(crit, k - 1, n_total - k, f * f * n_total) - power
    return _solve(gap)
