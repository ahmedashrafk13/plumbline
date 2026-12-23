"""Paired comparisons for offline evals: the same golden examples run through a
baseline and a candidate system, so we test per-example differences.

Why paired: example difficulty varies far more than the systems do, and pairing
removes that variance. With n=200 the paired test detects regressions several
times smaller than an unpaired two-sample test would.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .distributions import binom_cdf, norm_cdf, norm_ppf


def _as_array(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError("expected a 1-D array")
    if not np.all(np.isfinite(a)):
        raise ValueError("scores must be finite")
    return a


def is_binary(x: np.ndarray) -> bool:
    return bool(np.all((x == 0) | (x == 1)))


def bootstrap_ci_mean(d, alpha: float = 0.05, n_boot: int = 10_000, seed: int = 0,
                      method: str = "bca") -> tuple[float, float]:
    """Bootstrap CI for the mean of ``d``; BCa by default (better coverage than
    the percentile interval for skewed or binary-difference data at small n)."""
    d = _as_array(d)
    n = d.size
    theta = float(d.mean())
    if n < 2 or np.all(d == d[0]):
        return theta, theta
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    chunk = max(1, min(n_boot, 4_000_000 // max(n, 1)))
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(m, n))
        boots[start:start + m] = d[idx].mean(axis=1)
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    if method == "percentile":
        return float(np.quantile(boots, lo_q)), float(np.quantile(boots, hi_q))
    # bias correction z0 (ties split in half)
    prop = (np.sum(boots < theta) + 0.5 * np.sum(boots == theta)) / n_boot
    prop = min(max(prop, 1.0 / n_boot), 1 - 1.0 / n_boot)
    z0 = norm_ppf(prop)
    # acceleration from the closed-form jackknife of the mean
    jack = (d.sum() - d) / (n - 1)
    diff = jack.mean() - jack
    denom = 6.0 * (np.sum(diff ** 2) ** 1.5)
    a = float(np.sum(diff ** 3) / denom) if denom > 0 else 0.0

    def adj(q: float) -> float:
        z = norm_ppf(q)
        return norm_cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))

    return float(np.quantile(boots, adj(lo_q))), float(np.quantile(boots, adj(hi_q)))


def sign_flip_pvalue(d, alternative: str = "two-sided", n_perm: int = 10_000,
                     seed: int = 0) -> float:
    """Paired permutation test of mean(d) = 0 by random sign flips.
    Exact enumeration when there are at most 16 non-zero differences."""
    d = _as_array(d)
    nz = d[d != 0]
    if nz.size == 0:
        return 1.0
    t_obs = nz.sum()
    if nz.size <= 16:
        signs = ((np.arange(2 ** nz.size)[:, None] >> np.arange(nz.size)) & 1) * 2 - 1
        stats = signs @ nz
        total = stats.size
        extra = 0
    else:
        rng = np.random.default_rng(seed)
        stats = np.empty(n_perm)
        chunk = max(1, 2_000_000 // nz.size)
        total_d = nz.sum()
        for start in range(0, n_perm, chunk):
            m = min(chunk, n_perm - start)
            # sum(sign*d) = 2*sum(bit*d) - sum(d); float bits keep the matmul in BLAS
            bits = (rng.random((m, nz.size)) < 0.5).astype(np.float64)
            stats[start:start + m] = 2.0 * (bits @ nz) - total_d
        total = n_perm + 1
        extra = 1  # include the observed statistic (valid Monte Carlo p-value)
    eps = 1e-12 * max(1.0, abs(t_obs))
    if alternative == "two-sided":
        count = np.sum(np.abs(stats) >= abs(t_obs) - eps)
    elif alternative == "less":
        count = np.sum(stats <= t_obs + eps)
    elif alternative == "greater":
        count = np.sum(stats >= t_obs - eps)
    else:
        raise ValueError(alternative)
    return float(min(1.0, (count + extra) / total))


def mcnemar_exact(base, cand, alternative: str = "two-sided") -> dict:
    """Exact McNemar test for paired binary outcomes.
    b = base pass & candidate fail, c = base fail & candidate pass.
    ``alternative='less'`` tests whether the candidate is worse."""
    base, cand = _as_array(base), _as_array(cand)
    b = int(np.sum((base == 1) & (cand == 0)))
    c = int(np.sum((base == 0) & (cand == 1)))
    n = b + c
    if n == 0:
        p = 1.0
    elif alternative == "two-sided":
        p = min(1.0, 2 * binom_cdf(min(b, c), n))
    elif alternative == "less":  # candidate worse: many b
        p = 1.0 - binom_cdf(b - 1, n)
    elif alternative == "greater":
        p = 1.0 - binom_cdf(c - 1, n)
    else:
        raise ValueError(alternative)
    return {"b": b, "c": c, "p_value": float(p)}


def tango_noninferiority(base, cand, margin: float) -> dict:
    """Tango (1998) score test for paired binary non-inferiority.

    H0: p_base - p_cand >= margin (candidate worse by at least the margin)
    H1: p_base - p_cand <  margin
    Uses the restricted MLE of the discordance probability under H0, which keeps
    the test honest when there are few or no discordant pairs (a shifted
    permutation test is not valid for binary differences).
    """
    base, cand = _as_array(base), _as_array(cand)
    n = base.size
    b = float(np.sum((base == 1) & (cand == 0)))  # base pass, candidate fail
    c = float(np.sum((base == 0) & (cand == 1)))
    d0 = float(margin)
    A = 2.0 * n
    B = -b - c + (2.0 * n - b + c) * d0
    C = -c * d0 * (1.0 - d0)
    disc = max(B * B - 4 * A * C, 0.0)
    q21 = (math.sqrt(disc) - B) / (2 * A)
    var = n * (2 * q21 + d0 * (1 - d0))
    if var <= 0:
        return {"z": 0.0, "p_value": 1.0, "b": int(b), "c": int(c)}
    z = (b - c - n * d0) / math.sqrt(var)
    return {"z": z, "p_value": float(norm_cdf(z)), "b": int(b), "c": int(c)}


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error rate)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


@dataclass
class PairedResult:
    metric: str
    n: int
    baseline_mean: float
    candidate_mean: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float  # one-sided toward harm (or toward non-inferiority failure)
    test: str
    binary: bool

    def to_dict(self) -> dict:
        return asdict(self)


def compare_paired(metric: str, base, cand, *, higher_is_better: bool = True,
                   alpha: float = 0.05, margin: float = 0.0, mode: str = "regression",
                   n_boot: int = 10_000, seed: int = 0) -> PairedResult:
    """Paired comparison with a one-sided p-value in the *harm* direction.

    mode='regression'     H0: candidate is not worse    -> small p = evidence of harm
    mode='noninferiority' H0: candidate worse by >=margin -> small p = shown not worse
    """
    base, cand = _as_array(base), _as_array(cand)
    if base.shape != cand.shape:
        raise ValueError("baseline and candidate must be paired (same length)")
    d = cand - base
    binary = is_binary(base) and is_binary(cand)
    lo, hi = bootstrap_ci_mean(d, alpha=alpha, n_boot=n_boot, seed=seed)
    harm = "less" if higher_is_better else "greater"
    if mode == "regression":
        if binary and margin == 0:
            p = mcnemar_exact(base, cand, alternative=harm)["p_value"]
            test = "mcnemar-exact"
        else:
            shift = -margin if higher_is_better else margin
            p = sign_flip_pvalue(d - shift, alternative=harm, seed=seed)
            test = "sign-flip-permutation"
    elif mode == "noninferiority":
        if binary and higher_is_better:
            p = tango_noninferiority(base, cand, margin)["p_value"]
            test = "tango-score (non-inferiority)"
        elif binary:
            p = tango_noninferiority(cand, base, margin)["p_value"]
            test = "tango-score (non-inferiority)"
        else:
            shift = -margin if higher_is_better else margin
            good = "greater" if higher_is_better else "less"
            p = sign_flip_pvalue(d - shift, alternative=good, seed=seed)
            test = "sign-flip-permutation (non-inferiority)"
    else:
        raise ValueError(mode)
    return PairedResult(metric=metric, n=int(d.size), baseline_mean=float(base.mean()),
                        candidate_mean=float(cand.mean()), delta=float(d.mean()),
                        ci_low=lo, ci_high=hi, p_value=float(p), test=test, binary=binary)


def paired_sample_size(sd_diff: float, mde: float, alpha: float = 0.05,
                       power: float = 0.8) -> int:
    """Examples needed for a one-sided paired test to detect a drop of ``mde``."""
    if mde <= 0 or sd_diff <= 0:
        return 0
    z = norm_ppf(1 - alpha) + norm_ppf(power)
    return int(math.ceil((z * sd_diff / mde) ** 2))
