"""Online A/B prompt experiments on live traffic.

Includes always-valid inference (mSPRT, Johari, Pekelis & Walsh 2017) so the
dashboard can be checked continuously without inflating the false-positive
rate. Repeatedly checking a fixed-horizon test and stopping at the first
p<0.05 ("peeking") pushes the false-positive rate several times above nominal;
research/calibration.py measures both.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass

import numpy as np

from .distributions import chi2_sf, norm_ppf, norm_sf, t_sf


def assign_variant(experiment: str, unit_id: str, variants: list[str],
                   weights: list[float] | None = None) -> str:
    """Deterministic, sticky assignment: the same user always sees the same
    variant, and assignments in different experiments are independent."""
    weights = weights or [1.0] * len(variants)
    total = float(sum(weights))
    h = hashlib.sha256(f"{experiment}:{unit_id}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    acc = 0.0
    for v, w in zip(variants, weights):
        acc += w / total
        if u < acc:
            return v
    return variants[-1]


def srm_pvalue(counts: list[int], weights: list[float] | None = None) -> float:
    """Sample-ratio-mismatch chi-square test. A tiny p-value means the traffic
    split is broken (bot traffic, assignment bug, logging loss) and the
    experiment result should not be trusted."""
    k = len(counts)
    weights = weights or [1.0] * k
    n = float(sum(counts))
    if n == 0:
        return 1.0
    exp = [n * w / sum(weights) for w in weights]
    x2 = sum((o - e) ** 2 / e for o, e in zip(counts, exp))
    return chi2_sf(x2, k - 1)


@dataclass
class ArmStats:
    n: int
    mean: float
    var: float


def arm_stats(values) -> ArmStats:
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return ArmStats(0, 0.0, 0.0)
    return ArmStats(int(a.size), float(a.mean()), float(a.var(ddof=1)) if a.size > 1 else 0.0)


@dataclass
class FixedHorizonResult:
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    test: str

    def to_dict(self):
        return asdict(self)


def welch_test(a: ArmStats, b: ArmStats, alpha: float = 0.05) -> FixedHorizonResult:
    """Two-sided Welch t-test and CI for mean(b) - mean(a)."""
    delta = b.mean - a.mean
    if a.n < 2 or b.n < 2:
        return FixedHorizonResult(delta, -math.inf, math.inf, 1.0, "welch-t")
    va, vb = a.var / a.n, b.var / b.n
    se = math.sqrt(va + vb)
    if se == 0:
        return FixedHorizonResult(delta, delta, delta, 1.0 if delta == 0 else 0.0, "welch-t")
    df = (va + vb) ** 2 / ((va ** 2) / (a.n - 1) + (vb ** 2) / (b.n - 1))
    t = delta / se
    p = 2 * t_sf(abs(t), df)
    q = t_ppf(1 - alpha / 2, df)
    return FixedHorizonResult(delta, delta - q * se, delta + q * se, min(1.0, p), "welch-t")


def t_ppf(p: float, df: float) -> float:
    """Student t quantile: Cornish-Fisher expansion for df >= 30 (error < 1e-4),
    bisection on t_sf below that."""
    z = norm_ppf(p)
    if df >= 30:
        return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
                + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))
    lo, hi = -60.0, 60.0
    for _ in range(70):
        mid = (lo + hi) / 2
        if 1 - t_sf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass
class SequentialResult:
    delta: float
    ci_low: float     # always-valid confidence sequence
    ci_high: float
    p_value: float    # always-valid p-value (running minimum)
    likelihood_ratio: float
    decision: str     # "continue" | "b_better" | "a_better"

    def to_dict(self):
        return asdict(self)


def msprt(a: ArmStats, b: ArmStats, tau: float, alpha: float = 0.05,
          prev_p: float = 1.0) -> SequentialResult:
    """Mixture SPRT for the difference in means with a N(0, tau^2) mixing prior.

    With theta_hat ~ N(theta, V), V = var_a/n_a + var_b/n_b, the mixture
    likelihood ratio against theta=0 is
        L = sqrt(V / (V + tau^2)) * exp(theta_hat^2 tau^2 / (2 V (V + tau^2))).
    Ville's inequality makes P(sup_n L_n >= 1/alpha) <= alpha under H0, so
    p_n = min(p_{n-1}, 1/L_n) is valid at any stopping time.
    The matching confidence sequence is
        theta_hat +/- sqrt( V (V + tau^2) / tau^2 * (log((V + tau^2)/V) - 2 log alpha) ).
    """
    delta = b.mean - a.mean
    if a.n < 2 or b.n < 2:
        return SequentialResult(delta, -math.inf, math.inf, prev_p, 1.0, "continue")
    V = a.var / a.n + b.var / b.n
    if V <= 0:
        return SequentialResult(delta, delta, delta, prev_p, 1.0, "continue")
    t2 = tau * tau
    log_lr = 0.5 * math.log(V / (V + t2)) + delta * delta * t2 / (2 * V * (V + t2))
    lr = math.exp(min(log_lr, 700.0))
    p = min(prev_p, 1.0 / lr if lr > 0 else 1.0, 1.0)
    half = math.sqrt(V * (V + t2) / t2 * (math.log((V + t2) / V) - 2 * math.log(alpha)))
    decision = "continue"
    if p <= alpha:
        decision = "b_better" if delta > 0 else "a_better"
    return SequentialResult(delta, delta - half, delta + half, p, lr, decision)


def default_tau(baseline_sd: float, mde: float | None = None) -> float:
    """Mixing scale: tie it to the smallest effect worth detecting. A common
    default is the MDE itself; without one use 0.1 baseline SDs."""
    return float(mde) if mde else 0.1 * max(baseline_sd, 1e-9)


def two_prop_sample_size(p0: float, mde: float, alpha: float = 0.05,
                         power: float = 0.8) -> int:
    """Per-arm n for a two-sided two-proportion test detecting p0 -> p0+mde."""
    p1 = min(max(p0 + mde, 1e-9), 1 - 1e-9)
    pbar = (p0 + p1) / 2
    za, zb = norm_ppf(1 - alpha / 2), norm_ppf(power)
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) +
           zb * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    return int(math.ceil(num / (mde ** 2)))


def power_two_prop(p0: float, mde: float, n_per_arm: int, alpha: float = 0.05) -> float:
    p1 = p0 + mde
    se = math.sqrt(p0 * (1 - p0) / n_per_arm + p1 * (1 - p1) / n_per_arm)
    za = norm_ppf(1 - alpha / 2)
    return norm_sf(za - abs(mde) / se) + norm_sf(za + abs(mde) / se)
