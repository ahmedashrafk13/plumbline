"""Trusting an LLM judge: agreement with human labels, and prediction-powered
inference (PPI++, Angelopoulos et al. 2023) to get an unbiased quality estimate
from many judge labels plus a few human labels.

The judge-only average is cheap but biased by the judge's errors; the
human-only average is unbiased but noisy at small n. PPI keeps the
unbiasedness and recovers most of the precision.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .distributions import norm_ppf


def cohens_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if a.size == 0:
        return float("nan")
    labels = np.union1d(a, b)
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == k) * np.mean(b == k) for k in labels))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement_report(judge, human) -> dict:
    judge, human = np.asarray(judge, dtype=float), np.asarray(human, dtype=float)
    jb, hb = judge >= 0.5, human >= 0.5
    tp = int(np.sum(jb & hb))
    tn = int(np.sum(~jb & ~hb))
    fp = int(np.sum(jb & ~hb))
    fn = int(np.sum(~jb & hb))
    return {
        "n": int(judge.size),
        "accuracy": float(np.mean(jb == hb)) if judge.size else float("nan"),
        "kappa": cohens_kappa(jb.astype(int), hb.astype(int)),
        "judge_pass_rate": float(np.mean(jb)) if judge.size else float("nan"),
        "human_pass_rate": float(np.mean(hb)) if judge.size else float("nan"),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "false_pass_rate": fp / max(1, fp + tn),   # judge says pass, human says fail
        "false_fail_rate": fn / max(1, fn + tp),
    }


@dataclass
class MeanEstimate:
    method: str
    estimate: float
    ci_low: float
    ci_high: float
    n_human: int
    n_judge: int

    def to_dict(self):
        return asdict(self)


def ppi_mean(judge_unlabeled, judge_labeled, human_labeled, alpha: float = 0.05,
             power_tuning: bool = True) -> MeanEstimate:
    """PPI++ estimate of the mean human score.

    theta = lam * mean(f_unlabeled) + mean(y_labeled - lam * f_labeled)
    with lam chosen to minimise variance (lam=1 is classic PPI, lam=0 is the
    human-only estimate, so PPI++ is never worse than human-only asymptotically).
    """
    fu = np.asarray(judge_unlabeled, dtype=float)
    fl = np.asarray(judge_labeled, dtype=float)
    y = np.asarray(human_labeled, dtype=float)
    n, N = y.size, fu.size
    if n < 2:
        raise ValueError("need at least 2 human-labeled examples")
    if power_tuning and N > 0 and np.var(fl) > 0:
        f_all = np.concatenate([fu, fl])
        cov = float(np.cov(y, fl, ddof=1)[0, 1])
        lam = cov / ((1 + n / N) * float(np.var(f_all, ddof=1)))
        lam = float(np.clip(lam, 0.0, 1.0))
    else:
        lam = 1.0 if N > 0 else 0.0
    rect = y - lam * fl
    est = lam * (fu.mean() if N else 0.0) + rect.mean()
    var = (lam ** 2) * (fu.var(ddof=1) / N if N > 1 else 0.0) + rect.var(ddof=1) / n
    z = norm_ppf(1 - alpha / 2)
    se = math.sqrt(max(var, 0.0))
    return MeanEstimate("ppi++", float(est), float(est - z * se), float(est + z * se), n, N)


def classical_mean(y, alpha: float = 0.05) -> MeanEstimate:
    y = np.asarray(y, dtype=float)
    z = norm_ppf(1 - alpha / 2)
    se = float(y.std(ddof=1) / math.sqrt(y.size)) if y.size > 1 else float("inf")
    return MeanEstimate("human-only", float(y.mean()), float(y.mean() - z * se),
                        float(y.mean() + z * se), int(y.size), 0)


def judge_only_mean(f, alpha: float = 0.05) -> MeanEstimate:
    f = np.asarray(f, dtype=float)
    z = norm_ppf(1 - alpha / 2)
    se = float(f.std(ddof=1) / math.sqrt(f.size)) if f.size > 1 else float("inf")
    return MeanEstimate("judge-only (biased)", float(f.mean()), float(f.mean() - z * se),
                        float(f.mean() + z * se), 0, int(f.size))
