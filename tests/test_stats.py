"""Statistics: checked against scipy and against their own guarantees."""
import math

import numpy as np
import pytest
import scipy.stats as ss

from plumbline.stats import (agreement_report, arm_stats, assign_variant, bootstrap_ci_mean,
                             cohens_kappa, compare_paired, holm, mcnemar_exact, msprt,
                             paired_sample_size, ppi_mean, sign_flip_pvalue, srm_pvalue,
                             two_prop_sample_size, welch_test)
from plumbline.stats.distributions import (betainc, binom_cdf, chi2_sf, norm_cdf, norm_ppf, t_sf)
from plumbline.stats.online import t_ppf


@pytest.mark.parametrize("x", [-6, -2.5, -0.3, 0, 0.7, 1.96, 4])
def test_normal(x):
    assert norm_cdf(x) == pytest.approx(ss.norm.cdf(x), abs=1e-12)


@pytest.mark.parametrize("p", [1e-8, 1e-4, 0.01, 0.3, 0.5, 0.9, 0.975, 1 - 1e-6])
def test_norm_ppf(p):
    assert norm_ppf(p) == pytest.approx(ss.norm.ppf(p), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("t,df", [(0.5, 3), (2.1, 7), (-1.3, 30), (3.5, 200), (1.0, 1)])
def test_t_sf(t, df):
    assert t_sf(t, df) == pytest.approx(ss.t.sf(t, df), rel=1e-9)


@pytest.mark.parametrize("p,df", [(0.975, 3), (0.995, 12), (0.9, 29), (0.975, 30), (0.975, 1e5)])
def test_t_ppf(p, df):
    assert t_ppf(p, df) == pytest.approx(ss.t.ppf(p, df), abs=2e-4)


@pytest.mark.parametrize("a,b,x", [(0.5, 0.5, 0.3), (2, 5, 0.1), (30, 2, 0.95), (1, 1, 0.42)])
def test_betainc(a, b, x):
    from scipy.special import betainc as sb
    assert betainc(a, b, x) == pytest.approx(sb(a, b, x), rel=1e-10)


@pytest.mark.parametrize("x,df", [(0.5, 1), (7.3, 3), (12, 5), (0.01, 2), (40, 10)])
def test_chi2(x, df):
    assert chi2_sf(x, df) == pytest.approx(ss.chi2.sf(x, df), rel=1e-9)


@pytest.mark.parametrize("k,n", [(0, 10), (3, 20), (50, 100), (99, 100)])
def test_binom(k, n):
    assert binom_cdf(k, n) == pytest.approx(ss.binom.cdf(k, n, 0.5), rel=1e-10)


def test_mcnemar_matches_exact_binomial():
    rng = np.random.default_rng(1)
    a = (rng.random(300) < 0.8).astype(float)
    b = (rng.random(300) < 0.72).astype(float)
    res = mcnemar_exact(a, b, alternative="less")
    k, n = res["b"], res["b"] + res["c"]
    assert res["p_value"] == pytest.approx(ss.binomtest(k, n, 0.5, alternative="greater").pvalue, rel=1e-9)
    two = mcnemar_exact(a, b)["p_value"]
    assert two == pytest.approx(ss.binomtest(k, n, 0.5).pvalue, rel=1e-9)


def test_sign_flip_exact_small_n():
    d = np.array([1.0, 2.0, -0.5, 3.0, 0.0, 1.5])  # 5 non-zero -> exact enumeration
    p = sign_flip_pvalue(d, alternative="greater")
    signs = np.array(np.meshgrid(*[[-1, 1]] * 5)).reshape(5, -1).T
    nz = d[d != 0]
    exact = np.mean(signs @ nz >= nz.sum() - 1e-12)
    assert p == pytest.approx(exact)


def test_sign_flip_matches_scipy_permutation():
    rng = np.random.default_rng(3)
    d = rng.normal(0.12, 1, 150)
    ref = ss.permutation_test((d,), np.mean, permutation_type="samples", n_resamples=20000,
                              random_state=0).pvalue
    assert sign_flip_pvalue(d, n_perm=20000) == pytest.approx(ref, abs=0.01)


def test_tango_noninferiority_size_and_power():
    """At the H0 boundary (candidate exactly `margin` worse) the test should
    reject about alpha of the time; when truly equal and n is large, it should
    establish non-inferiority."""
    from plumbline.stats.paired import tango_noninferiority

    rng = np.random.default_rng(11)
    n, m, rej = 400, 0.05, 0
    for _ in range(2000):
        base = (rng.random(n) < 0.85).astype(float)
        cand = base.copy()
        # flip passes to fails at a rate that makes the true drop exactly m
        flip = (base == 1) & (rng.random(n) < m / 0.85 + 0.03)
        back = (base == 0) & (rng.random(n) < 0.03 * 0.85 / 0.15)
        cand[flip] = 0
        cand[back] = 1
        rej += tango_noninferiority(base, cand, m)["p_value"] < 0.05
    assert 0.03 < rej / 2000 < 0.075
    same = (rng.random(3000) < 0.9).astype(float)
    assert tango_noninferiority(same, same, 0.02)["p_value"] < 1e-6
    assert tango_noninferiority(same[:80], same[:80], 0.02)["p_value"] > 0.05


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([]) == []


def test_bootstrap_ci_contains_mean_and_degenerate():
    rng = np.random.default_rng(0)
    d = rng.normal(0.3, 1, 200)
    lo, hi = bootstrap_ci_mean(d)
    assert lo < d.mean() < hi
    assert bootstrap_ci_mean(np.zeros(50)) == (0.0, 0.0)


def test_bootstrap_bca_close_to_scipy():
    rng = np.random.default_rng(5)
    d = rng.exponential(1, 120) - 1
    lo, hi = bootstrap_ci_mean(d, n_boot=20000)
    ref = ss.bootstrap((d,), np.mean, method="BCa", n_resamples=20000, random_state=0).confidence_interval
    assert lo == pytest.approx(ref.low, abs=0.03) and hi == pytest.approx(ref.high, abs=0.03)


def test_compare_paired_direction():
    rng = np.random.default_rng(2)
    base = (rng.random(400) < 0.9).astype(float)
    worse = base.copy()
    worse[rng.choice(np.where(base == 1)[0], 40, replace=False)] = 0
    r = compare_paired("acc", base, worse)
    assert r.delta == pytest.approx(-0.1) and r.p_value < 1e-6 and r.test == "mcnemar-exact"
    assert compare_paired("acc", worse, base).p_value > 0.5
    lat_b = rng.normal(1000, 50, 400)
    r = compare_paired("lat", lat_b, lat_b + 40, higher_is_better=False)
    assert r.p_value < 1e-3 and r.delta == pytest.approx(40)


def test_compare_paired_rejects_unpaired():
    with pytest.raises(ValueError):
        compare_paired("m", [1, 0], [1])
    with pytest.raises(ValueError):
        compare_paired("m", [1, float("nan")], [1, 1])


def test_welch_matches_scipy():
    rng = np.random.default_rng(4)
    x, y = rng.normal(0, 1, 300), rng.normal(0.2, 1.3, 280)
    r = welch_test(arm_stats(x), arm_stats(y))
    assert r.p_value == pytest.approx(ss.ttest_ind(y, x, equal_var=False).pvalue, rel=1e-6)
    ci = ss.ttest_ind(y, x, equal_var=False).confidence_interval()
    assert r.ci_low == pytest.approx(ci.low, rel=1e-3) and r.ci_high == pytest.approx(ci.high, rel=1e-3)


def test_msprt_is_valid_under_continuous_monitoring():
    """Ville: P(ever reject under H0) <= alpha, even checking after every batch."""
    rng = np.random.default_rng(7)
    sims, rejected = 300, 0
    for _ in range(sims):
        a = rng.random(4000) < 0.6
        b = rng.random(4000) < 0.6
        p = 1.0
        for n in range(100, 4001, 100):
            p = msprt(arm_stats(a[:n]), arm_stats(b[:n]), tau=0.05, prev_p=p).p_value
        rejected += p <= 0.05
    assert rejected / sims < 0.08  # 0.05 + Monte Carlo slack


def test_msprt_detects_real_effect_and_running_min():
    rng = np.random.default_rng(8)
    a, b = rng.random(5000) < 0.5, rng.random(5000) < 0.58
    res = msprt(arm_stats(a), arm_stats(b), tau=0.05)
    assert res.decision == "b_better" and res.ci_low > 0
    assert msprt(arm_stats(a[:50]), arm_stats(b[:50]), tau=0.05, prev_p=0.01).p_value <= 0.01


def test_srm():
    assert srm_pvalue([5000, 5050]) > 0.5
    assert srm_pvalue([5000, 5600]) < 1e-6
    assert srm_pvalue([3000, 1000], [3, 1]) > 0.5


def test_assignment_sticky_and_balanced():
    assert assign_variant("e", "user-1", ["a", "b"]) == assign_variant("e", "user-1", ["a", "b"])
    picks = [assign_variant("exp", f"u{i}", ["a", "b"]) for i in range(20000)]
    assert abs(picks.count("a") / 20000 - 0.5) < 0.015
    w = [assign_variant("exp2", f"u{i}", ["a", "b"], [9, 1]) for i in range(20000)]
    assert abs(w.count("b") / 20000 - 0.1) < 0.01


def test_sample_sizes():
    # classic textbook value: 0.10 -> 0.12, alpha .05, power .8 ~ 3,841 per arm
    assert abs(two_prop_sample_size(0.10, 0.02) - 3841) < 15
    assert paired_sample_size(0.3, 0.03) == math.ceil(((1.6448536 + 0.8416212) * 0.3 / 0.03) ** 2)


def test_kappa_and_agreement():
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
    rep = agreement_report([1, 1, 0, 1], [1, 0, 0, 1])
    assert rep["confusion"] == {"tp": 2, "tn": 1, "fp": 1, "fn": 0}


def test_ppi_is_unbiased_where_judge_is_not():
    rng = np.random.default_rng(9)
    ests, judge_only = [], []
    for _ in range(400):
        y = (rng.random(3000) < 0.8).astype(float)
        f = np.where(y == 1, rng.random(3000) > 0.05, rng.random(3000) < 0.3).astype(float)
        idx = rng.choice(3000, 150, replace=False)
        m = np.zeros(3000, bool)
        m[idx] = True
        ests.append(ppi_mean(f[~m], f[m], y[m]).estimate)
        judge_only.append(f.mean())
    assert np.mean(ests) == pytest.approx(0.8, abs=0.005)
    assert np.mean(judge_only) - 0.8 == pytest.approx(0.8 * 0.95 + 0.2 * 0.3 - 0.8, abs=0.005)
