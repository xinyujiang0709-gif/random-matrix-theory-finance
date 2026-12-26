"""
Tests for the Marchenko-Pastur noise bound and the eigenvalue-clipping cleaner.

These run on synthetic data only: no network, no market data, a few seconds.
The point is to check the claims the project actually makes, not to hit a
coverage number.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rmt_01_mp_verification import mp_bounds, mp_density, wishart_eigenvalues
from rmt_02_sp500_application import clean_correlation, min_variance_weights


# ----------------------------------------------------------------- MP bounds
def test_bounds_collapse_to_one_when_data_is_free():
    """alpha -> 0 means infinitely many observations per variable: no noise spread."""
    lo, hi = mp_bounds(0.0)
    assert lo == pytest.approx(1.0)
    assert hi == pytest.approx(1.0)


def test_lower_bound_touches_zero_at_alpha_one():
    lo, hi = mp_bounds(1.0)
    assert lo == pytest.approx(0.0)
    assert hi == pytest.approx(4.0)


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.25, 0.5, 0.9])
def test_band_widens_with_alpha(alpha):
    """More variables per observation -> wider noise band -> harder to call a signal."""
    lo, hi = mp_bounds(alpha)
    assert 0.0 <= lo < 1.0 < hi
    lo2, hi2 = mp_bounds(alpha / 2)
    assert (hi - lo) > (hi2 - lo2)


# ---------------------------------------------------------------- MP density
def test_density_integrates_to_one_over_its_support():
    alpha = 0.25
    lo, hi = mp_bounds(alpha)
    lam = np.linspace(lo, hi, 200_001)
    mass = np.trapezoid(mp_density(lam, alpha), lam)
    assert mass == pytest.approx(1.0, abs=2e-3)


def test_density_is_zero_outside_the_support():
    alpha = 0.25
    lo, hi = mp_bounds(alpha)
    outside = np.array([lo - 0.1, lo - 1e-9, hi + 1e-9, hi + 0.1])
    assert np.all(mp_density(outside, alpha) == 0.0)


def test_density_is_never_negative():
    alpha = 0.4
    lo, hi = mp_bounds(alpha)
    lam = np.linspace(max(lo - 0.5, 1e-6), hi + 0.5, 5000)
    assert np.all(mp_density(lam, alpha) >= 0.0)


# --------------------------------------------------------- Wishart behaviour
def test_same_seed_gives_identical_eigenvalues():
    """Reproducibility: the figures in the README have to be re-creatable."""
    a = wishart_eigenvalues(80, 400, seed=11)
    b = wishart_eigenvalues(80, 400, seed=11)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_give_different_eigenvalues():
    a = wishart_eigenvalues(80, 400, seed=11)
    b = wishart_eigenvalues(80, 400, seed=12)
    assert not np.allclose(a, b)


def test_eigenvalues_come_back_sorted_descending():
    ev = wishart_eigenvalues(60, 300, seed=3)
    assert np.all(np.diff(ev) <= 1e-12)


def test_pure_noise_stays_inside_the_mp_band():
    """
    The central claim: with no signal present, essentially every eigenvalue
    falls inside [lambda_-, lambda_+]. If this fails, the bound is useless.
    """
    N, T = 200, 1000
    ev = wishart_eigenvalues(N, T, seed=0)
    lo, hi = mp_bounds(N / T)
    inside = ((ev >= lo * 0.98) & (ev <= hi * 1.02)).mean()
    assert inside > 0.99


def test_a_planted_common_factor_escapes_the_band():
    """
    The converse: inject one market-wide factor and the top eigenvalue must
    rise above lambda_+. A bound that never fires would also pass the test above.
    """
    rng = np.random.default_rng(5)
    N, T = 100, 600
    common = rng.standard_normal((T, 1))
    X = 0.7 * common + 0.7 * rng.standard_normal((T, N))
    X = (X - X.mean(0)) / X.std(0, ddof=1)
    ev = np.linalg.eigvalsh(np.corrcoef(X, rowvar=False))[::-1]
    _, hi = mp_bounds(N / T)
    assert ev[0] > hi
    assert ev[1] < hi          # only one factor was planted


# ------------------------------------------------------- eigenvalue clipping
def _noisy_correlation(N=40, T=200, seed=7, n_factors=2):
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((T, n_factors))
    load = rng.standard_normal((n_factors, N))
    X = f @ load + 2.0 * rng.standard_normal((T, N))
    return np.corrcoef(X, rowvar=False)


def test_cleaning_keeps_a_valid_correlation_matrix():
    C = _noisy_correlation()
    Cc = clean_correlation(C, k=2)
    np.testing.assert_allclose(np.diag(Cc), 1.0, atol=1e-10)
    np.testing.assert_allclose(Cc, Cc.T, atol=1e-10)
    assert np.all(np.abs(Cc) <= 1.0 + 1e-10)


def test_cleaning_leaves_the_matrix_positive_semidefinite():
    C = _noisy_correlation()
    ev = np.linalg.eigvalsh(clean_correlation(C, k=2))
    assert ev.min() > -1e-10


def test_cleaning_compresses_the_noise_bulk():
    """
    Clipping flattens the sub-threshold eigenvalues to a single constant, but
    the final renormalisation back to a unit diagonal re-spreads them a little.
    So the bulk comes out much tighter than it went in, not exactly flat.
    """
    C = _noisy_correlation()
    k = 2
    before = np.ptp(np.linalg.eigvalsh(C)[::-1][k:])
    after = np.ptp(np.linalg.eigvalsh(clean_correlation(C, k))[::-1][k:])
    assert after < before / 2


def test_bulk_is_exactly_flat_before_renormalisation():
    """
    Pin the above down: without the unit-diagonal rescaling the clipped bulk is
    a single repeated eigenvalue. This is what the renormalisation then disturbs.
    """
    C = _noisy_correlation()
    k = 2
    ev, V = np.linalg.eigh(C)
    ev, V = ev[::-1], V[:, ::-1]
    ev_clean = np.concatenate([ev[:k], np.full(len(ev) - k, ev[k:].mean())])
    Cc_unscaled = V @ np.diag(ev_clean) @ V.T
    bulk = np.linalg.eigvalsh(Cc_unscaled)[::-1][k:]
    assert np.ptp(bulk) < 1e-8


def test_cleaning_shrinks_off_diagonal_noise():
    """
    Cleaning should pull spurious pairwise correlation toward zero. Compare
    against a matrix built from genuinely independent columns.
    """
    rng = np.random.default_rng(1)
    N, T = 40, 120
    X = rng.standard_normal((T, N))          # no factor at all
    C = np.corrcoef(X, rowvar=False)
    off = ~np.eye(N, dtype=bool)
    before = np.abs(C[off]).mean()
    after = np.abs(clean_correlation(C, k=1)[off]).mean()
    assert after < before


# -------------------------------------------------- minimum-variance weights
def test_weights_sum_to_one():
    C = _noisy_correlation()
    w = min_variance_weights(C)
    assert w.sum() == pytest.approx(1.0)


def test_identity_covariance_gives_the_equal_weight_portfolio():
    N = 10
    w = min_variance_weights(np.eye(N))
    np.testing.assert_allclose(w, np.full(N, 1.0 / N), atol=1e-12)


def test_uncorrelated_assets_are_weighted_by_inverse_variance():
    """Closed form: with a diagonal Sigma, w_i is proportional to 1 / sigma_i^2."""
    sd = np.array([0.1, 0.2, 0.4])
    Sigma = np.diag(sd ** 2)
    expected = (1 / sd ** 2) / (1 / sd ** 2).sum()
    np.testing.assert_allclose(min_variance_weights(Sigma), expected, rtol=1e-10)


def test_min_variance_beats_equal_weight_in_sample():
    """Sanity: the optimiser should at least win on the data it was fitted to."""
    rng = np.random.default_rng(2)
    N, T = 15, 600
    sd = rng.uniform(0.05, 0.5, N)
    X = rng.standard_normal((T, N)) * sd
    Sigma = np.cov(X, rowvar=False)
    w_mv = min_variance_weights(Sigma)
    w_eq = np.full(N, 1.0 / N)
    assert w_mv @ Sigma @ w_mv < w_eq @ Sigma @ w_eq
