# Signal or Noise? Random Matrix Theory in Financial Markets

Markowitz portfolio optimisation needs a covariance matrix. In practice the number of
assets `N` and the number of observations `T` are of the same order, so the sample
correlation matrix is badly contaminated by noise, and optimising against it overfits.

Random Matrix Theory gives a test. If the entries were pure noise, the eigenvalues would
follow the Marchenko–Pastur law and fall inside `[λ₋, λ₊]` with `λ± = (1 ± √α)²`,
`α = N/T`. Anything above `λ₊` cannot be explained by noise.

This repository reproduces and extends a first-year research project (Imperial College
London, M1R).

## Run

```bash
pip install -r requirements.txt
python rmt_01_mp_verification.py       # MP law + simulated Wishart check
python rmt_02_sp500_application.py     # real data, cleaning, portfolio test
python rmt_03_figures.py               # figures
```

## Tests

```bash
pytest
```

24 tests, synthetic data only, no network, under a second. They check the claims the
project rests on rather than chasing coverage: that the MP density integrates to one
over its support, that pure noise stays inside the band while a planted common factor
escapes it, that eigenvalue clipping returns a valid positive semi-definite correlation
matrix, and that the minimum-variance weights reduce to the closed form when the assets
are uncorrelated.

## 1. The noise benchmark

Simulating `X ∈ ℝ^{2000×500}` with i.i.d. standard normal entries and forming
`C = XᵀX / T` (`α = 0.25`): **99.8%** of eigenvalues land inside the predicted support
`[0.250, 2.250]`, and the empirical density tracks the MP curve.

The band widens with `α` — at `α = 1` it spans `[0, 4]` — so the harder the estimation
problem, the less of the spectrum is distinguishable from noise.

## 2. Real correlations

30 S&P 500 stocks across 6 sectors (Tech, Finance, Healthcare, Energy, Consumer,
Industrial), daily log-returns, 2023-01-05 to 2025-12-31. `N = 30`, `T = 750`,
`α = 0.040`, so `λ₊ = 1.44`.

**4 eigenvalues sit above the bound**: `8.77, 3.43, 3.12, 1.76`. Everything else is
consistent with noise.

The eigenvectors say what those four are:

| | interpretation | evidence |
|---|---|---|
| `v₁` (λ=8.77) | market factor | **100%** of loadings share one sign; explains 29% of total variance |
| `v₂` (λ=3.43) | sector factor | Consumer (+0.25) against Tech (−0.18) |
| `v₃` (λ=3.12) | sector factor | Tech (+0.22) against Energy (−0.31) |
| `v₄` (λ=1.76) | sector factor | Finance (+0.31) against Tech (−0.22) |

## 3. Cleaning, and whether it helps

Eigenvalue clipping keeps the `k` signal eigenvalues and collapses the noise bulk to a
single constant chosen to preserve the trace:

```
C_clean = Σ_{i≤k} λᵢ vᵢvᵢᵀ  +  σ̃² Σ_{i>k} vᵢvᵢᵀ
```

The poster stopped here. The obvious next question is whether the cleaned matrix
actually builds a better portfolio, so this repo adds a rolling out-of-sample test:
250-day estimation window, 21-day holding period, minimum-variance weights.

| portfolio | realised annualised volatility |
|---|---|
| equal weight | 15.28% |
| min-variance, raw correlation | 12.68% |
| min-variance, RMT-cleaned | **12.56%** |

Cleaning helps, but only by about 1% relative. **That is the honest result, and the
reason is instructive:** with `N = 30` and a 250-day window, `α ≈ 0.12`, so the noise
bulk is narrow and there is not much to clean. The benefit of RMT cleaning grows with
`α` — it matters when the number of assets approaches the number of observations, which
is exactly the regime real portfolios live in.

## Known limitations

- The MP law assumes i.i.d. entries. Real returns are fat-tailed and autocorrelated. The
  bound still works because eigenvalue statistics depend on global properties of the
  distribution rather than its details (random matrix universality), but this is an
  empirical argument, not a proof for this data.
- 30 stocks chosen to span sectors, not a full index — survivorship and selection both
  apply.
- Clipping to a single constant is the crudest cleaning scheme. Ledoit–Wolf shrinkage and
  factor-model cleaning are the natural comparisons and are not implemented here.
- The portfolio test is long-only-agnostic and unconstrained, so weights can be large and
  negative; no transaction costs.

## References

- Marchenko & Pastur (1967), *Distribution of eigenvalues for some sets of random matrices*
- Laloux, Cizeau, Bouchaud & Potters (1999), *Noise dressing of financial correlation matrices*, PRL 83(7)
- Plerou et al. (2002), *Random matrix approach to cross correlations in financial data*, PRE 65(6)
- Markowitz (1952), *Portfolio Selection*, J. Finance 7(1)
