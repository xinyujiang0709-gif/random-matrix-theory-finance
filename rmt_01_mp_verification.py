"""
Stage 1: the Marchenko-Pastur law and a numerical check.

A Wishart matrix built from pure noise has a known limiting eigenvalue density.
Anything outside [lambda_-, lambda_+] cannot be explained by noise alone.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pickle

rng = np.random.default_rng(0)


def mp_bounds(alpha):
    """Edges of the Marchenko-Pastur support for aspect ratio alpha = N/T."""
    return (1 - np.sqrt(alpha)) ** 2, (1 + np.sqrt(alpha)) ** 2


def mp_density(lam, alpha):
    """MP density rho(lambda); zero outside the support."""
    lo, hi = mp_bounds(alpha)
    out = np.zeros_like(lam, dtype=float)
    m = (lam > lo) & (lam < hi)
    out[m] = np.sqrt((hi - lam[m]) * (lam[m] - lo)) / (2 * np.pi * alpha * lam[m])
    return out


def wishart_eigenvalues(N, T, seed=0):
    """Eigenvalues of C = X'X / T for X with i.i.d. standardised entries."""
    g = np.random.default_rng(seed)
    X = g.standard_normal((T, N))
    C = X.T @ X / T
    return np.linalg.eigvalsh(C)[::-1]


if __name__ == '__main__':
    N, T = 500, 2000
    alpha = N / T
    lo, hi = mp_bounds(alpha)
    ev = wishart_eigenvalues(N, T, seed=0)

    inside = ((ev >= lo) & (ev <= hi)).mean()
    print(f'simulated Wishart: N={N}, T={T}, alpha={alpha:.2f}')
    print(f'  MP support            : [{lo:.3f}, {hi:.3f}]')
    print(f'  empirical eigenvalues : [{ev.min():.3f}, {ev.max():.3f}]')
    print(f'  fraction inside support: {inside:.3%}')

    print('\nnoise band widens as alpha grows (harder to separate signal):')
    for a in [0.1, 0.25, 0.5, 1.0]:
        l, h = mp_bounds(a)
        print(f'  alpha={a:<5} support [{l:.3f}, {h:.3f}]  width {h-l:.3f}')

    pickle.dump({'ev_sim': ev, 'alpha_sim': alpha}, open('rmt_sim.pkl', 'wb'))
    print('\nsaved rmt_sim.pkl')
