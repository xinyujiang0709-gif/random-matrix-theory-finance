"""
Stage 2: apply the MP bound to a real S&P 500 correlation matrix, interpret the
signal eigenvectors, clean the matrix by eigenvalue clipping, and test whether
the cleaned matrix actually builds a better minimum-variance portfolio.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, yfinance as yf, pickle
from rmt_01_mp_verification import mp_bounds

TICKERS = ['AAPL', 'ABT', 'AMZN', 'BA', 'BAC', 'C', 'CAT', 'COP', 'COST', 'CVX',
           'EOG', 'GE', 'GOOGL', 'GS', 'HON', 'JNJ', 'JPM', 'KO', 'META', 'MMM',
           'MRK', 'MSFT', 'PEP', 'PFE', 'PG', 'SLB', 'UNH', 'WFC', 'WMT', 'XOM']
SECTORS = ['Tech', 'Healthcare', 'Tech', 'Industrial', 'Finance', 'Finance',
           'Industrial', 'Energy', 'Consumer', 'Energy', 'Energy', 'Industrial',
           'Tech', 'Finance', 'Industrial', 'Healthcare', 'Finance', 'Consumer',
           'Tech', 'Industrial', 'Healthcare', 'Tech', 'Consumer', 'Healthcare',
           'Consumer', 'Energy', 'Healthcare', 'Finance', 'Consumer', 'Energy']
T_WINDOW = 750


def load_logreturns(start='2021-06-01', end='2026-01-01'):
    px = yf.download(TICKERS, start=start, end=end, progress=False, auto_adjust=True)['Close']
    return np.log(px[TICKERS] / px[TICKERS].shift(1)).dropna()


def clean_correlation(C, k):
    """Eigenvalue clipping: keep the k signal eigenvalues, replace the noise bulk
    by a single constant chosen so the trace (total variance) is preserved."""
    ev, V = np.linalg.eigh(C)
    ev, V = ev[::-1], V[:, ::-1]
    noise_avg = ev[k:].mean()
    ev_clean = np.concatenate([ev[:k], np.full(len(ev) - k, noise_avg)])
    Cc = V @ np.diag(ev_clean) @ V.T
    d = np.sqrt(np.diag(Cc))                 # renormalise to unit diagonal
    return Cc / np.outer(d, d)


def min_variance_weights(Sigma):
    inv = np.linalg.pinv(Sigma)
    one = np.ones(len(Sigma))
    w = inv @ one
    return w / w.sum()


if __name__ == '__main__':
    lr = load_logreturns()
    window = lr.iloc[-T_WINDOW:]
    N, T = window.shape[1], window.shape[0]
    alpha = N / T
    lo, hi = mp_bounds(alpha)

    z = (window - window.mean()) / window.std(ddof=1)
    C = np.corrcoef(z.values, rowvar=False)
    ev, V = np.linalg.eigh(C)
    ev, V = ev[::-1], V[:, ::-1]
    k = int((ev > hi).sum())

    print(f'S&P 500 subset: N={N} stocks, T={T} days, '
          f'{window.index[0].date()} to {window.index[-1].date()}')
    print(f'alpha = {alpha:.3f},  MP support [{lo:.3f}, {hi:.3f}]')
    print(f'signal eigenvalues above lambda_+ : {k}')
    print(f'  {np.round(ev[:k], 3)}')
    print(f'largest eigenvalue explains {ev[0]/N:.1%} of total variance')

    # --- interpret the signal eigenvectors ---
    sec = np.array(SECTORS)
    print('\neigenvector interpretation:')
    same_sign = np.abs(np.sign(V[:, 0]).sum()) / N
    print(f'  v1: {same_sign:.0%} of loadings share one sign  -> market factor')
    for i in range(1, k):
        load = pd.Series(V[:, i], index=sec)
        by_sec = load.groupby(level=0).mean().sort_values()
        top, bot = by_sec.index[-1], by_sec.index[0]
        print(f'  v{i+1}: {bot} ({by_sec.iloc[0]:+.2f}) vs {top} ({by_sec.iloc[-1]:+.2f})'
              f'  -> sector factor')

    # --- clean the matrix ---
    C_clean = clean_correlation(C, k)
    print(f'\ncleaning: kept {k} eigenvalues, collapsed {N-k} noise modes to a constant')
    print(f'  off-diagonal mean |corr|  raw {np.abs(C[~np.eye(N,dtype=bool)]).mean():.4f}'
          f'  -> cleaned {np.abs(C_clean[~np.eye(N,dtype=bool)]).mean():.4f}')

    # --- does cleaning actually help? rolling out-of-sample min-variance test ---
    print('\nout-of-sample minimum-variance test (250d estimation, 21d holding, rolling):')
    rets = lr.values
    dates = lr.index
    res = {'raw': [], 'clean': [], 'equal': []}
    est, hold = 250, 21
    for s in range(0, len(rets) - est - hold, hold):
        tr = rets[s:s + est]
        te = rets[s + est:s + est + hold]
        sd = tr.std(axis=0, ddof=1)
        Ctr = np.corrcoef(tr, rowvar=False)
        kk = int((np.linalg.eigvalsh(Ctr)[::-1] > mp_bounds(N / est)[1]).sum())
        kk = max(kk, 1)
        for tag, corr in [('raw', Ctr), ('clean', clean_correlation(Ctr, kk))]:
            Sig = corr * np.outer(sd, sd)
            w = min_variance_weights(Sig)
            res[tag].append(te @ w)
        res['equal'].append(te @ (np.ones(N) / N))

    print(f'  {"portfolio":<10} | {"realised ann. vol":>18}')
    for tag in ['raw', 'clean', 'equal']:
        r = np.concatenate(res[tag])
        print(f'  {tag:<10} | {r.std(ddof=1)*np.sqrt(252):>17.2%}')

    pickle.dump({'ev': ev, 'V': V, 'C': C, 'C_clean': C_clean, 'k': k,
                 'alpha': alpha, 'lo': lo, 'hi': hi, 'N': N, 'T': T,
                 'sectors': sec, 'tickers': np.array(TICKERS),
                 'oos': {t: np.concatenate(v) for t, v in res.items()}},
                open('rmt_real.pkl', 'wb'))
    print('\nsaved rmt_real.pkl')
