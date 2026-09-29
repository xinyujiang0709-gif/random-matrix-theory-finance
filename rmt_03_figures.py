"""Stage 3: figures."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pickle, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rmt_01_mp_verification import mp_density, mp_bounds

sim = pickle.load(open('rmt_sim.pkl', 'rb'))
real = pickle.load(open('rmt_real.pkl', 'rb'))
ev, V, k = real['ev'], real['V'], real['k']
N, hi, lo, alpha = real['N'], real['hi'], real['lo'], real['alpha']
sec = real['sectors']

BLUE, DARK, RED = '#b7c9e2', '#1f4e79', '#c0392b'
fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.4))

# 1: simulated Wishart vs MP theory
a = ax[0]
evs, al = sim['ev_sim'], sim['alpha_sim']
a.hist(evs, bins=60, density=True, color=BLUE, edgecolor='white', linewidth=.4,
       label='simulated eigenvalues')
xs = np.linspace(*mp_bounds(al), 500)
a.plot(xs, mp_density(xs, al), color=DARK, lw=2, label='Marchenko-Pastur density')
a.set_xlabel('eigenvalue'); a.set_ylabel('density')
a.set_title(f'Pure noise matches MP theory (N=500, T=2000)', fontsize=11, weight='bold')
a.legend(fontsize=8, frameon=False)
a.spines[['top', 'right']].set_visible(False)

# 2: real eigenvalues vs the noise band
a = ax[1]
a.hist(ev, bins=40, color=BLUE, edgecolor='white', linewidth=.4, label='S&P 500 eigenvalues')
a.axvline(hi, color=DARK, lw=2, ls='--', label=f'$\\lambda_+$ = {hi:.2f}')
a.axvline(lo, color=DARK, lw=1.2, ls=':', label=f'$\\lambda_-$ = {lo:.2f}')
for i in range(k):
    a.axvline(ev[i], color=RED, lw=1.6, alpha=.85)
a.text(ev[0], a.get_ylim()[1] * .55, f'  $\\lambda_1$={ev[0]:.2f}\n  market factor',
       color=RED, fontsize=8, va='center')
a.set_xlabel('eigenvalue'); a.set_ylabel('count')
a.set_title(f'{k} eigenvalues sit above the noise bound', fontsize=11, weight='bold')
a.legend(fontsize=8, frameon=False)
a.spines[['top', 'right']].set_visible(False)

# 3: eigenvector loadings of v1 and v2, coloured by sector
a = ax[2]
order = np.argsort(sec)
palette = {s: c for s, c in zip(sorted(set(sec)),
           ['#c0392b', '#1f4e79', '#7a9cc6', '#e08a3c', '#4c8c6a', '#8e6bab'])}
a.scatter(V[order, 0], V[order, 1], c=[palette[s] for s in sec[order]], s=60,
          edgecolor='white', linewidth=.6)
for s, c in palette.items():
    a.scatter([], [], c=c, label=s, s=50)
a.axhline(0, color='#999', lw=.8); a.axvline(0, color='#999', lw=.8)
a.set_xlabel('$v_1$ loading  (market factor)')
a.set_ylabel('$v_2$ loading  (sector factor)')
a.set_title('Signal eigenvectors separate by sector', fontsize=11, weight='bold')
a.legend(fontsize=7, frameon=False, ncol=2)
a.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('rmt_result.png', dpi=160, bbox_inches='tight')
print('saved rmt_result.png')

# second figure: does cleaning help out of sample?
oos = real['oos']
fig2, a = plt.subplots(figsize=(7.2, 4.4))
labels = {'equal': 'equal weight', 'raw': 'min-var, raw correlation',
          'clean': 'min-var, RMT-cleaned'}
vols = {t: oos[t].std(ddof=1) * np.sqrt(252) for t in ['equal', 'raw', 'clean']}
bars = a.bar([labels[t] for t in ['equal', 'raw', 'clean']],
             [vols[t] for t in ['equal', 'raw', 'clean']],
             color=[BLUE, '#7a9cc6', RED], width=.55)
for b_, t in zip(bars, ['equal', 'raw', 'clean']):
    a.text(b_.get_x() + b_.get_width() / 2, vols[t] + .0015, f'{vols[t]:.2%}',
           ha='center', fontsize=11, weight='bold')
a.set_ylabel('realised out-of-sample annualised volatility')
a.set_title('Cleaning lowers realised risk, but only modestly at $\\alpha$=0.12',
            fontsize=11, weight='bold')
a.set_ylim(0, max(vols.values()) * 1.18)
a.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig('rmt_portfolio.png', dpi=160, bbox_inches='tight')
print('saved rmt_portfolio.png')
print({t: f'{v:.2%}' for t, v in vols.items()})
