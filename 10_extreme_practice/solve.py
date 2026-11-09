import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genextreme, genpareto, norm

start = int(pd.Timestamp('2011-11-01', tz='UTC').timestamp())
end = int(pd.Timestamp('2021-12-30', tz='UTC').timestamp())
url = f'https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC?period1={start}&period2={end}&interval=1d'
with urlopen(Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=30) as response:
    data = json.load(response)['chart']['result'][0]
dates = pd.to_datetime(data['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
prices = pd.Series(data['indicators']['quote'][0]['close'], index=dates).dropna().loc['2011-11-01':'2021-12-28']
returns = np.log(prices).diff().dropna()
assert len(prices) == 2556 and len(returns) == 2555
losses = -1_000_000 * returns.to_numpy()
alpha = 0.99 + 0.000099 * np.arange(101)
historical = np.quantile(losses, alpha, method='inverted_cdf')
u = np.quantile(losses, 0.95, method='inverted_cdf')

training = returns.loc[:'2021-11-01'].to_numpy()
mu = training[:100].mean()
variance = training[:100].var(ddof=1)
for value in training[100:]:
    error = value - mu
    variance = 0.97 * variance + 0.03 * error * error
    mu = 0.97 * mu + 0.03 * value
normal = 1_000_000 * (-mu + np.sqrt(variance) * norm.ppf(alpha))

gev = {}
gev_parameters = {}
for n in (73, 35):
    maxima = (losses / 10_000).reshape(-1, n).max(axis=1)
    parameters = genextreme.fit(maxima)
    gev_parameters[n] = parameters
    gev[n] = 10_000 * genextreme.ppf(alpha ** n, *parameters)

excess = (losses[losses > u] - u) / 10_000
xi, location, beta = genpareto.fit(excess, floc=0)
gp = u + 10_000 * genpareto.ppf(1 - (1 - alpha) / 0.05, xi, loc=location, scale=beta)

print(f'Prices: {len(prices)} ({prices.index[0].date()} to {prices.index[-1].date()}); returns: {len(returns)}')
print(f'EWMA through {returns.loc[:"2021-11-01"].index[-1].date()}: mu={mu:.10f}, sigma={np.sqrt(variance):.10f}')
print(f'Threshold={u:.6f}, exceedances={len(excess)}, empirical F(u)={np.mean(losses <= u):.9f}')
for n, (c, location, scale) in gev_parameters.items():
    print(f'GEV n={n}: c={c:.9f}, xi={-c:.9f}, location=${location * 10000:.4f}, scale=${scale * 10000:.4f}')
print(f'GP: xi={xi:.9f}, beta=${beta * 10000:.4f}')
for label, values in [('Empirical', historical), ('Normal/EWMA', normal), ('GEV n=73', gev[73]), ('GEV n=35', gev[35]), ('GP', gp)]:
    print(f'{label}: VaR(0.9999)=${values[-1]:,.2f}')

plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9})
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, layout='constrained')
fig.get_layout_engine().set(w_pad=0.22, wspace=0.12)
series = [
    ('1. Empirical', [('Empirical', historical, '#1b4965')]),
    ('2. Normal / EWMA', [('Normal / EWMA', normal, '#b15e36')]),
    ('3. GEV block maxima', [('n = 73', gev[73], '#3b6b55'), ('n = 35', gev[35], '#744a88')]),
    ('4. Generalized Pareto', [('GP', gp, '#af474b')]),
]
for ax, (title, lines) in zip(axes.flat, series):
    for label, values, color in lines:
        ax.plot(alpha, values / 1000, color=color, linewidth=2, label=label, drawstyle='steps-post' if label == 'Empirical' else 'default')
        ax.scatter(alpha[-1], values[-1] / 1000, color=color, s=18, zorder=3)
    ax.set_title(title, loc='left')
    ax.grid(True, color='#d5dce0', linewidth=0.7)
    ax.set_xlim(0.99, 0.9999)
    ax.set_ylim(0, 155)
    ax.set_xticks([0.990, 0.993, 0.996, 0.9999], ['.990', '.993', '.996', '.9999'])
    ax.legend(frameon=False, loc='upper left', fontsize=9)
for ax in axes[:, 0]:
    ax.set_ylabel('Daily VaR ($1,000s)')
for ax in axes[1, :]:
    ax.set_xlabel('Confidence level α')
output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('var_curves.png')
fig.savefig(output, dpi=220, facecolor='white')

