import json
from datetime import datetime, timezone
from urllib.request import Request, urlopen

import numpy as np
from scipy.stats import chi2, norm

start = int(datetime(2016, 11, 1, tzinfo=timezone.utc).timestamp())
end = int(datetime(2018, 11, 1, tzinfo=timezone.utc).timestamp())
url = f"https://query1.finance.yahoo.com/v8/finance/chart/AAPL?period1={start}&period2={end}&interval=1d"
with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as response:
    prices = json.load(response)["chart"]["result"][0]["indicators"]["quote"][0]["close"]

x = np.diff(np.log(prices))
n = x.size
mean = x.mean()
s = x.std(ddof=1)
v, alpha, beta, m = 1_000_000, 0.97, 0.02, 125_000
z = norm.ppf(1 - alpha)
tails = [beta / 2, 1 - beta / 2]

def var(mu, sigma):
    return -v * np.expm1(mu + sigma * z)

empirical = np.quantile(-v * np.expm1(x), alpha, method="inverted_cdf")
sigma_ci = s * np.sqrt((n - 1) / chi2.ppf(tails[::-1], n - 1))
print("n, mean, variance, sd", n, mean, s**2, s)
print("Empirical VaR", round(empirical, 2))
print("Normal VaR and 98% CI", round(var(mean, s), 2), var(mean, sigma_ci).round(2))

rng = np.random.default_rng(731)
sigma = s * np.sqrt((n - 1) / rng.chisquare(n - 1, m))
mu = rng.normal(mean, sigma / np.sqrt(n))
y = var(mu, sigma)
ci = np.quantile(y, tails, method="inverted_cdf")
print("Simulated mean VaR and 98% CI", round(y.mean(), 2), ci.round(2))
