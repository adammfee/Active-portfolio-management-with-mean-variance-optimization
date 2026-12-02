from scipy.optimize import linprog, minimize
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pricesFile = "StockHistory.csv"
benchmarkFile = "SP500.csv"
analystFile = None
benchmark = "SPX"

inSampleFraction = 0.60
rollingWindow = 36
rebalanceEvery = 3
riskAversion = 20
longShortBound = 0.10
maxLongOnlyWeight = 0.15 ## justify/choose

## DATA

def loadReturns(path):
    prices = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()

    if benchmarkFile:
        spx = pd.read_csv(benchmarkFile, index_col=0, parse_dates=True).iloc[:, 0]
        spx = pd.to_numeric(spx, errors="coerce")
        spx.index = spx.index.to_period("M")
        months = prices.index.to_period("M")
        prices[benchmark] = spx.reindex(months).values
        missing = prices.index[prices[benchmark].isna()]

        if len(missing):
            raise ValueError(f"S&P 500 has no value for: {[d.strftime('%Y-%m') for d in missing]}")
        
    prices = prices.replace(r"[$, \s]", "", regex=True).apply(pd.to_numeric, errors="coerce")
    if prices.isna().any().any():
        bad = prices.columns[prices.isna().any()].tolist()
        for i in prices:
            print(prices[i])
        raise ValueError(f"missing or unreadable prices in: {bad}")
        
    returns = prices.pct_change().dropna()
    stocks = returns.drop(columns=[benchmark])
    bench = returns[benchmark]
    return stocks, bench
    

## ESTIMATION

def estimateBetas(stocks, bench):
    varM = bench.var()
    return np.array([stocks[c].cov(bench) / varM for c in stocks.columns])

def estimateCovariance(stocks):
    return stocks.cov().values

def momentumAlpha(stocks, lookback=12, skip=1):
    window = stocks.iloc[-lookback:len(stocks) - skip]
    cumulative = (1 + window).prod() - 1
    return (cumulative / (lookback - skip)).values

def analystAlpha(path, tickers):
    targets = pd.read_csv(path, index_col=0).iloc[:, 0]
    return (targets.reindex(tickers) / 12).values

def estimate(stocks, bench):
    V = estimateCovariance(stocks)
    beta = estimateBetas(stocks, bench)
    if analystFile:
        alpha = analystAlpha(analystFile, stocks.columns)
    else:
        alpha = momentumAlpha(stocks)
    return alpha, V, beta


## OPTIMIZATION

def optimize(alpha, V, beta, model):
    n = len(alpha)
    if model == "long-only":
        bounds = [(0, maxLongOnlyWeight)] * n
        toWeights = lambda z: z
        start = np.ones(n) / n
        extra = []
    elif model == "long-short":
        bounds = [(-longShortBound, longShortBound)] * n
        toWeights = lambda z: z
        start = np.ones(n) / n
        extra = []
    elif model == "130/30":
        bounds = [(0, 0.15)] * n + [(0, 0.10)] * n
        toWeights = lambda z: z[:n] - z[n:]
        start = np.concatenate([np.ones(n) / n, np.zeros(n)])
        extra = [
            {"type": "ineq", "fun": lambda z: 1.30 - z[:n].sum()},  # longs
            {"type": "ineq", "fun": lambda z: 0.30 - z[n:].sum()},  # shorts
        ]
    else:
        raise ValueError(f"unkown model {model!r}")
    
    def objective(z):
        x = toWeights(z)
        return -(alpha @ x - 0.5 * riskAversion * x @ V @ x)

    constraints = [
        {"type": "eq", "fun": lambda z: toWeights(z).sum() - 1},  # fully invested
        {"type": "eq", "fun": lambda z: beta @ toWeights(z) - 1}, # beta = 1
    ] + extra

    result = minimize(objective, start, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 1000, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"{model}: {result.message}")
    return toWeights(result.x)


## BACKTESTS

def staticBacktest(stocks, bench, model):
    split = int(len(stocks) * inSampleFraction)
    alpha, V, beta = estimate(stocks.iloc[:split], bench.iloc[:split])
    x = optimize(alpha, V, beta, model)
    outOfSample = stocks.iloc[split:] @ x
    return outOfSample, x

def rollingBacktest(stocks, bench, model):
    split = int(len(stocks) * inSampleFraction)
    portfolioReturns = []
    x = None
    for t in range(split, len(stocks)):
        if (t - split) % rebalanceEvery == 0:
            start = max(0, t - rollingWindow)
            alpha, V, beta = estimate(stocks.iloc[start:t], bench.iloc[start:t])
            x = optimize(alpha, V, beta, model)
        portfolioReturns.append(stocks.iloc[t] @ x)
    return pd.Series(portfolioReturns, index=stocks.index[split:])


## PERFORMANCE

def summarize(returns, benchReturns):
    active = returns - benchReturns
    value = (1 + returns).cumprod()
    return {
        "annual return": (1 + returns).prod() ** (12 / len(returns)) - 1,
        "annual volatility": returns. std() * np.sqrt(12),
        "Sharpe (rf=0)": returns.mean() / returns.std() * np.sqrt(12),
        "tracking error": active.std() * np.sqrt(12),
        "information ratio": active.mean() / active.std() * np.sqrt(12),
        "max drawdown": (value / value.cummax() - 1).min(),
        "final value of $1": value.iloc[-1],
    }

def plotValues(series, title, filename):
    plt.figure(figsize=(9, 5))
    for name, r in series.items():
        plt.plot((1 + r).cumprod(), label=name, lw=2.5 if name == benchmark else 1.8)
    plt.title(title)
    plt.ylabel("Value of $1")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=160)
    plt.close()


## MAIN

if __name__ == "__main__":
    stocks, bench = loadReturns(pricesFile)
    split = int(len(stocks) * inSampleFraction)
    benchOut = bench.iloc[split:]
    models = ["long-only", "long-short", "130/30"]

    print (f"{stocks.shape[1]} stocks, {len(stocks)} months; " f"in-sample {split}, out-of-sample {len(stocks) - split}")

    for label, runner in [("STATIC", staticBacktest), ("ROLLING (quarterly)", rollingBacktest)]:
        print (f"\n===== {label} =====")
        results = {benchmark: benchOut}
        for model in models:
            out = runner(stocks, bench, model)
            r = out[0] if isinstance(out, tuple) else out
            results[model] = r
            if isinstance(out, tuple):
                x = out[1]
                print(f"\n{model}: gross exposure {np.abs(x).sum():.2f}, " f"largest long {x.max():.3f}, largest short {x.min():.3f}")
        table = pd.DataFrame({k: summarize(v, benchOut) for k, v in results.items()})
        print(table.round(4))
        plotValues(results, f"Out-of-sample value of $1 -- {label.lower()}", f"oos_{label.split()[0].lower()}.png")