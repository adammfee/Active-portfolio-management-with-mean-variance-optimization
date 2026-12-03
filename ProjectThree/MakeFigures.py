"""
Report figures for the active portfolio management project.

Put this file in the same folder as ActivePortfolioManagement.py, StockHistory.csv and
SP500.csv, then run:
    python3 makeFigures.py

It reuses the data, settings and functions in ActivePortfolioManagement.py, so the
riskAversion, caps and alpha you chose there are exactly what gets plotted. Every figure,
the summary tables and a list of suggested captions are saved into a folder called "figures".
"""
import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save image files only, no windows pop up
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator, PercentFormatter

import ActivePortfolioManagement as apm

outFolder = "figures"
benchName = "S&P 500"
models = ["long-only", "long-short", "130/30"]

## SECTORS (edit if you change the stock list; any ticker not listed goes to "Other")
sectorOf = {}
for sectorName, names in {
    "Energy": "XOM CVX COP SLB MPC",
    "Technology and internet": "AAPL MSFT NVDA AVGO ORCL CRM CSCO GOOGL META AMZN",
    "Health care": "UNH JNJ LLY ABBV TMO",
    "Real estate": "PLD AMT EQIX SPG PSA",
    "Finance": "JPM BAC GS BLK PGR",
    "Industrials": "RTX LMT BA HON",
}.items():
    for t in names.split():
        sectorOf[t] = sectorName

## STYLE
ink, inkSoft, gridInk, axisInk = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
modelColor = dict(zip(models, palette[:3]))
sectorColor = dict(zip(["Energy", "Technology and internet", "Health care",
                        "Real estate", "Finance", "Industrials"], palette[:6]))
sectorColor["Other"] = "#9c9c9c"
predictedColor, realizedColor = axisInk, palette[6]
# diverging scale: red = negative (short), gray = zero, blue = positive (long)
redGrayBlue = LinearSegmentedColormap.from_list("redGrayBlue", ["#ec4647", "#efefef", "#257de0"])

available = {f.name for f in font_manager.fontManager.ttflist}
fontFamily = next((f for f in ["Helvetica Neue", "Helvetica", "Arial"] if f in available), "DejaVu Sans")
plt.rcParams.update({
    "font.family": fontFamily, "font.size": 9, "text.color": ink,
    "axes.labelcolor": inkSoft, "axes.titlesize": 10, "axes.titlecolor": ink,
    "xtick.color": inkSoft, "ytick.color": inkSoft,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "figure.facecolor": "white", "savefig.facecolor": "white",
})

captions = []


def style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axisInk)
        ax.spines[side].set_linewidth(0.8)
    if grid:
        ax.grid(axis=grid, color=gridInk, linewidth=0.8)
    ax.set_axisbelow(True)


def heading(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontsize=11, fontweight="bold", color=ink)


def save(fig, name, caption):
    fig.savefig(os.path.join(outFolder, name), dpi=200)
    plt.close(fig)
    captions.append((name, caption))


def dateAxis(ax, months=(1, 4, 7, 10), fmt="%b %Y"):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=months))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def percentText(value, _=None):
    return "0%" if abs(value) < 1e-12 else f"{value * 100:g}%".replace("-", "\u2212")


def percentAxis(ax, axis="y", nbins=7):
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(MaxNLocator(nbins=nbins, steps=[1, 2, 5, 10]))  # clean steps: 5%, 10%, ...
    target.set_major_formatter(FuncFormatter(percentText))


def legendBelow(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels))


def wrap(text, width=12):
    return "\n".join(textwrap.wrap(text, width))


## DATA, ESTIMATES AND BACKTESTS (all from your project script)
os.makedirs(outFolder, exist_ok=True)
stocks, bench = apm.loadReturns(apm.pricesFile)
tickers = list(stocks.columns)
split = int(len(stocks) * apm.inSampleFraction)
inStocks, inBench = stocks.iloc[:split], bench.iloc[:split]
benchOut = bench.iloc[split:]
alpha, V, beta = apm.estimate(inStocks, inBench)
chosenRisk = apm.riskAversion
alphaSource = "analyst targets" if apm.analystFile else "12-month momentum"

sector = pd.Series({t: sectorOf.get(t, "Other") for t in tickers})
sectorsPresent = [s for s in sectorColor if s in set(sector)]
byGroup = sorted(tickers, key=lambda t: (sectorsPresent.index(sector[t]), tickers.index(t)))
groupEdges = [i for i in range(1, len(byGroup)) if sector[byGroup[i]] != sector[byGroup[i - 1]]]
sectorHandles = [Patch(color=sectorColor[s], label=s) for s in sectorsPresent]

staticOut, staticWeights = {}, {}
for m in models:
    r, x = apm.staticBacktest(stocks, bench, m)
    staticOut[m], staticWeights[m] = r, pd.Series(x, index=tickers)
weights = pd.DataFrame(staticWeights)
rollingOut = {m: apm.rollingBacktest(stocks, bench, m) for m in models}


def rollingWeights(model):
    """Weights chosen at each quarterly rebalance, exactly as in rollingBacktest."""
    chosen = {}
    for t in range(split, len(stocks), apm.rebalanceEvery):
        start = max(0, t - apm.rollingWindow)
        a, Vt, b = apm.estimate(stocks.iloc[start:t], bench.iloc[start:t])
        chosen[stocks.index[t]] = apm.optimize(a, Vt, b, model)
    return pd.DataFrame(chosen, index=tickers)  # rows = stocks, columns = rebalance dates


rollingW = {m: rollingWeights(m) for m in models}

startDate = stocks.index[split - 1]


def valuePath(returns):
    """Value of $1 invested at the start of the out-of-sample period."""
    v = (1 + returns).cumprod()
    return pd.concat([pd.Series([1.0], index=[startDate]), v])


## TABLES
def summaryTable(outs):
    with np.errstate(invalid="ignore", divide="ignore"):
        results = {benchName: benchOut, **outs}
        return pd.DataFrame({k: apm.summarize(v, benchOut) for k, v in results.items()})


summaryTable(staticOut).round(4).to_csv(os.path.join(outFolder, "summary_static.csv"))
summaryTable(rollingOut).round(4).to_csv(os.path.join(outFolder, "summary_rolling.csv"))
weights.round(4).to_csv(os.path.join(outFolder, "weights_static.csv"))
for m in models:
    rollingW[m].T.round(4).to_csv(os.path.join(outFolder, f"weights_rolling_{m.replace('/', '-')}.csv"))


## FIGURE 1 AND 2: BETAS AND ALPHAS BY STOCK
def stockBars(values, name, title, ylabel, caption, percent=False, reference=None, referenceText=""):
    order = values.sort_values(ascending=False).index
    xs = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.5, 3.2), layout="constrained")
    style(ax)
    ax.bar(xs, values[order], width=0.55, color=[sectorColor[sector[t]] for t in order], linewidth=0)
    ax.axhline(0, color=axisInk, linewidth=0.8)
    if reference is not None:
        ax.axhline(reference, color=inkSoft, linewidth=0.8)
        ax.annotate(referenceText, (len(order) - 0.5, reference), xytext=(0, 3),
                    textcoords="offset points", ha="right", va="bottom", fontsize=8, color=inkSoft)
    ax.set_xticks(xs, order, rotation=90, fontsize=7.5)
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_ylabel(ylabel)
    if percent:
        percentAxis(ax)
    ax.legend(handles=sectorHandles, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    heading(fig, title)
    save(fig, name, caption)


stockBars(pd.Series(beta, index=tickers), "fig01_betas.png",
          "Beta of each stock against the S&P 500 (in-sample)", "Beta",
          "In-sample beta of each stock, from regressing its monthly returns on the S&P 500 over "
          "the first 36 months. The gray line marks beta = 1, the target for every portfolio.",
          reference=1, referenceText="beta = 1")

stockBars(pd.Series(alpha * 12, index=tickers), "fig02_alphas.png",
          f"Expected return (alpha) of each stock, {alphaSource}", "Expected annual return\n(monthly \u00d7 12)",
          f"Expected return (alpha) for each stock from {alphaSource}, annualized by multiplying the "
          "monthly value by 12. These are the inputs the optimizer tries to capture.", percent=True)

## FIGURE 3: CORRELATION HEATMAP
corr = inStocks[byGroup].corr()
fig, ax = plt.subplots(figsize=(7.2, 6.6), layout="constrained")
image = ax.imshow(corr.values, cmap=redGrayBlue, vmin=-1, vmax=1)
for edge in groupEdges:
    ax.axhline(edge - 0.5, color="white", linewidth=2)
    ax.axvline(edge - 0.5, color="white", linewidth=2)
ax.set_xticks(range(len(byGroup)), byGroup, rotation=90, fontsize=6.5)
ax.set_yticks(range(len(byGroup)), byGroup, fontsize=6.5)
for side in ax.spines.values():
    side.set_visible(False)
bar = fig.colorbar(image, ax=ax, shrink=0.75, pad=0.02)
bar.outline.set_visible(False)
bar.ax.tick_params(labelsize=8, colors=inkSoft)
bar.set_label("Correlation", color=inkSoft)
heading(fig, "Correlation of monthly returns (in-sample), grouped by sector")
save(fig, "fig03_correlation.png",
     "Correlation of monthly returns over the in-sample period, with stocks grouped by sector "
     "(" + ", ".join(s.lower() for s in sectorsPresent) + "). Blocks along the diagonal show "
     "that stocks move most closely with their own sector.")

## FIGURE 4 AND 5: HOW riskAversion CHANGES THE PORTFOLIOS (in-sample)
riskGrid = np.unique(np.concatenate([np.geomspace(1, 200, 22), [chosenRisk]]))
rows = []
for m in models:
    for lam in riskGrid:
        apm.riskAversion = lam
        try:
            x = apm.optimize(alpha, V, beta, m)
        except Exception:
            continue
        rows.append({"model": m, "riskAversion": lam,
                     "expected annual return": 12 * alpha @ x,
                     "annual volatility": np.sqrt(x @ V @ x * 12),
                     "gross exposure": np.abs(x).sum()})
apm.riskAversion = chosenRisk
sensitivity = pd.DataFrame(rows)
sensitivity.round(4).to_csv(os.path.join(outFolder, "risk_aversion_sensitivity.csv"), index=False)

fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
style(ax, grid="both")
for m in models:
    s = sensitivity[sensitivity.model == m].sort_values("riskAversion")
    ax.plot(s["annual volatility"], s["expected annual return"], color=modelColor[m], label=m)
    c = s[np.isclose(s.riskAversion, chosenRisk)]
    ax.plot(c["annual volatility"], c["expected annual return"], "o", markersize=8,
            color=modelColor[m], markeredgecolor="white", markeredgewidth=2)
percentAxis(ax)
percentAxis(ax, "x")
ax.set_xlabel("Annual volatility (in-sample estimate)")
ax.set_ylabel("Expected annual return (monthly \u00d7 12)")
handles = [Line2D([], [], color=modelColor[m], label=m) for m in models]
handles.append(Line2D([], [], marker="o", linestyle="", markersize=8, color=inkSoft,
                      markeredgecolor="white", markeredgewidth=2, label=f"riskAversion = {chosenRisk:g}"))
ax.legend(handles=handles, loc="lower right")
heading(fig, "Expected return against risk as riskAversion changes (in-sample)")
save(fig, "fig04_frontier.png",
     "In-sample tradeoff between expected return and volatility as riskAversion moves from 1 to 200. "
     "Lower riskAversion gives riskier portfolios with higher expected return; the dots mark the "
     f"value used in the backtests ({chosenRisk:g}).")

fig, ax = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
style(ax, grid="both")
for m in models:
    s = sensitivity[sensitivity.model == m].sort_values("riskAversion")
    ax.plot(s["riskAversion"], s["gross exposure"], color=modelColor[m], label=m)
ax.axvline(chosenRisk, color=inkSoft, linewidth=0.8)
ax.annotate(f"used: {chosenRisk:g}", (chosenRisk, 1), xycoords=("data", "axes fraction"),
            xytext=(4, -2), textcoords="offset points", va="top", fontsize=8, color=inkSoft)
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel("riskAversion (log scale)")
ax.set_ylabel("Gross exposure\n(sum of absolute weights)")
ax.legend(loc="upper right", bbox_to_anchor=(1, 0.9))
heading(fig, "Gross exposure as riskAversion changes (in-sample)")
save(fig, "fig05_exposure_vs_risk_aversion.png",
     "Gross exposure (sum of absolute weights) of each model's in-sample portfolio as riskAversion "
     "changes. A gross exposure of 1 means no short selling; higher values mean more leverage.")

## FIGURE 6: STATIC WEIGHTS
limit = max(weights.abs().max().max(), 0.01) * 1.1
fig, axes = plt.subplots(1, 3, figsize=(7.5, 5.4), sharey=True, layout="constrained")
ys = np.arange(len(byGroup))
for ax, m in zip(axes, models):
    style(ax, grid="x")
    ax.barh(ys, weights.loc[byGroup, m], height=0.6, color=modelColor[m], linewidth=0)
    ax.axvline(0, color=axisInk, linewidth=0.8)
    for edge in groupEdges:
        ax.axhline(edge - 0.5, color=axisInk, linewidth=0.6)
    ax.set_title(m)
    ax.set_xlim(-limit if weights.min().min() < 0 else 0, limit)
    percentAxis(ax, "x", nbins=4)
axes[0].set_yticks(ys, byGroup, fontsize=6.5)
axes[0].invert_yaxis()
heading(fig, "Portfolio weights, static backtest")
save(fig, "fig06_weights_static.png",
     "Weights chosen by each model from the in-sample estimates and held for the out-of-sample "
     "period. Stocks are grouped by sector; bars to the left of zero are short positions.")

## FIGURE 7: NET WEIGHT BY SECTOR
sectorWeights = weights.groupby(sector).sum().reindex(sectorsPresent)
fig, ax = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
style(ax)
xs = np.arange(len(sectorsPresent))
width = 0.24
for i, m in enumerate(models):
    ax.bar(xs + (i - 1) * width, sectorWeights[m], width=width * 0.9, color=modelColor[m], label=m, linewidth=0)
ax.axhline(0, color=axisInk, linewidth=0.8)
ax.set_xticks(xs, [wrap(s) for s in sectorsPresent])
ax.set_ylabel("Net weight")
percentAxis(ax)
ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
heading(fig, "Net weight in each sector, static backtest")
save(fig, "fig07_sector_weights.png",
     "Net weight (longs minus shorts) in each sector for each model, static backtest.")


## FIGURE 8 AND 9: VALUE OF $1
def valueFigure(outs, name, title, caption):
    fig, ax = plt.subplots(figsize=(7.5, 3.3), layout="constrained")
    style(ax)
    paths = [(benchName, valuePath(benchOut), ink)] + [(m, valuePath(outs[m]), modelColor[m]) for m in models]
    for label, v, color in paths:
        ax.plot(v.index, v.values, color=color, label=label)
        ax.plot(v.index[-1], v.iloc[-1], "o", markersize=7, color=color, markeredgecolor="white", markeredgewidth=2)
    ax.axhline(1, color=axisInk, linewidth=0.8)
    dateAxis(ax)
    ax.set_ylabel("Value of \\$1 invested")
    # value at the right end of each line, unless the ends sit too close together to read
    lo, hi = ax.get_ylim()
    ends = sorted((v.iloc[-1], label) for label, v, _ in paths)
    if np.diff([e[0] for e in ends]).min() > 0.05 * (hi - lo):
        right = paths[0][1].index[-1]
        for y, label in ends:
            ax.annotate(f"{y:.2f}", (right, y), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color=ink)
        ax.set_xlim(right=right + pd.Timedelta(days=45))
    ax.legend(loc="upper left")
    heading(fig, title)
    save(fig, name, caption)


valueFigure(staticOut, "fig08_value_static.png", "Out-of-sample value of \\$1, static weights",
            "Value of $1 invested at the start of the out-of-sample period in each portfolio and in "
            "the S&P 500, using the weights estimated once from the in-sample data.")
valueFigure(rollingOut, "fig09_value_rolling.png",
            "Out-of-sample value of \\$1, rolling 36-month window rebalanced quarterly",
            "Value of $1 when the estimates and weights are refreshed every quarter using the most "
            "recent 36 months of data.")


## FIGURE 10 AND 11: RELATIVE VALUE AND DRAWDOWNS (static and rolling side by side)
def twoPanel(name, title, caption, compute, ylabel, zeroLine=True, includeBench=False):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=True, layout="constrained")
    for ax, (panel, outs) in zip(axes, [("Static weights", staticOut), ("Rolling, rebalanced quarterly", rollingOut)]):
        style(ax)
        if includeBench:
            b = compute(valuePath(benchOut), valuePath(benchOut))
            ax.plot(b.index, b.values, color=ink, label=benchName)
        for m in models:
            s = compute(valuePath(outs[m]), valuePath(benchOut))
            ax.plot(s.index, s.values, color=modelColor[m], label=m)
        if zeroLine:
            ax.axhline(0, color=axisInk, linewidth=0.8)
        dateAxis(ax, months=(1, 7), fmt="%b %y")
        percentAxis(ax)
        ax.set_title(panel)
    axes[0].set_ylabel(ylabel)
    legendBelow(fig, axes[0])
    heading(fig, title)
    save(fig, name, caption)


twoPanel("fig10_relative_value.png", "Performance relative to the S&P 500",
         "Each portfolio's value divided by the S&P 500's value, minus 1. Above zero means the "
         "portfolio is ahead of the S&P 500 since the start of the out-of-sample period.",
         lambda v, b: v / b - 1, "Ahead of (+) or behind (-)\nthe S&P 500")
twoPanel("fig11_drawdowns.png", "Drawdowns: loss from the previous peak",
         "Drawdown of each portfolio and of the S&P 500: the percentage below its highest value so far.",
         lambda v, b: v / v.cummax() - 1, "Below previous peak", zeroLine=False, includeBench=True)

## FIGURE 12: REALIZED BETA (static)
fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.0), sharex=True, sharey=True, layout="constrained")
span = max(benchOut.abs().max(), max(staticOut[m].abs().max() for m in models)) * 1.1
line = np.array([-span, span])
for ax, m in zip(axes, models):
    style(ax, grid="both")
    slope, intercept = np.polyfit(benchOut, staticOut[m], 1)
    ax.plot(line, line, color=axisInk, linewidth=0.8)
    ax.plot(line, intercept + slope * line, color=modelColor[m])
    ax.plot(benchOut, staticOut[m], "o", markersize=6, color=modelColor[m], markeredgecolor="white", markeredgewidth=1.5)
    ax.text(0.04, 0.96, f"realized beta {slope:.2f}", transform=ax.transAxes, va="top", fontsize=8, color=ink)
    ax.set_title(m)
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_aspect("equal")
    percentAxis(ax, nbins=4)
    percentAxis(ax, "x", nbins=4)
axes[1].set_xlabel("S&P 500 monthly return (out-of-sample)")
axes[0].set_ylabel("Portfolio monthly return")
heading(fig, "Did beta = 1 hold out-of-sample? (static weights)")
save(fig, "fig12_realized_beta.png",
     "Monthly out-of-sample returns of each static portfolio against the S&P 500. The colored line "
     "is the fitted regression, whose slope is the realized beta; the gray line has slope 1, the target.")

## FIGURE 13: PREDICTED VS REALIZED (static)
predicted = {m: (12 * alpha @ weights[m].values, np.sqrt(weights[m].values @ V @ weights[m].values * 12)) for m in models}
realized = {m: (12 * staticOut[m].mean(), staticOut[m].std() * np.sqrt(12)) for m in models}
fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.7), layout="constrained")
xs = np.arange(len(models))
for k, (ax, panel) in enumerate(zip(axes, ["Annual return (monthly average \u00d7 12)", "Annual volatility"])):
    style(ax)
    ax.bar(xs - 0.18, [predicted[m][k] for m in models], width=0.34, color=predictedColor, label="Predicted (in-sample estimates)", linewidth=0)
    ax.bar(xs + 0.18, [realized[m][k] for m in models], width=0.34, color=realizedColor, label="Realized (out-of-sample)", linewidth=0)
    ax.axhline(0, color=axisInk, linewidth=0.8)
    ax.set_xticks(xs, models)
    ax.set_title(panel)
    percentAxis(ax)
legendBelow(fig, axes[0])
heading(fig, "What the optimizer expected versus what happened (static weights)")
save(fig, "fig13_predicted_vs_realized.png",
     "Annual return and volatility each static portfolio was expected to have, from the in-sample "
     "alpha and covariance estimates, next to what it actually earned out-of-sample.")

## FIGURE 14: ROLLING WEIGHTS OVER TIME
scale = max(rollingW[m].abs().max().max() for m in models)
fig, axes = plt.subplots(1, 3, figsize=(7.5, 7.4), sharey=True, layout="constrained")
for ax, m in zip(axes, models):
    w = rollingW[m].loc[byGroup]
    image = ax.imshow(w.values, cmap=redGrayBlue, vmin=-scale, vmax=scale, aspect="auto")
    for edge in groupEdges:
        ax.axhline(edge - 0.5, color="white", linewidth=2)
    ax.set_xticks(range(w.shape[1]), [d.strftime("%b %y") for d in w.columns], rotation=90, fontsize=7)
    ax.set_title(m)
    for side in ax.spines.values():
        side.set_visible(False)
axes[0].set_yticks(range(len(byGroup)), byGroup, fontsize=7)
bar = fig.colorbar(image, ax=axes, shrink=0.6, pad=0.02)
bar.outline.set_visible(False)
bar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
bar.ax.tick_params(labelsize=8, colors=inkSoft)
bar.set_label("Weight (blue = long, red = short)", color=inkSoft)
heading(fig, "Weights at each quarterly rebalance, rolling backtest")
save(fig, "fig14_rolling_weights.png",
     "Weight in each stock at every quarterly rebalance of the rolling backtest. Blue cells are long "
     "positions, red cells are short positions, and gray means no position.")

## FIGURE 15: TURNOVER
turnover = pd.DataFrame({m: rollingW[m].diff(axis=1).abs().sum().iloc[1:] for m in models})
fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
style(ax)
xs = np.arange(len(turnover))
for i, m in enumerate(models):
    ax.bar(xs + (i - 1) * width, turnover[m], width=width * 0.9, color=modelColor[m], label=m, linewidth=0)
ax.set_xticks(xs, [d.strftime("%b %Y") for d in turnover.index])
ax.set_ylabel("Turnover\n(sum of absolute weight changes)")
percentAxis(ax)
ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
heading(fig, "Turnover at each quarterly rebalance")
save(fig, "fig15_turnover.png",
     "Turnover at each quarterly rebalance of the rolling backtest: the sum of the absolute changes "
     "in weights. 100% means positions equal to the whole portfolio were traded.")
turnover.round(4).to_csv(os.path.join(outFolder, "turnover_rolling.csv"))

## CAPTIONS
with open(os.path.join(outFolder, "captions.txt"), "w") as f:
    for i, (name, caption) in enumerate(captions, 1):
        f.write(f"Figure {i} ({name}): {caption}\n\n")
print(f"Saved {len(captions)} figures, the summary tables and captions.txt in the '{outFolder}' folder.")
