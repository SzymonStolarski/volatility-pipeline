"""
Figures of saved runs. Nothing is estimated here.

One run (a SavedRun, from load_run or run_experiment):

    prices_and_returns   the data, with the test period and the contract rolls
    forecasts            forecasts of up to three models against the realized proxy
    ranking              every model's loss against the benchmark, with DM and MCS
    cumulative_loss      when a model gained or lost against the benchmark
    market_states        the loss on calm, normal and turbulent days
    calibration          whether forecasts are too high or too low, and where
    pairwise_tests       which models differ from each other

Several runs:

    runs_and_models      every model's loss against the benchmark, in every run

Each function returns a matplotlib figure: the last line of a cell shows it, and
`fig.savefig("name.pdf")` saves it. In all of them a lower loss is better, so what is
below the benchmark, or blue in a heatmap, beats it.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from scipy import stats

from .mcs import arch_mcs
from .saved_runs import run_names, shared_results

COLOURS = ("#257de0", "#f47230", "#00b894")          # at most three models in one figure
INK, MUTED, GRID, PALE = "#191919", "#666666", "#e8e8e8", "#c4c4c4"
_BLUE, _RED, _NEUTRAL = "#1b64be", "#d63a3b", "#efefef"
_BLUE_TO_RED = LinearSegmentedColormap.from_list("blue_to_red", [_BLUE, _NEUTRAL, _RED])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _style(ax, title: str, grid: str | None = "y") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(PALE)
    ax.tick_params(length=0, labelsize=9, labelcolor=INK)
    ax.tick_params(axis="x", pad=7)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _done(fig):
    """Closed, so that a notebook shows the figure once: as the value of the cell."""
    plt.close(fig)
    return fig


def _legend(ax, below: float = -0.12, **kwargs) -> None:
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, below), **kwargs)


def _volatility(variance):
    """Daily variance as annualised volatility in %."""
    return 100 * np.sqrt(252 * variance)


def _benchmark(run) -> str:
    name = run.config["DM_BENCHMARK"]
    if name not in run.results:
        raise ValueError(f"{run.label} was run without its benchmark {name}, so there is "
                         f"nothing to compare its models with.")
    return name


def _colours(run, models) -> dict[str, str]:
    """{model: colour}. A model keeps its colour in every figure drawn with the same list."""
    models = list(models)
    if not 1 <= len(models) <= len(COLOURS):
        raise ValueError(f"name one to {len(COLOURS)} models, not {len(models)}: more lines "
                         f"cannot be told apart.")
    unknown = [m for m in models if m not in run.results]
    if unknown:
        raise ValueError(f"{run.label} has no model {', '.join(unknown)}; it has "
                         f"{', '.join(run.results)}.")
    return dict(zip(models, COLOURS))


def _signed(value: float) -> str:
    text = f"{value:+.3f}"
    return "0.000" if text in ("+0.000", "-0.000") else text


def _losses(results: dict, loss: str) -> pd.DataFrame:
    return pd.DataFrame({m: r.loss_series(loss) for m, r in results.items()})


def _heatmap(ax, values: pd.DataFrame, text: pd.DataFrame, cmap, norm):
    """Cells with a white gap and their text; rows from top to bottom."""
    grid = values.to_numpy(float)
    mesh = ax.pcolormesh(np.ma.masked_invalid(grid), cmap=cmap, norm=norm, edgecolors="white",
                         linewidth=2)
    for (i, j), v in np.ndenumerate(grid):
        if np.isfinite(v):
            r, g, b, _ = mesh.cmap(mesh.norm(v))
            dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.55
            ax.text(j + 0.5, i + 0.5, text.iat[i, j], ha="center", va="center", fontsize=8,
                    color="white" if dark else INK)
    ax.set_xticks(np.arange(values.shape[1]) + 0.5, values.columns)
    ax.set_yticks(np.arange(values.shape[0]) + 0.5, values.index)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, labelcolor=INK)
    return mesh


def _around_zero(values: pd.DataFrame) -> Normalize:
    """The same scale for better and worse. The most extreme 5% of cells share the last colour."""
    limit = np.nanquantile(np.abs(values.to_numpy(float)), 0.95)
    return Normalize(-(limit or 1), limit or 1)


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def prices_and_returns(run):
    """
    Closing prices as downloaded, and the returns the models saw, with the test period
    shaded and a dot on every contract-roll day.
    """
    close, data = run.prices()["Close"], run.market_data()
    returns = 100 * data.returns
    returns.index = returns.index.to_timestamp()
    how = {"adjust": "contract rolls adjusted", "drop": "contract-roll days removed",
           "none": "contract rolls not adjusted"}.get(run.config.get("ROLL_HANDLING"), "")

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), dpi=120, sharex=True)
    for ax, series, title in ((axes[0], close, f"{run.market}: daily closing price"),
                              (axes[1], returns, f"Daily log returns in %, {how}")):
        ax.axvspan(pd.Timestamp(run.config["TEST_START"]), series.index[-1], color="#f3f3f3", lw=0)
        ax.plot(series.index, series, color="#444444", linewidth=0.7)
        rolls = series.reindex(data.roll_days).dropna()
        ax.scatter(rolls.index, rolls, s=7, color=COLOURS[1], linewidths=0, zorder=3)
        _style(ax, title)
        ax.margins(x=0.01)
    _legend(axes[1], ncols=2, handles=[
        Line2D([], [], color=COLOURS[1], marker="o", linestyle="", markersize=4,
               label="contract-roll day"),
        plt.Rectangle((0, 0), 1, 1, color="#e9e9e9", label="test period")])
    fig.tight_layout()
    return _done(fig)


def forecasts(run, models):
    """Annualised volatility: the forecasts of up to three models and the realized proxy."""
    colours = _colours(run, models)
    actual = _volatility(next(iter(run.results.values())).actuals)

    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=120)
    ax.plot(actual.index.to_timestamp(), actual, color=PALE, linewidth=0.7,
            label=f"proxy ({run.record['proxy']})")
    top = 0
    for name, colour in colours.items():
        f = _volatility(run.results[name].forecasts)
        ax.plot(f.index.to_timestamp(), f, color=colour, linewidth=1.6, label=name)
        top = max(top, 1.15 * f.max())
    # A few extreme proxy days would flatten the forecasts: the axis stops above the
    # largest forecast and the figure says how many days go beyond it.
    above = int((actual > top).sum())
    ax.set_ylim(0, top)
    if above:
        ax.text(1, 1.01, f"{above} proxy day{'s' if above > 1 else ''} above the axis, "
                      f"highest {actual.max():.0f}%",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=MUTED)
    _style(ax, f"{run.market}, {run.label}: one-day-ahead volatility, annualised (%)")
    ax.margins(x=0.01)
    _legend(ax, -0.08, ncols=len(colours) + 1)
    fig.tight_layout()
    return _done(fig)


def ranking(run):
    """
    Mean loss of every model minus that of the benchmark, best on top.

    The line is the confidence interval that belongs to the run's DM test: when it does
    not reach zero, the test calls the difference significant. A filled dot is a model
    in the Model Confidence Set.
    """
    c, benchmark = run.config, _benchmark(run)
    dm, in_mcs = run.table("dm_vs_benchmark"), run.table("mcs_arch")["in_mcs"]
    diff = dm["loss_diff"].astype(float)
    diff[benchmark] = 0.0
    diff = diff.sort_values()
    n = len(run.results[benchmark].forecasts)
    half = ((dm["loss_diff"] / dm["dm_stat"]).abs()
            * stats.t.ppf(1 - c["DM_ALPHA"] / 2, n - 1)).reindex(diff.index)

    fig, ax = plt.subplots(figsize=(9, 1.3 + 0.3 * len(diff)), dpi=120)
    ax.axvline(0, color=MUTED, linewidth=1)
    for y, (name, x) in enumerate(diff.items()):
        colour = COLOURS[0] if in_mcs[name] else "#8c8c8c"
        if np.isfinite(half[name]):
            ax.plot([x - half[name], x + half[name]], [y, y], color=colour, linewidth=1.5,
                    solid_capstyle="round")
        ax.plot(x, y, "o", markersize=8, markeredgewidth=1.6, markeredgecolor=colour,
                markerfacecolor=colour if in_mcs[name] else "white")
    ax.set_yticks(range(len(diff)), [f"{m} (benchmark)" if m == benchmark else m for m in diff.index])
    ax.invert_yaxis()
    loss = c["TEST_LOSS"].upper()
    _style(ax, f"{run.market}, {run.label}: {loss} minus that of {benchmark} (left is better)", "x")
    dot = dict(marker="o", linestyle="", markersize=8, markeredgewidth=1.6)
    _legend(ax, -0.35 / fig.get_figheight() - 0.03, ncols=3, handles=[
        Line2D([], [], color=COLOURS[0], label=f"in the MCS ({1 - c['MCS_ALPHA']:.0%})", **dot),
        Line2D([], [], color="#8c8c8c", markerfacecolor="white", label="not in the MCS", **dot),
        Line2D([], [], color=MUTED, linewidth=1.5,
               label=f"{1 - c['DM_ALPHA']:.0%} interval of the DM test")])
    fig.tight_layout()
    return _done(fig)


def cumulative_loss(run, models):
    """
    Loss of up to three models minus that of the benchmark, added up day by day. A line
    that falls steadily is a model that keeps winning; a line that falls in one step
    owes its place to a few days.
    """
    benchmark, loss = _benchmark(run), run.config["TEST_LOSS"]
    colours = _colours(run, models)
    colours.pop(benchmark, None)
    if not colours:
        raise ValueError(f"name a model other than the benchmark {benchmark}.")
    losses = _losses({m: run.results[m] for m in [benchmark, *colours]}, loss)
    total = losses.sub(losses[benchmark], axis=0).drop(columns=benchmark).cumsum()

    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=120)
    ax.axhline(0, color=MUTED, linewidth=1)
    for name, colour in colours.items():
        ax.plot(total.index.to_timestamp(), total[name], color=colour, linewidth=1.8, label=name)
    _style(ax, f"{run.market}, {run.label}: cumulative {loss.upper()} minus that of {benchmark} "
               f"(falling = better than the benchmark)")
    ax.margins(x=0.01)
    _legend(ax, -0.08, ncols=len(colours))
    fig.tight_layout()
    return _done(fig)


def market_states(run):
    """
    Loss minus that of the benchmark on calm, normal and turbulent days: thirds of the
    test days by the benchmark's forecast, which was known the day before. Sorting by the
    volatility that followed would favour models that always forecast high, or low.
    """
    benchmark, loss = _benchmark(run), run.config["TEST_LOSS"]
    losses = _losses(run.results, loss)
    diff = losses.sub(losses[benchmark], axis=0).drop(columns=benchmark)
    if diff.empty:
        raise ValueError(f"{run.label} has no model besides the benchmark {benchmark}.")
    forecast = run.results[benchmark].forecasts
    state = pd.qcut(forecast.rank(method="first"), 3, labels=["calm", "normal", "turbulent"])
    table = diff.groupby(state, observed=False).mean().T
    table.insert(0, "all days", diff.mean())
    table = table.sort_values("all days")
    days = {"all days": len(diff), **state.value_counts()}
    vol = _volatility(forecast).groupby(state, observed=False).mean()
    table.columns = [f"{s}\n{days[s]} days" + (f", {vol[s]:.0f}%" if s in vol else "")
                     for s in table.columns]

    fig, ax = plt.subplots(figsize=(8.5, 1.4 + 0.32 * len(table)), dpi=120)
    _heatmap(ax, table, table.map(_signed), _BLUE_TO_RED, _around_zero(table))
    ax.xaxis.tick_top()
    ax.set_title(f"{run.market}, {run.label}: {loss.upper()} minus that of {benchmark} "
                 f"(blue = better)", loc="left", fontsize=11, pad=12, color=INK)
    fig.text(0.99, 0.01, f"Under each heading: mean volatility forecast of {benchmark}, annualised",
             ha="right", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return _done(fig)


def calibration(run, models):
    """
    Are forecasts too high or too low? Each model's test days are split into ten groups
    from its lowest to its highest forecasts (fewer groups when that would leave under 20
    days in each). A dot above the diagonal means that more volatility followed than was
    forecast. The lines are 95% intervals of the group's
    mean proxy; they treat the days as independent, so they are rather too short.
    """
    colours = _colours(run, models)
    groups = min(10, max(2, len(next(iter(run.results.values())).forecasts) // 20))
    points = {}
    for name in colours:
        r = run.results[name]
        by = pd.qcut(r.forecasts.rank(method="first"), groups, labels=False)
        proxy = r.actuals.groupby(by)
        mean, half = proxy.mean(), 1.96 * proxy.std() / np.sqrt(proxy.size())
        points[name] = pd.DataFrame({
            "forecast": r.forecasts.groupby(by).mean(), "proxy": mean,
            "low": (mean - half).clip(lower=0), "high": mean + half}).map(_volatility)
    every = pd.concat(points.values())
    low, high = 0.85 * every[["forecast", "proxy"]].min().min(), 1.1 * every["high"].max()

    fig, axes = plt.subplots(1, len(colours), figsize=(4.2 * len(colours), 4.4), dpi=120,
                             sharex=True, sharey=True, squeeze=False)
    for ax, (name, p) in zip(axes[0], points.items()):
        ax.plot([low, high], [low, high], color=PALE, linewidth=1)
        ax.vlines(p["forecast"], p["low"], p["high"], color=colours[name], linewidth=1.2, alpha=0.6)
        ax.plot(p["forecast"], p["proxy"], "o", color=colours[name], markersize=7,
                markeredgecolor="white")
        ax.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high))
        ticks = [t for t in (5, 10, 20, 30, 50, 80, 120, 200, 300, 500) if low <= t <= high]
        ax.set_xticks(ticks, [f"{t}%" for t in ticks])
        ax.set_yticks(ticks, [f"{t}%" for t in ticks])
        ax.minorticks_off()
        _style(ax, name, "both")
        ax.set_xlabel("mean forecast", fontsize=9, color=MUTED)
    axes[0, 0].set_ylabel(f"mean proxy ({run.record['proxy']})", fontsize=9, color=MUTED)
    fig.suptitle(f"{run.market}, {run.label}: forecast and realized volatility, annualised "
                 f"(above the line = forecast too low)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return _done(fig)


def pairwise_tests(run):
    """
    DM p-values of all pairs of models. The models are ordered by loss, so in every cell
    the model of the row has the higher loss. With 16 models there are 120 tests: even if
    no model differed from another, about six would be below 5%.
    """
    loss = run.config["TEST_LOSS"]
    order = _losses(run.results, loss).mean().sort_values().index
    if len(order) < 2:
        raise ValueError(f"{run.label} has only one model.")
    p = run.table("dm_pairwise_pvalues").astype(float)
    p = p.combine_first(p.T).loc[order, order]              # saved with each pair once
    p = p.where(np.tril(np.ones(p.shape, dtype=bool), -1)).iloc[1:, :-1]

    names = ["below 1%", "1% to 5%", "5% to 10%", "above 10%"]
    cmap = ListedColormap(["#1757ac", "#519ced", "#b6d5f8", "#f1f1f1"])
    norm = BoundaryNorm([0, 0.01, 0.05, 0.10, 1.0001], 4)
    text = p.map(lambda v: "<.001" if v < 0.001 else f"{v:.3f}".removeprefix("0"))
    fig, ax = plt.subplots(figsize=(3 + 0.55 * len(order), 1.8 + 0.34 * len(order)), dpi=120)
    _heatmap(ax, p, text, cmap, norm)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    ax.set_title(f"{run.market}, {run.label}: DM p-values, {loss.upper()} "
                 f"(the row's model has the higher loss)", loc="left", fontsize=11, color=INK)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cmap(i), label=n)
                       for i, n in enumerate(names)],
              title="p-value", frameon=False, fontsize=9, title_fontsize=9, loc="upper left",
              bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return _done(fig)


# ---------------------------------------------------------------------------
# Several runs
# ---------------------------------------------------------------------------

def runs_and_models(runs):
    """
    Mean loss minus that of the benchmark, for every run (rows) and model (columns), best
    model first; a dot marks the models in the run's Model Confidence Set.

    Only the models that all runs have are compared, on the test days that all runs of a
    market have. The MCS is computed again on them, so it can differ from the run's own.
    """
    runs = sorted(runs, key=lambda run: run.market)          # stable: keeps the order given
    values, marks, labels = [], [], []
    for run, name, results in zip(runs, run_names(runs), shared_results(runs)):
        c, benchmark = run.config, _benchmark(run)
        if benchmark not in results:
            raise ValueError(f"not every run has the benchmark {benchmark}.")
        mean = _losses(results, c["TEST_LOSS"]).mean()
        values.append(mean - mean[benchmark])
        marks.append(arch_mcs(results, loss=c["TEST_LOSS"], size=c["MCS_ALPHA"], n_boot=c["N_BOOT"],
                              seed=c["RANDOM_SEED"], block_size=c["MCS_BLOCK_SIZE"])["in_mcs"]
                     if len(results) > 1 else pd.Series(True, index=mean.index))
        used, of = len(results[benchmark].forecasts), len(run.results[benchmark].forecasts)
        labels.append(f"{name}\n{used} days" if used == of else f"{name}\n{used} of its {of} days")
    values = pd.DataFrame(values, index=labels)
    order = values.mean().sort_values().index
    values, marks = values[order], pd.DataFrame(marks, index=labels)[order]
    text = values.map(_signed)
    text = text.where(~marks.astype(bool), text + "\n●")

    fig, ax = plt.subplots(figsize=(2.6 + 0.72 * len(order), 2.2 + 0.5 * len(runs)), dpi=120)
    _heatmap(ax, values, text, _BLUE_TO_RED, _around_zero(values))
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    losses = "/".join(dict.fromkeys(run.config["TEST_LOSS"].upper() for run in runs))
    against = "/".join(dict.fromkeys(run.config["DM_BENCHMARK"] for run in runs))
    ax.set_title(f"{losses} minus that of {against} (blue = better, ● = in the MCS)", loc="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    return _done(fig)
