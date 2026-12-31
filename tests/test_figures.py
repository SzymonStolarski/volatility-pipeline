"""
Tests for the figures of saved runs (volatility_pipeline/evaluation/figures.py) and for
comparing several runs.

What must hold: a figure shows the numbers of the run's own tables, and runs are compared
only on the models and days they share. How a figure looks is not tested.
"""
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from volatility_pipeline.data import load_ohlc
from volatility_pipeline.evaluation import (
    arch_mcs, dm_matrix, dm_vs_benchmark, exclude_dates, figures, run_names, shared_results,
)
from volatility_pipeline.experiment import A1, run_experiment, settings

BENCHMARK = "GARCH-NORMAL"
THREE = [BENCHMARK, "GARCH-T", "TOO-LOW"]


def _with(run, results, label=None):
    """`run` with other results, and the tables that follow from them."""
    c = run.config
    held = run.held | {
        "dm_vs_benchmark": dm_vs_benchmark(results),
        "dm_pairwise_pvalues": dm_matrix(results, loss="qlike")[1],
        "mcs_arch": arch_mcs(results, size=c["MCS_ALPHA"], n_boot=c["N_BOOT"], seed=1)}
    record = run.record | {"config": c | {"RUN_LABEL": label or c["RUN_LABEL"]}}
    return replace(run, results=results, held=held, record=record)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A run on made-up prices, with one model added that is clearly worse than the others."""
    folder = tmp_path_factory.mktemp("prices")
    n, rng = 700, np.random.default_rng(1)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.01, n)))
    prices = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close},
                          index=pd.bdate_range("2020-01-01", periods=n, name="Date"))
    load_ohlc("BZ=F", "2020-01-01", "2022-09-06", directory=folder, downloader=lambda *a: prices)
    made = run_experiment(settings(
        A1, TICKER="BZ=F", RUN_LABEL="one", DATA_SNAPSHOT_DIR=str(folder), FULL_DATA_START="2020-01-01",
        FULL_DATA_END="2022-09-06", TEST_START="2022-03-01", TRAIN_END="2022-02-28", N_BOOT=50,
        PARALLEL_JOBS=1,
        GARCH_SPECS=[("GARCH", "normal"), ("GARCH", "t"), ("GJR-GARCH", "normal")],
        MODELS=[BENCHMARK, "GARCH-T", "GJR-GARCH-NORMAL"]), save=False, verbose=False)
    base = made.results[BENCHMARK]
    return _with(made, made.results | {
        "TOO-LOW": replace(base, name="TOO-LOW", forecasts=0.2 * base.forecasts)})


def _qlike(results):
    return pd.Series({m: r.metrics()["QLIKE"] for m, r in results.items()})


def _cells(ax):
    """{(row label, column label): text} of a heatmap."""
    rows = [t.get_text().split("\n")[0] for t in ax.get_yticklabels()]
    columns = [t.get_text().split("\n")[0] for t in ax.get_xticklabels()]
    return {(rows[int(t.get_position()[1])], columns[int(t.get_position()[0])]): t.get_text()
            for t in ax.texts}


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, models", [
    ("prices_and_returns", False), ("forecasts", True), ("ranking", False), ("cumulative_loss", True),
    ("market_states", False), ("calibration", True), ("pairwise_tests", False)])
def test_every_figure_is_returned_once_and_can_be_saved(run, tmp_path, name, models):
    fig = getattr(figures, name)(run, THREE) if models else getattr(figures, name)(run)
    assert isinstance(fig, plt.Figure) and not plt.get_fignums()    # not shown a second time
    fig.savefig(tmp_path / "figure.pdf")


def test_the_ranking_agrees_with_the_tests_of_the_run(run):
    ax = figures.ranking(run).axes[0]
    names = [t.get_text().replace(" (benchmark)", "") for t in ax.get_yticklabels()]
    assert names == list(_qlike(run.results).sort_values().index)
    intervals = {names[int(line.get_ydata()[0])]: line.get_xdata()
                 for line in ax.lines if len(line.get_xdata()) == 2 and line.get_ydata()[0] == line.get_ydata()[1]}
    dm = run.table("dm_vs_benchmark")
    assert set(intervals) == set(dm.index)
    for model, (low, high) in intervals.items():
        assert (low <= 0 <= high) == (dm.loc[model, "verdict"] == "n.s."), model
    assert dm.loc["TOO-LOW", "verdict"] == "worse"


def test_the_cumulative_loss_ends_at_the_mean_difference_times_the_days(run):
    ax = figures.cumulative_loss(run, THREE).axes[0]
    lines = {line.get_label(): line.get_ydata() for line in ax.lines[1:]}
    assert list(lines) == THREE[1:]
    q = _qlike(run.results)
    for model, y in lines.items():
        assert y[-1] / len(y) == pytest.approx(q[model] - q[BENCHMARK])


def test_the_market_states_average_to_the_whole_period(run):
    ax = figures.market_states(run).axes[0]
    cells = _cells(ax)
    days = {t.get_text().split("\n")[0]: int(t.get_text().split("\n")[1].split()[0])
            for t in ax.get_xticklabels()}
    assert days["calm"] + days["normal"] + days["turbulent"] == days["all days"]
    q = _qlike(run.results)
    for model in ("TOO-LOW", "GARCH-T"):
        total = float(cells[model, "all days"])
        assert total == pytest.approx(q[model] - q[BENCHMARK], abs=6e-4)
        parts = sum(float(cells[model, s]) * days[s] for s in ("calm", "normal", "turbulent"))
        assert parts / days["all days"] == pytest.approx(total, abs=2e-3)


def test_every_pair_of_models_is_in_the_heatmap_once(run):
    cells = _cells(figures.pairwise_tests(run).axes[0])
    n = len(run.results)
    assert len(cells) == n * (n - 1) / 2
    q = _qlike(run.results)
    assert all(q[row] >= q[column] for row, column in cells)


def test_unsuitable_models_are_an_error_that_says_why(run):
    with pytest.raises(ValueError, match="one to 3 models"):
        figures.forecasts(run, list(run.results))
    with pytest.raises(ValueError, match="has no model XGB-COMB; it has GARCH-NORMAL"):
        figures.calibration(run, ["XGB-COMB"])
    with pytest.raises(ValueError, match="other than the benchmark"):
        figures.cumulative_loss(run, [BENCHMARK])
    without = replace(run, results={"GARCH-T": run.results["GARCH-T"]})
    for figure in (figures.ranking, figures.market_states):
        with pytest.raises(ValueError, match="without its benchmark"):
            figure(without)


# ---------------------------------------------------------------------------
# Several runs
# ---------------------------------------------------------------------------

def test_runs_are_compared_on_shared_models_and_days_only(run):
    days = run.results[BENCHMARK].forecasts.index
    fewer = {m: r for m, r in run.results.items() if m != "GARCH-T"}
    two = _with(run, exclude_dates(fewer, days[:10]), "two")
    three = _with(run, exclude_dates(run.results, days[-5:]), "three")

    first, second, third = shared_results([run, two, three])
    for results in (first, second, third):
        assert list(results) == list(fewer)
        assert all(r.forecasts.index.equals(days[10:-5]) and r.actuals.index.equals(days[10:-5])
                   for r in results.values())
    pd.testing.assert_series_equal(_qlike(first), _qlike(second))
    assert len(run.results[BENCHMARK].forecasts) == len(days)       # the runs stay as they were

    ax = figures.runs_and_models([run, two, three]).axes[0]
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels[0] == f"Brent, one\n{len(days) - 15} of its {len(days)} days"
    q = _qlike(first)
    text = _cells(ax)["Brent, two", "TOO-LOW"].split("\n")[0]
    assert float(text) == pytest.approx(q["TOO-LOW"] - q[BENCHMARK], abs=6e-4)


def test_days_are_shared_within_a_market_and_impossible_comparisons_are_errors(run):
    days = run.results[BENCHMARK].forecasts.index
    other = _with(run, exclude_dates(run.results, days[:20]))
    other = replace(other, record=other.record | {"config": other.config | {"TICKER": "NG=F"}})
    assert [len(r[BENCHMARK].forecasts) for r in shared_results([run, other])] == [len(days), len(days) - 20]

    early, late = (_with(run, exclude_dates(run.results, d)) for d in (days[40:], days[:-40]))
    with pytest.raises(ValueError, match="Brent runs have no test day in common"):
        shared_results([early, late])
    alone = [replace(run, results={m: run.results[m]}) for m in THREE[:2]]
    with pytest.raises(ValueError, match="no model in common"):
        shared_results(alone)
    with pytest.raises(ValueError, match="no runs"):
        shared_results([])


def test_runs_with_the_same_label_are_told_apart(run, tmp_path):
    a, b = (replace(run, path=tmp_path / f) for f in ("2027-01-04_0900_one", "2027-01-05_0900_one"))
    assert run_names([a, b, _with(run, run.results, "two")]) == [
        "Brent, 2027-01-04_0900_one", "Brent, 2027-01-05_0900_one", "Brent, two"]
