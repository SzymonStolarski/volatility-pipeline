"""
Article A1's results must not change while the package grows.

Runs only with --a1 (first 30 test days of the two main runs) or --a1-full (every
test day of all six runs). Four layers, so a failure points at its cause:

  settings   A1 in the package still holds the settings the article was run with
  data       returns, proxies and roll days rebuilt from the pinned prices
  tables     recomputed: DM, MCS, robustness, ... from the saved forecasts, and the
             in-sample tables from the training window
  forecasts  every model estimated again and compared, exactly

It uses the same functions as `run_experiment`, so it also shows that a run started
from the package gives the numbers A1_main.ipynb gave. The saved runs and prices are
not in git. Asked for without them, the guard fails: a check that could not run must
not look like one that passed.
"""
import io
import platform
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from volatility_pipeline.data import repo_root
from volatility_pipeline.evaluation import load_run, run_provenance
from volatility_pipeline.evaluation.export import _plain_frame
from volatility_pipeline.experiment import A1, forecast, model_names, settings
from volatility_pipeline.experiment.settings import _plain, current_names
from volatility_pipeline.experiment.tables import data_tables, forecast_tables, insample_tables

pytestmark = pytest.mark.a1_guard

# The reference: the runs article A1 reports, and how each differs from the settings A1.
# Named one by one, so that a later re-run saved next to them never becomes the
# reference by accident.
RESULTS = "experiments/A1_matched_evaluation/results"
MAIN_RUNS = {
    "BZ=F/2026-10-11_1724_main": {},
    "NG=F/2026-10-11_1738_main": {},
}
ROBUSTNESS_RUNS = {
    "BZ=F/2026-10-17_1328_roll-drop": {"ROLL_HANDLING": "drop"},
    "NG=F/2026-10-17_1348_roll-drop": {"ROLL_HANDLING": "drop"},
    "BZ=F/2026-10-17_1403_sliding750": {"WINDOW_TYPE": "sliding", "WINDOW_SIZE": 750},
    "NG=F/2026-10-17_1408_sliding750": {"WINDOW_TYPE": "sliding", "WINDOW_SIZE": 750},
}
RUNS = MAIN_RUNS | ROBUSTNESS_RUNS

QUICK_DAYS = 30                      # three estimation blocks
RUNS_AT_ONCE, JOBS_PER_RUN = 2, 5


def _settings(name):
    ticker, folder = name.split("/")
    return settings(A1, TICKER=ticker, RUN_LABEL=folder.split("_", 2)[2], **RUNS[name])


MODELS = model_names(settings(A1))


def pytest_generate_tests(metafunc):
    if "recomputed_run" in metafunc.fixturenames:
        full = metafunc.config.getoption("--a1-full")
        metafunc.parametrize("recomputed_run", RUNS if full else MAIN_RUNS)
    elif "any_run" in metafunc.fixturenames:
        metafunc.parametrize("any_run", RUNS)


def _load(name):
    if not (repo_root() / RESULTS / name / "run_config.json").is_file():
        pytest.fail(f"The guard could not run: {RESULTS}/{name} is not on this computer. "
                    f"It needs the A1 results folder and the price files in data/.", pytrace=False)
    return load_run(f"{RESULTS}/{name}")


@pytest.fixture(scope="session")
def recomputed(request):
    """{run: its results estimated again, or the error}; all runs at the first request."""
    full = request.config.getoption("--a1-full")
    saved = {name: _load(name) for name in (RUNS if full else MAIN_RUNS)}

    def again(name):
        c = settings(_settings(name), PARALLEL_JOBS=JOBS_PER_RUN)
        if not full:
            days = saved[name].results[MODELS[0]].forecasts.index
            c = settings(c, TEST_END=str(days[QUICK_DAYS - 1]))
        try:
            return forecast(c, saved[name].market_data(), verbose=False)
        except Exception as error:
            return error

    with ThreadPoolExecutor(RUNS_AT_ONCE) as pool:
        return dict(zip(saved, pool.map(again, saved)))


def compare(new, saved) -> dict:
    """How two forecast series differ; exact equality is the standard."""
    if not new.index.equals(saved.index):
        return {"days": len(saved), "different": len(saved), "largest": None, "on": "other dates"}
    a, b = new.to_numpy(), saved.to_numpy()
    changed = ~(a == b)                                   # NaN counts as changed
    gap = np.abs(a / b - 1)
    worst = int(np.argmax(np.where(np.isnan(gap), np.inf, gap)))
    return {"days": len(b), "different": int(changed.sum()), "largest": float(gap[worst]),
            "on": str(saved.index[worst])}


def _table_changes(new: dict, run) -> list[str]:
    """One line per table column that is not exactly as saved."""
    lines = []
    for name, table in new.items():
        # Through CSV text and back, as the saved table went.
        a = pd.read_csv(io.StringIO(_plain_frame(table).to_csv()), index_col=0,
                        float_precision="round_trip")
        b = run.table(name)
        if set(a.index) != set(b.index) or list(a.columns) != list(b.columns):
            lines.append(f"{name}: other rows or columns than saved")
            continue
        if a.index.is_unique:                             # equal losses may swap places
            a = a.loc[b.index]
        for column in b.columns:
            x, y = a[column].to_numpy(), b[column].to_numpy()
            changed = np.flatnonzero(~((x == y) | (pd.isna(x) & pd.isna(y))))
            if len(changed):
                i = changed[0]
                lines.append(f"{name}, {column}: {len(changed)} of {len(b)} values changed, "
                             f"e.g. {b.index[i]} {x[i]!s} instead of {y[i]!s}")
    return lines


def _likely_cause(record: dict) -> str:
    """What differs between today's environment and the one the run was made in."""
    then, now = record["provenance"], run_provenance()
    pairs = [(p, v, now["packages"].get(p)) for p, v in then["packages"].items()]
    pairs.append(("Python", then["python"], platform.python_version()))
    versions = [f"{name} {old} -> {new}" for name, old, new in pairs if old != new]
    if versions:
        text = "Versions differ from the A1 run, which may be the cause: " + ", ".join(versions) + "."
    else:
        text = ("Python and package versions are those of the A1 run, so the likely cause is a "
                "change in volatility_pipeline/.")
    if then["platform"] != now["platform"]:
        text += f" (The system changed too: {then['platform']} -> {now['platform']}.)"
    return text


def _fail_if(problems: list[str], run):
    if problems:
        pytest.fail("\n".join([f"{run.market}, {run.label}", *problems, _likely_cause(run.record)]),
                    pytrace=False)


def test_settings(any_run):
    """Every setting of the run has the same value in the package, whatever its name is now."""
    run = _load(any_run)
    now, then = _settings(any_run), current_names(run.config)
    # Settings of A1_main.ipynb that the package does not have: where and how the run was
    # saved and computed, or another name for a value it has.
    only_then = {"ALPHA_DIST", "EXPORT_DIR", "EXPORT_RESULTS", "LSTM_PARALLEL_JOBS", "TRAIN_START"}
    where = {"EXPORT_ROOT"}                               # the folder is not a result
    _fail_if([f"{name} is not in the package any more; if it was renamed, add it to RENAMED in "
              f"settings.py" for name in sorted(set(then) - set(now) - only_then)]
             + [f"{name} is {now[name]!r}, the run had {_plain(value)!r}"
                for name, value in then.items()
                if name in now and name not in where and _plain(value) != now[name]], run)


def test_data_and_tests(any_run):
    run = _load(any_run)
    c, market = _settings(any_run), run.market_data()
    problems = _table_changes(
        data_tables(c, market) | forecast_tables(c, market, run.results), run)
    actual = run.results[MODELS[0]].actuals
    proxy = market.proxies[c["VARIANCE_PROXY"]].reindex(actual.index)
    if not (proxy.to_numpy() == actual.to_numpy()).all():
        problems.append("the scoring proxy changed")
    if not market.roll_days.equals(run.roll_days):
        problems.append("the contract-roll days changed")
    _fail_if(problems, run)


def test_insample_tables(recomputed_run):
    run = _load(recomputed_run)
    _fail_if(_table_changes(
        insample_tables(_settings(recomputed_run), run.market_data(), MODELS), run), run)


@pytest.mark.parametrize("model", MODELS)
def test_forecasts(recomputed_run, model, recomputed):
    new = recomputed[recomputed_run]
    if isinstance(new, Exception):
        pytest.fail(f"{recomputed_run} could not be estimated: {new}", pytrace=False)
    run = _load(recomputed_run)
    r = compare(new[model].forecasts,
                run.results[model].forecasts.iloc[:len(new[model].forecasts)])
    if r["different"]:
        size = f", by up to {100 * r['largest']:.2g}% (on {r['on']})" if r["largest"] is not None else ""
        _fail_if([f"{model}: {r['different']} of {r['days']} forecasts changed{size}"], run)


def test_the_guard_covers_every_model():
    for name in RUNS:
        assert list(_load(name).results) == MODELS


def test_compare_notices_the_smallest_change():
    idx = pd.period_range("2022-07-01", periods=3, freq="D")
    saved = pd.Series([1e-4, 2e-4, 3e-4], index=idx)
    assert compare(saved.copy(), saved)["different"] == 0
    nudged = saved.copy()
    nudged.iloc[1] = np.nextafter(nudged.iloc[1], 1)
    assert compare(nudged, saved)["different"] == 1
    nudged.iloc[2] = np.nan
    assert compare(nudged, saved)["different"] == 2
    assert compare(saved.iloc[1:], saved)["different"] == 3
