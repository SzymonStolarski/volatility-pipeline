"""
Article A1's results must not change while the package grows.

Runs only with --a1 (first 30 test days of the two main runs) or --a1-full (every
test day of all six runs). Three layers, so a failure points at its cause:

  data       returns, proxies and roll days rebuilt from the pinned prices
  tables     DM, MCS, robustness, ... recomputed from the saved forecasts
  forecasts  every model estimated again and compared, exactly

The saved runs and prices are not in git. Asked for without them, the guard
fails: a check that could not run must not look like one that passed.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

import a1_guard as guard
from volatility_pipeline.data import repo_root
from volatility_pipeline.evaluation import (
    arch_mcs, dm_matrix, dm_vs_benchmark, exclude_dates, forecast_diagnostics, load_run, mcs,
    rescore,
)

pytestmark = pytest.mark.a1_guard

QUICK_DAYS = 30          # three estimation blocks
JOBS_AT_ONCE = 6


def pytest_generate_tests(metafunc):
    if "forecast_run" in metafunc.fixturenames:
        full = metafunc.config.getoption("--a1-full")
        runs = guard.MAIN_RUNS + (guard.ROBUSTNESS_RUNS if full else ())
        metafunc.parametrize("forecast_run", runs)
    elif "any_run" in metafunc.fixturenames:
        metafunc.parametrize("any_run", guard.MAIN_RUNS + guard.ROBUSTNESS_RUNS)


def _load(name):
    if not (repo_root() / guard.RESULTS / name / "run_config.json").is_file():
        pytest.fail(f"The guard could not run: {guard.RESULTS}/{name} is not on this computer. "
                    f"It needs the A1 results folder and the price files in data/.", pytrace=False)
    return load_run(f"{guard.RESULTS}/{name}")


@pytest.fixture(scope="session")
def recomputed(request, tmp_path_factory):
    """{(run, model): comparison}; all jobs run once, several at a time."""
    full = request.config.getoption("--a1-full")
    runs = guard.MAIN_RUNS + (guard.ROBUSTNESS_RUNS if full else ())
    for name in runs:
        _load(name)
    folder = tmp_path_factory.mktemp("a1")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

    def job(task):
        (groups, name), k = task
        out = folder / f"{k}.json"
        done = subprocess.run(
            [sys.executable, guard.__file__, f"{guard.RESULTS}/{name}", groups,
             "all" if full else str(QUICK_DAYS), str(out)],
            cwd=repo_root(), env=env, capture_output=True, text=True)
        if done.returncode:
            return name, groups, done.stderr[-1500:]
        return name, groups, json.loads(out.read_text())

    found, crashed = {}, {}
    tasks = [((g, n), k) for k, (g, n) in enumerate((g, n) for g in guard.JOBS for n in runs)]
    with ThreadPoolExecutor(JOBS_AT_ONCE) as pool:
        for name, groups, result in pool.map(job, tasks):
            if isinstance(result, str):
                crashed[name] = f"{crashed.get(name, '')}\n[{groups}] {result}"
            else:
                found.update({(name, model): r for model, r in result.items()})
    return found, crashed


def _changes(new: pd.DataFrame, saved: pd.DataFrame, what: str) -> list[str]:
    """One line per column that is not exactly as saved."""
    if set(new.index) != set(saved.index) or list(new.columns) != list(saved.columns):
        return [f"{what}: other rows or columns than saved"]
    new, lines = new.loc[saved.index], []
    for column in saved.columns:
        a, b = new[column], saved[column]
        changed = ~((a == b) | (a.isna() & b.isna()))
        if changed.any():
            row = changed.idxmax()
            lines.append(f"{what}, {column}: {changed.sum()} of {len(b)} values changed, "
                         f"e.g. {row} {a[row]!s} instead of {b[row]!s}")
    return lines


def _fail_if(problems: list[str], run):
    if not problems:
        return
    lines = [f"{run.market}, {run.label}", *problems, guard.likely_cause(run.record)]
    pytest.fail("\n".join(lines), pytrace=False)


def test_data_preparation(any_run):
    run = _load(any_run)
    c, market = run.config, run.market_data()
    r = market.returns
    windows = {"Training window": r[r.index <= c["TRAIN_END"]],
               "Test window": r[r.index >= c["TEST_START"]], "Full sample": r}
    stats = ["count", "mean", "std", "min", "max"]
    problems = _changes(pd.DataFrame({k: v.agg(stats) for k, v in windows.items()}).T,
                        run.table("descriptive_stats")[stats], "returns")
    problems += _changes(market.diagnostics, run.table("proxy_diagnostics"), "proxies")
    actual = run.results[guard.MODELS[0]].actuals
    proxy = market.proxies[c["VARIANCE_PROXY"]].reindex(actual.index)
    if not (proxy.to_numpy() == actual.to_numpy()).all():
        problems.append("the scoring proxy changed")
    if not market.roll_days.equals(run.roll_days):
        problems.append("the contract-roll days changed")
    _fail_if(problems, run)


def test_tables(any_run):
    run = _load(any_run)
    c, res = run.config, run.results
    boot = dict(loss=c["TEST_LOSS"], n_boot=c["N_BOOT"], seed=c["RANDOM_SEED"],
                block_size=c["MCS_BLOCK_SIZE"])
    scored = {"main": res,
              "scored on r^2": rescore(res, run.market_data().proxies["squared"], "squared"),
              "without roll days": exclude_dates(res, run.roll_days)}
    robust = pd.DataFrame({f"{name} | {m}": {n: r.metrics()[m] for n, r in s.items()}
                           for name, s in scored.items() for m in ("QLIKE", "RMSE")})
    _fail_if([
        *_changes(dm_vs_benchmark(res, benchmark=c["DM_BENCHMARK"], loss=c["TEST_LOSS"],
                                  h=c["N_AHEAD"], alpha=c["DM_ALPHA"]),
                  run.table("dm_vs_benchmark"), "DM"),
        *_changes(dm_matrix(res, h=c["N_AHEAD"], loss=c["TEST_LOSS"])[1].astype(float),
                  run.table("dm_pairwise_pvalues"), "DM pairs"),
        *_changes(arch_mcs(res, size=c["MCS_ALPHA"], **boot), run.table("mcs_arch"), "MCS (arch)"),
        *_changes(mcs(res, alpha=c["MCS_ALPHA"], **boot).summary(mark_early_stop=True),
                  run.table("mcs_own"), "MCS (own)"),
        *_changes(forecast_diagnostics(res, warn=False), run.table("forecast_diagnostics"),
                  "forecast diagnostics"),
        *_changes(robust, run.table("robustness")[robust.columns], "robustness"),
    ], run)


@pytest.mark.parametrize("model", guard.MODELS)
def test_forecasts(forecast_run, model, recomputed):
    found, crashed = recomputed
    if (forecast_run, model) not in found:
        pytest.fail(f"{model} could not be estimated:{crashed.get(forecast_run, ' no output')}",
                    pytrace=False)
    r = found[forecast_run, model]
    if r["different"]:
        size = f", by up to {100 * r['largest']:.2g}% (on {r['on']})" if r["largest"] is not None else ""
        _fail_if([f"{model}: {r['different']} of {r['days']} forecasts changed{size}"],
                 _load(forecast_run))


def test_the_guard_covers_every_model():
    for name in guard.MAIN_RUNS + guard.ROBUSTNESS_RUNS:
        assert set(_load(name).results) == set(guard.MODELS)


def test_compare_notices_the_smallest_change():
    idx = pd.period_range("2022-07-01", periods=3, freq="D")
    saved = pd.Series([1e-4, 2e-4, 3e-4], index=idx)
    assert guard.compare(saved.copy(), saved)["different"] == 0
    nudged = saved.copy()
    nudged.iloc[1] = np.nextafter(nudged.iloc[1], 1)
    assert guard.compare(nudged, saved)["different"] == 1
    nudged.iloc[2] = np.nan
    assert guard.compare(nudged, saved)["different"] == 2
    assert guard.compare(saved.iloc[1:], saved)["different"] == 3
