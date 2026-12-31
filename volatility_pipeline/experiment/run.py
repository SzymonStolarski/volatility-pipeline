"""
From settings to a saved run.

    run_experiment   prepare the data, forecast with every model, compute the tables,
                     save everything, and return the saved run
    forecast         only the forecasts, nothing saved
"""
from __future__ import annotations

import time
from tempfile import TemporaryDirectory
from typing import Mapping

import pandas as pd

from ..data import PreparedSeries, describe_source, load_ohlc, prepare_from_settings
from ..evaluation.saved_runs import MARKET_NAMES
from ..evaluation import (
    ForecastResult, RollingEvaluator, SavedRun, equal_weight_combination, export_run, load_run,
    run_directory,
)
from .models import EQUAL_WEIGHT, build_models, garch_name, group_of, model_names
from .progress import progress_view
from .settings import differences, settings
from .tables import data_tables, forecast_tables, insample_tables


def forecast(c: Mapping, data: PreparedSeries, verbose: bool = True,
             progress=None) -> dict[str, ForecastResult]:
    """
    One-day forecasts of every model over the test period: {name: ForecastResult}.

    All models share one pool of processes. The slowest start first, so that none of
    them is left running alone at the end.
    """
    names = model_names(c)
    members = [garch_name(f, d) for f, d in c["COMBINER_GARCH_SPECS"]]
    needed = set(names) | set(members if EQUAL_WEIGHT in names else [])
    models = {n: make for n, make in build_models(c, data.proxies).items() if n in needed and make}
    for make in models.values():
        make()                              # a wrong model setting fails here, not in an hour

    r = data.returns
    train = r[r.index <= c["TRAIN_END"]]
    test = r[(r.index >= c["TEST_START"]) & (r.index <= c["TEST_END"])]
    evaluator = RollingEvaluator(n_ahead=c["N_AHEAD"], refit_every=c["REFIT_EVERY"],
                                 window_type=c["WINDOW_TYPE"], window_size=c["WINDOW_SIZE"])
    results = evaluator.evaluate_many(
        [(models[n], n) for n in reversed(models)], train, test,
        actuals_series=data.proxies[c["VARIANCE_PROXY"]],
        # Only XGB and LSTM learn from this; the GARCH models do not look at it.
        train_target_series=data.proxies[c["ML_TARGET_PROXY"]] if c["ML_TARGET_PROXY"] else None,
        verbose=verbose, n_jobs=c["PARALLEL_JOBS"], progress=progress)
    if EQUAL_WEIGHT in names:
        results[EQUAL_WEIGHT] = equal_weight_combination(results, members, name=EQUAL_WEIGHT)
    return {n: results[n] for n in names}


def run_experiment(c: Mapping, save: bool = True, verbose: bool = True) -> SavedRun:
    """
    Run the settings `c` and save the result to
    <EXPORT_ROOT>/<TICKER>/<date>_<time>_<RUN_LABEL>/, as A1_main.ipynb does.

    Returns the run as `load_run` reads it from that folder, so what you look at now is
    what you will find on disk later. With save=False you get the same object and no
    folder is kept: the results are gone when the notebook is closed.

    `run.table("timing")` says how long each step and each model took. verbose=False shows
    no progress.
    """
    c = settings(c)
    for name in ("TICKER", "RUN_LABEL") if save else ("TICKER",):
        if not c[name]:
            raise ValueError(f"{name} is not set, e.g. settings(A1, TICKER='BZ=F', RUN_LABEL='main').")
    names = model_names(c)
    folder = run_directory(c["EXPORT_ROOT"], c["TICKER"], c["RUN_LABEL"]) if save else None
    market = MARKET_NAMES.get(c["TICKER"], c["TICKER"])
    view = progress_view(f"{market}, {c['RUN_LABEL'] or 'no label'} ({len(names)} models)",
                         names, c["TEST_LOSS"], verbose)
    try:
        return _run(c, names, folder, view)
    except BaseException as error:          # the stop button too
        view.stopped(error)
        raise


def _run(c: dict, names: list[str], folder, view) -> SavedRun:
    start = time.monotonic()
    seconds = {}

    def timed(step, work, *args):
        view.step(step)
        began = time.monotonic()
        out = work(*args)
        seconds[step] = time.monotonic() - began
        view.step_done(step, seconds[step])
        return out

    def export(directory, tables):
        return export_run(
            directory, results, tables=tables, config=c, group_of=group_of,
            extra={"data": source, "roll_days": [str(d.date()) for d in data.roll_days]},
            metrics=c["REPORT_METRICS"])

    for name, (a1, now) in differences(c).items():
        view.note(f"{name}: {now!r}   (A1: {a1!r})")
    prices, source = load_ohlc(c["TICKER"], c["FULL_DATA_START"], c["FULL_DATA_END"],
                               snapshot=c["DATA_SNAPSHOT"], directory=c["DATA_SNAPSHOT_DIR"])
    for line in describe_source(source).splitlines():
        view.note(line.strip())

    data = timed("returns and proxies", prepare_from_settings, c, prices)
    tables = timed("data tables", data_tables, c, data)
    tables |= timed("in-sample tables", insample_tables, c, data, names)
    results = timed("forecasts", forecast, c, data, view.print_models, view.on_models)
    if folder:
        export(folder, tables)              # hours of forecasts survive a test that fails
    tables |= timed("forecast tables", forecast_tables, c, data, results)
    tables["timing"] = _timing(seconds, results, time.monotonic() - start)

    if folder:
        run = load_run(export(folder, tables))
    else:                                   # written, read back and removed
        with TemporaryDirectory() as directory:
            run = load_run(export(directory, tables)).in_memory()
    loss = {n: r.loss_series(c["TEST_LOSS"]).mean() for n, r in results.items()}
    best = min(loss, key=loss.get)
    view.finish(f"lowest {c['TEST_LOSS'].upper()} {best} ({loss[best]:.4f}), "
                + (f"saved to {folder}" if folder else "not saved"))
    return run


def _timing(steps: dict, results: dict, total: float) -> pd.DataFrame:
    """
    Seconds per step, and below "forecasts" per model and what they were spent on. The
    models run at the same time, so theirs add up to more than the step.
    """
    rows = {}
    for step, s in steps.items():
        rows[step] = {"part_of": "run", "seconds": round(s, 2)}
        if step == "forecasts":
            for name, r in results.items():
                if "seconds" in r.meta:
                    parts = r.meta["seconds"]
                    rows[name] = {"part_of": "forecasts", "seconds": round(sum(parts.values()), 2),
                                  **{k: round(v, 2) for k, v in parts.items()}}
    rows["total"] = {"part_of": "", "seconds": round(total, 2)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("step")
