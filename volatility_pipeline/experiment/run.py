"""
From settings to a saved run.

    run_experiment   prepare the data, forecast with every model, compute the tables,
                     save everything, and return the saved run
    forecast         only the forecasts, nothing saved
"""
from __future__ import annotations

import time
from typing import Mapping

from ..data import PreparedSeries, describe_source, load_ohlc, prepare_from_settings
from ..evaluation import (
    ForecastResult, RollingEvaluator, SavedRun, equal_weight_combination, export_run, load_run,
    run_directory,
)
from .models import EQUAL_WEIGHT, build_models, garch_name, group_of, model_names
from .settings import differences, settings
from .tables import data_tables, forecast_tables, insample_tables


def forecast(c: Mapping, data: PreparedSeries, verbose: bool = True) -> dict[str, ForecastResult]:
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
        verbose=verbose, n_jobs=c["PARALLEL_JOBS"])
    if EQUAL_WEIGHT in names:
        results[EQUAL_WEIGHT] = equal_weight_combination(results, members, name=EQUAL_WEIGHT)
    return {n: results[n] for n in names}


def run_experiment(c: Mapping, verbose: bool = True) -> SavedRun:
    """
    Run the settings `c` and save the result to
    <EXPORT_ROOT>/<TICKER>/<date>_<time>_<RUN_LABEL>/, as A1_main.ipynb does.

    Returns the run as `load_run` reads it from that folder, so what you look at now is
    what you will find on disk later.
    """
    c = settings(c)
    for name in ("TICKER", "RUN_LABEL"):
        if not c[name]:
            raise ValueError(f"{name} is not set, e.g. settings(A1, TICKER='BZ=F', RUN_LABEL='main').")
    names = model_names(c)
    folder = run_directory(c["EXPORT_ROOT"], c["TICKER"], c["RUN_LABEL"])
    say = print if verbose else (lambda *a: None)
    start = time.monotonic()

    say(f"{c['TICKER']}, {c['RUN_LABEL']}: {len(names)} models")
    for name, (a1, now) in differences(c).items():
        say(f"  {name}: {now!r}   (A1: {a1!r})")
    prices, source = load_ohlc(c["TICKER"], c["FULL_DATA_START"], c["FULL_DATA_END"],
                               snapshot=c["DATA_SNAPSHOT"], directory=c["DATA_SNAPSHOT_DIR"])
    say(describe_source(source))
    data = prepare_from_settings(c, prices)

    def save(tables):
        return export_run(
            folder, results, tables=tables, config=c, group_of=group_of,
            extra={"data": source, "roll_days": [str(d.date()) for d in data.roll_days]},
            metrics=c["REPORT_METRICS"])

    tables = data_tables(c, data) | insample_tables(c, data, names)
    results = forecast(c, data, verbose)
    save(tables)                            # hours of forecasts survive a test that fails
    out = save(tables | forecast_tables(c, data, results))
    say(f"Saved after {(time.monotonic() - start) / 60:.1f} min to {out}")
    return load_run(out)
