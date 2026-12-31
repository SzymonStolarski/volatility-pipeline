from __future__ import annotations
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Callable, Literal
import multiprocessing
import time
import numpy as np
import pandas as pd
from .metrics import metrics_summary, compute_loss


# ---------------------------------------------------------------------------
# Module-level helper required for pickling in ProcessPoolExecutor.
# Must NOT be a lambda or a nested function.
# ---------------------------------------------------------------------------

# In a worker process: the shared list of test days done, one number per model, from
# which evaluate_many reports progress. -1: not started; 0: in the first estimation.
_days_done = None


def _share_days_done(days_done) -> None:
    global _days_done
    _days_done = days_done


def _evaluate_spec(
    evaluator: "RollingEvaluator",
    factory: Callable,
    name: str,
    train_returns: pd.Series,
    test_returns: pd.Series,
    actuals_series: pd.Series | None = None,
    train_target_series: pd.Series | None = None,
    position: int = 0,
) -> tuple[str, "ForecastResult"]:
    """Worker function for parallel evaluation of a single model spec."""
    def on_day(days):
        _days_done[position] = days
    return name, evaluator.evaluate(
        factory, name, train_returns, test_returns,
        actuals_series=actuals_series,
        train_target_series=train_target_series,
        verbose=False, on_day=on_day,
    )


@dataclass
class ForecastResult:
    """Out-of-sample forecast results for a single model."""
    name: str
    forecasts: pd.Series          # one-step-ahead conditional variance forecasts
    actuals: pd.Series            # realized variance proxy
    refit_indices: list[int] = field(default_factory=list)
    proxy: str = "squared_returns"       # variance proxy the forecasts are SCORED against
    train_target: str = "squared_returns"  # proxy the ML models were TRAINED on
    # These two are usually the same and separating them is the point of the
    # `train_target_series` argument: it isolates how much of an ML model's
    # performance comes from the information in a proxy rather than from the
    # model class. It is recorded here rather than left implicit because a
    # results table that mixes the two is unreadable after the fact, and
    # because the GARCH family ignores it entirely (no regression target),
    # so only some rows of a joint table are affected by it at all.
    meta: dict = field(default_factory=dict)
    # Facts about how the forecasts were produced, filled by RollingEvaluator:
    # n_refits, and for the ML models the tuning cadence, the number of
    # searches actually run, and the hyperparameters of the last fit; also
    # `seconds`, the time spent on the first estimation (with the tuning), the
    # later ones, and the daily updates and forecasts. It is
    # carried on the result because under evaluate_many(n_jobs != 1) the model
    # objects live and die inside worker processes; the result is the only
    # thing that comes back.

    @property
    def errors(self) -> pd.Series:
        """Forecast error: forecast minus actual."""
        return self.forecasts - self.actuals

    def metrics(self) -> dict:
        """Return dict with RMSE, MAE, MSE, QLIKE."""
        return metrics_summary(self.forecasts.values, self.actuals.values)

    def loss_series(self, loss: str = "squared") -> pd.Series:
        """Per-period loss series, used by DM test and MCS."""
        return pd.Series(
            compute_loss(self.forecasts.values, self.actuals.values, loss),
            index=self.forecasts.index,
            name=loss,
        )

    def with_actuals(self, actuals: pd.Series, proxy: str | None = None) -> "ForecastResult":
        """
        Same forecasts, scored against a different proxy.

        For robustness checks of the yardstick (e.g. the r^2 column): the
        models are not refitted, only the realized series they are compared
        with changes. Raises if `actuals` misses any forecast date.
        """
        a = actuals.reindex(self.forecasts.index)
        if a.isna().any():
            raise ValueError(
                f"[{self.name}] new actuals miss {int(a.isna().sum())} of "
                f"{len(a)} forecast dates; pass a proxy covering the test period."
            )
        return replace(
            self,
            actuals=a.astype(float),
            proxy=proxy or actuals.name or "custom",
            meta=dict(self.meta),
        )

    def drop_dates(self, dates) -> "ForecastResult":
        """
        The same evaluation without the given dates, e.g. contract-roll days.

        Forecasts are NOT recomputed: this scores the existing run on a subset
        of days. Comparing it with a run on data from which those days were
        removed separates "different days scored" from "different data
        estimated on". `refit_indices` keep referring to the full run.
        """
        idx = self.forecasts.index
        keep = ~idx.isin(_coerce_dates(dates, idx))
        meta = dict(self.meta)
        meta["dates_dropped"] = int((~keep).sum())
        return replace(self, forecasts=self.forecasts[keep],
                       actuals=self.actuals[keep], meta=meta)

    def __repr__(self) -> str:
        m = self.metrics()
        target_note = (
            "" if self.train_target == self.proxy
            else f", train_target={self.train_target!r}"
        )
        return (
            f"ForecastResult(name={self.name!r}, n={len(self.forecasts)}, "
            f"proxy={self.proxy!r}{target_note}, RMSE={m['RMSE']:.6e})"
        )


def _coerce_dates(dates, like: pd.Index) -> pd.Index:
    """Express `dates` in the index type of `like` (PeriodIndex or DatetimeIndex)."""
    if isinstance(like, pd.PeriodIndex):
        if isinstance(dates, pd.PeriodIndex):
            return dates.asfreq(like.freq)
        return pd.PeriodIndex(pd.DatetimeIndex(dates), freq=like.freq)
    if isinstance(dates, pd.PeriodIndex):
        return dates.to_timestamp()
    return pd.DatetimeIndex(dates)


def _run_meta(model, n_refits: int) -> dict:
    """What a fitted model can tell about how it was produced."""
    meta: dict = {"n_refits": n_refits}
    tune = getattr(model, "tune", None)
    if tune is not None:
        meta["tune"] = tune
    cache = getattr(model, "tuning_cache", None)
    if cache is not None:
        meta["n_searches"] = cache.n_searches
    hp = getattr(model, "hyperparameters", None)
    if callable(hp):
        meta["hyperparameters"] = hp()
    return meta


class RollingEvaluator:
    """
    Out-of-sample evaluator supporting expanding and sliding windows.

    window_type="expanding" (default): recursive scheme — at step t the model
    uses all returns from the beginning up to t (growing window).

    window_type="sliding": fixed-width scheme — at step t the model uses the
    most recent `window_size` observations, so the window shifts by one at each
    step while its length stays constant. If `window_size` is None it defaults
    to `len(train_returns)`; set it explicitly (e.g. 500 ≈ 2y, 750 ≈ 3y) to run
    a genuinely narrow rolling window that is sensitive to regime shifts. A wide
    sliding window (≈ training length) overlaps almost entirely with the
    expanding window over a short test period and cannot reveal regime effects.

    Parameters are re-estimated every `refit_every` steps in both modes.
    """

    def __init__(
        self,
        n_ahead: int = 1,
        refit_every: int = 10,
        window_type: Literal["expanding", "sliding"] = "expanding",
        window_size: int | None = None,
    ) -> None:
        if n_ahead != 1:
            raise NotImplementedError("Only n_ahead=1 is currently supported.")
        if window_type not in ("expanding", "sliding"):
            raise ValueError("window_type must be 'expanding' or 'sliding'.")
        if window_size is not None and window_size < 1:
            raise ValueError("window_size must be a positive integer or None.")
        self.n_ahead = n_ahead
        self.refit_every = refit_every
        self.window_type = window_type
        self.window_size = window_size

    def evaluate(
        self,
        model_factory: Callable,
        name: str,
        train_returns: pd.Series,
        test_returns: pd.Series,
        actuals_series: pd.Series | None = None,
        train_target_series: pd.Series | None = None,
        verbose: bool = False,
        on_day: Callable[[int], None] | None = None,
    ) -> ForecastResult:
        """
        Run the evaluation loop.

        Parameters
        ----------
        model_factory  : callable() -> model implementing the three-method protocol
                         .fit(returns, target=None), .update(returns) and
                         .forecast_variance(horizon).  `fit` re-estimates
                         parameters; `update` advances the model's state (the
                         GARCH variance recursion, the ML lag window) to the end
                         of the returns it is given WITHOUT re-estimating.
        name           : display label for this model
        train_returns  : initial training window (log returns as pd.Series);
                         also sets the fixed window length when window_type="sliding"
        test_returns   : evaluation period (log returns as pd.Series)
        actuals_series : pre-computed variance proxy (e.g. Garman-Klass or
                         Parkinson).  Reindexed onto test_returns.index and used
                         to SCORE the forecasts.  If None, squared log-returns.
        train_target_series
                       : proxy the ML models are TRAINED against, when it should
                         differ from the one they are scored against.  None (the
                         default) means "train on the scoring proxy", which is
                         the sensible default and the previous behaviour.

                         Passing a different series decouples the two, which is
                         what separates a model-class effect from an
                         information-set effect: an ML model trained on
                         Garman-Klass sees the daily RANGE, while a GARCH model
                         sees only close-to-close returns, so part of any ML
                         advantage is the extra information rather than the
                         model. Training the same ML models on r^2 and scoring
                         them on the same proxy as before splits the two apart.

                         The GARCH family ignores this entirely — it is
                         estimated by QMLE on returns and has no regression
                         target — so it only moves the ML and hybrid rows.

                         Must cover the training window; a series that does not
                         raises, rather than quietly training on something else.
        verbose        : print a line each time the model is re-fitted
        on_day         : called with the number of test days done, first with 0
        """
        on_day = on_day or (lambda days: None)
        on_day(0)
        all_returns = pd.concat([train_returns, test_returns])
        n_train = len(train_returns)
        n_test = len(test_returns)

        # What the ML models learn against. Defaults to the scoring proxy, so
        # that by default a model is trained on the quantity it is judged by.
        target_source = (
            train_target_series if train_target_series is not None else actuals_series
        )
        explicit = train_target_series is not None

        train_target = None
        train_target_name = "squared_returns"
        if target_source is not None:
            candidate = target_source.reindex(all_returns.index)
            if candidate.notna().all():
                train_target = candidate
                train_target_name = target_source.name or "custom"
            elif explicit:
                # An explicit request that cannot be honoured must not be
                # downgraded in silence: the caller would get models trained on
                # r^2 while believing they were trained on the series they
                # passed, and nothing downstream would show the difference.
                n_missing = int(candidate.isna().sum())
                raise ValueError(
                    f"[{name}] train_target_series covers the training window "
                    f"incompletely ({n_missing} of {len(candidate)} values are "
                    f"NaN after reindexing onto train+test). The ML models "
                    f"cannot be trained on it. Pass a proxy computed over the "
                    f"full history, or None to train on the scoring proxy."
                )
            # Not explicit and incomplete: the caller supplied a test-only
            # scoring proxy, which is legitimate. Fall back to r^2 for
            # training, but record that on the result rather than hiding it.

        # Sliding-window width: explicit window_size, else full training length.
        width = self.window_size if self.window_size is not None else n_train
        if self.window_type == "sliding" and width > n_train:
            raise ValueError(
                f"window_size ({width}) cannot exceed training length ({n_train})."
            )

        forecasts = np.empty(n_test)
        refit_indices: list[int] = []
        model = None

        fit_start = 0
        seconds = {"first_estimation": 0.0, "re_estimations": 0.0, "daily_updates": 0.0}

        for i in range(n_test):
            started = time.monotonic()
            if i % self.refit_every == 0:
                if self.window_type == "sliding":
                    # Window of `width` obs ending just before the forecast point.
                    # fit_start is held for the whole block, so within a block
                    # the state is filtered from the same origin the parameters
                    # were estimated on (the window grows from `width` to
                    # `width + refit_every - 1` before sliding again).
                    fit_start = n_train + i - width
                else:
                    fit_start = 0
                current_train = all_returns.iloc[fit_start : n_train + i]
                model = model_factory()
                try:
                    model.fit(
                        current_train,
                        target=None if train_target is None
                        else train_target.iloc[fit_start : n_train + i],
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"[{name}] Fitting failed at test step {i}: {exc}"
                    ) from exc
                refit_indices.append(i)
                if verbose:
                    print(f"  [{name}] re-fitted at step {i}/{n_test} ({self.window_type})")
            else:
                # Between re-estimations the parameters are held fixed but the
                # state must still advance, otherwise forecast_variance() would
                # return the value computed at the last re-fit and this would
                # not be a one-step-ahead evaluation.
                if not hasattr(model, "update"):
                    raise TypeError(
                        f"[{name}] {type(model).__name__} has no update(returns) method. "
                        f"Models must implement fit/update/forecast_variance; without "
                        f"update the forecast would be frozen between re-fits."
                    )
                try:
                    model.update(all_returns.iloc[fit_start : n_train + i])
                except Exception as exc:
                    raise RuntimeError(
                        f"[{name}] State update failed at test step {i}: {exc}"
                    ) from exc

            fc = model.forecast_variance(horizon=self.n_ahead)
            forecasts[i] = float(fc[0])
            part = ("first_estimation" if i == 0 else
                    "re_estimations" if i % self.refit_every == 0 else "daily_updates")
            seconds[part] += time.monotonic() - started
            on_day(i + 1)

        if actuals_series is not None:
            actuals = actuals_series.reindex(test_returns.index).values
            proxy_name = actuals_series.name or "custom"
        else:
            actuals = test_returns.values ** 2
            proxy_name = "squared_returns"

        return ForecastResult(
            name=name,
            forecasts=pd.Series(forecasts, index=test_returns.index),
            actuals=pd.Series(actuals, index=test_returns.index),
            refit_indices=refit_indices,
            proxy=proxy_name,
            train_target=train_target_name,
            meta={**_run_meta(model, len(refit_indices)), "seconds": seconds},
        )

    def evaluate_many(
        self,
        specs: list[tuple[Callable, str]],
        train_returns: pd.Series,
        test_returns: pd.Series,
        actuals_series: pd.Series | None = None,
        train_target_series: pd.Series | None = None,
        verbose: bool = True,
        n_jobs: int = 1,
        progress: Callable[[dict, int, dict], None] | None = None,
    ) -> dict[str, ForecastResult]:
        """
        Evaluate multiple models, optionally in parallel.

        Parameters
        ----------
        specs          : list of (factory_callable, name) tuples.
                         For parallel execution (n_jobs != 1) factory callables
                         MUST be picklable — use ``functools.partial`` instead
                         of ``lambda``.
        actuals_series : variance proxy the forecasts are SCORED against
                         (passed through to evaluate())
        train_target_series
                       : variance proxy the ML models are TRAINED on, when it
                         should differ from the scoring one. None trains on the
                         scoring proxy. See evaluate() for why decoupling them
                         separates a model effect from an information effect.
        n_jobs         : number of parallel worker processes.
                         1  → sequential (default, safe with any factory).
                         -1 → use all available CPU cores.
                         N  → use N worker processes.
        progress       : called about once a second, and at the end, with
                         {name: test days done, -1 before it starts}, the number of
                         test days, and {name: result} of the finished models.

        Notes
        -----
        When n_jobs != 1 each model runs in a separate process via
        ``concurrent.futures.ProcessPoolExecutor``.  Results are returned in
        the same order as *specs* regardless of completion order.
        Verbose per-step output is suppressed in workers; a single summary
        line is printed per model once it completes.

        A model that fails, or the notebook's stop button, ends the other models
        at once.
        """
        names = [name for _, name in specs]
        if n_jobs == 1:
            results: dict[str, ForecastResult] = {}
            days_done = [-1] * len(specs)
            last_report = 0.0

            def report(position, days):
                nonlocal last_report
                days_done[position] = days
                if progress and time.monotonic() - last_report >= 1:
                    progress(dict(zip(names, days_done)), len(test_returns), results)
                    last_report = time.monotonic()

            for position, (factory, name) in enumerate(specs):
                if verbose:
                    print(f"Evaluating {name}...")
                results[name] = self.evaluate(
                    factory, name, train_returns, test_returns,
                    actuals_series=actuals_series,
                    train_target_series=train_target_series,
                    verbose=verbose, on_day=partial(report, position),
                )
            if progress:
                progress(dict(zip(names, days_done)), len(test_returns), results)
            return results

        # ------------------------------------------------------------------
        # Parallel path
        # ------------------------------------------------------------------
        workers = multiprocessing.cpu_count() if n_jobs == -1 else n_jobs
        if verbose:
            print(
                f"Parallel evaluation: {len(specs)} models "
                f"on {workers} worker process(es)..."
            )

        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

        results: dict[str, ForecastResult] = {}
        days_done = multiprocessing.Array("i", [-1] * len(specs), lock=False)
        with ProcessPoolExecutor(max_workers=workers, initializer=_share_days_done,
                                 initargs=(days_done,)) as executor:
            future_to_name = {
                executor.submit(
                    _evaluate_spec, self, factory, name,
                    train_returns, test_returns, actuals_series,
                    train_target_series, position,
                ): name
                for position, (factory, name) in enumerate(specs)
            }
            running = set(future_to_name)
            try:
                while running:
                    finished, running = wait(running, timeout=1 if progress else None,
                                             return_when=FIRST_COMPLETED)
                    for future in finished:
                        name, result = future.result()
                        results[name] = result
                        if verbose:
                            m = result.metrics()
                            took = sum(result.meta["seconds"].values())
                            print(f"  [{name}] done  RMSE={m['RMSE']:.4e}  ({took:.0f} s)")
                    if progress:
                        progress(dict(zip(names, days_done)), len(test_returns), results)
            except BaseException:
                executor.terminate_workers()
                raise

        # Preserve original spec order
        return {name: results[name] for _, name in specs if name in results}
