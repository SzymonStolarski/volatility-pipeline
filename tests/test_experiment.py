"""
Tests for running from settings (volatility_pipeline/experiment).

What must hold: the package's A1 settings are those of A1_main.ipynb, a mistake in a
setting is an error before anything is computed, and a run is saved in the same form as
a notebook's. That the numbers equal the article's is checked by test_a1_guard.py.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from volatility_pipeline.data import load_ohlc, prepare_from_settings, repo_root
from volatility_pipeline.evaluation import collect_config, run_directory
from volatility_pipeline.experiment import (
    A1, GROUP_COLOURS, build_models, differences, forecast, group_of, model_names, run_experiment,
    settings,
)
from volatility_pipeline.experiment.settings import RUN_SETTINGS, _plain


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def test_a1_holds_the_settings_of_the_notebook():
    cells = json.loads((repo_root() / "A1_main.ipynb").read_text(encoding="utf-8"))["cells"]
    cell = next(s for s in ("".join(c["source"]) for c in cells) if "\nGARCH_SPECS = [" in s)
    namespace = {"os": os, "run_directory": run_directory}
    exec(cell, namespace)
    notebook = {k: _plain(v) for k, v in collect_config(namespace).items()}
    # Settings added after A1 are not in the notebook; the A1 guard shows they change nothing.
    assert {k: v for k, v in notebook.items() if k in A1} == {k: A1[k] for k in notebook if k in A1}
    # What is left names the run, or has no effect on a result.
    assert set(notebook) - set(A1) - set(RUN_SETTINGS) == {
        "EXPORT_DIR", "EXPORT_RESULTS", "LSTM_PARALLEL_JOBS", "TRAIN_START"}


def test_a1_cannot_be_changed():
    with pytest.raises(TypeError):
        A1["REFIT_EVERY"] = 5
    settings(A1)["REFIT_EVERY"] = 5
    assert A1["REFIT_EVERY"] == 10


@pytest.mark.parametrize("change, message", [
    ({"ROLL_HANDLNG": "drop"}, "Did you mean ROLL_HANDLING"),
    ({"roll_handling": "drop"}, "Did you mean ROLL_HANDLING"),
    ({"ROLL_HANDLING": "dropped"}, "ROLL_HANDLING is 'dropped'"),
    ({"VARIANCE_PROXY": "yang_zhang"}, "VARIANCE_PROXY is"),
    ({"TEST_LOSS": "QLIKE"}, "TEST_LOSS is"),
    ({"COMBINER_MODELS": "xgb"}, "it is a list"),
    ({"COMBINER_MODELS": None}, "it is a list"),
    ({"MODELS": "GARCH-T"}, "list of names"),
    ({"HYBRID_SPECS": [("GARCH", "t", "feature")]}, "an entry looks like"),
    ({"HYBRID_SPECS": [("GARCH", "t")]}, "an entry looks like"),
    ({"WINDOW_SIZE": 750}, "no effect"),
    ({"TEST_START": "2022-01-03"}, "must come after"),
    ({"TICKER": "XX=F"}, "no contract-roll rule"),
])
def test_a_wrong_setting_is_an_error(change, message):
    with pytest.raises(ValueError, match=message):
        settings(A1, **change)


def test_settings_that_follow_another_one():
    c = settings(A1, ML_N_LAGS=20, PROXY_FLOOR_Q=None, GARCH_SPECS=[("GARCH", "t")])
    assert (c["XGB_N_LAGS"], c["HYBRID_N_LAGS"], c["LSTM_LOOKBACK"]) == (20, 20, 20)
    assert (c["ML_TARGET_FLOOR_Q"], c["REALGARCH_FLOOR_Q"]) == (0.01, 0.001)
    assert c["COMBINER_GARCH_SPECS"] == (("GARCH", "t"),)
    # Set itself, it stays, also when these settings are the starting point of others.
    own = settings(A1, LSTM_LOOKBACK=5)
    assert (own["LSTM_LOOKBACK"], own["XGB_N_LAGS"]) == (5, 10)
    later = settings(own, ML_N_LAGS=20)
    assert (later["LSTM_LOOKBACK"], later["XGB_N_LAGS"]) == (5, 20)
    assert settings(later) == later


def test_differences_name_what_changed_and_not_how_the_run_is_called():
    assert differences(settings(A1, TICKER="NG=F", RUN_LABEL="main")) == {}
    c = settings(A1, TICKER="NG=F", RUN_LABEL="x", ROLL_HANDLING="drop")
    assert differences(c) == {"ROLL_HANDLING": ("adjust", "drop")}
    assert differences(c, start=c) == {}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def test_model_names_groups_and_selection():
    c = settings(A1, HYBRID_SPECS=[("GARCH", "normal", "features"), ("EGARCH", "t", "residual")])
    names = model_names(c)
    groups = {n: group_of(n) for n in names}
    assert len(names) == 16 + 4 and set(groups.values()) <= set(GROUP_COLOURS)
    assert groups["XGB-GARCH-NORMAL-feat"] == "XGB Hybrid (features)"
    assert groups["LSTM-EGARCH-T-resid"] == "LSTM Hybrid (residual)"
    # The order is the reporting order, however MODELS lists them.
    assert model_names(settings(A1, MODELS=["LSTM-COMB", "GARCH-T"])) == ["GARCH-T", "LSTM-COMB"]
    with pytest.raises(ValueError, match="GARCH-X"):
        model_names(settings(A1, MODELS=["GARCH-X"]))
    with pytest.raises(ValueError, match="listed twice.*GARCH-T"):
        model_names(settings(A1, GARCH_SPECS=[("GARCH", "t"), ("GARCH", "t")]))


def test_the_settings_reach_the_models():
    c = settings(A1, ML_N_LAGS=7, RANDOM_SEED=5, XGB_N_TRIALS=3, HYBRID_N_TRIALS=4, ASYM_ORDER=0,
                 LSTM_HIDDEN_SIZE=8, LSTM_WINSOR_LIMITS=[0.02, 0.03])
    measure = pd.Series([1.0], index=pd.PeriodIndex(["2020-01-01"], freq="D"))
    made = {n: make() for n, make in build_models(c, {"garman_klass_overnight": measure}).items() if make}
    assert (made["XGB-Standalone"].n_lags, made["XGB-Standalone"].n_trials) == (7, 3)
    assert (made["XGB-COMB"].n_lags, made["XGB-COMB"].n_trials, made["XGB-COMB"].asym_order) == (7, 4, 0)
    for name in ("LSTM-Standalone", "LSTM-COMB"):
        m = made[name]
        assert (m.lookback, m.hidden_size, m.seed, m.winsor_limits) == (7, 8, 5, (0.02, 0.03))
    assert made["EGARCH-T"].o == 0


# ---------------------------------------------------------------------------
# A whole run, on made-up prices
# ---------------------------------------------------------------------------

@pytest.fixture
def small(tmp_path):
    """Settings of a run that takes seconds; its price file is in tmp_path."""
    n = 700
    rng = np.random.default_rng(1)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.01, n)))
    prices = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close},
                          index=pd.bdate_range("2020-01-01", periods=n, name="Date"))
    load_ohlc("BZ=F", "2020-01-01", "2022-09-06", directory=tmp_path,
              downloader=lambda *a: prices.copy())
    return settings(
        A1, TICKER="BZ=F", RUN_LABEL="small", EXPORT_ROOT=str(tmp_path / "results"),
        DATA_SNAPSHOT_DIR=str(tmp_path), FULL_DATA_START="2020-01-01", FULL_DATA_END="2022-09-06",
        TRAIN_END="2022-06-30", TEST_START="2022-07-01", N_BOOT=50, PARALLEL_JOBS=1,
        GARCH_SPECS=[("GARCH", "normal"), ("GARCH", "t")],
        MODELS=["GARCH-NORMAL", "RealGARCH-garman_klass_overnight", "GARCH-EW"])


def test_a_run_is_saved_and_comes_back_as_a_saved_run(small):
    run = run_experiment(small, verbose=False)
    assert run.path.parent.name == "BZ=F" and run.path.name.endswith("_small")
    # GARCH-T was only estimated for the average, so it is not reported.
    assert list(run.results) == model_names(small) == [
        "GARCH-NORMAL", "RealGARCH-garman_klass_overnight", "GARCH-EW"]
    assert run.groups["GARCH-EW"] == "GARCH equal-weight"
    assert {k: _plain(v) for k, v in run.config.items()} == small
    assert {"descriptive_stats", "garch_coefficients", "realized_garch_parameters", "robustness",
            "dm_vs_benchmark", "mcs_arch", "mcs_own"} <= set(run.tables)
    assert list(run.table("information_criteria").index) == ["GARCH-NORMAL"]
    assert run.market_data().returns.index[-1] >= run.results["GARCH-EW"].forecasts.index[-1]


def test_a_run_without_saving_gives_the_same_and_leaves_no_files(small, tmp_path, capsys):
    saved = run_experiment(small, verbose=False)
    folders = sorted((tmp_path / "results" / "BZ=F").iterdir())
    run = run_experiment(settings(small, RUN_LABEL=None), save=False)
    assert sorted((tmp_path / "results" / "BZ=F").iterdir()) == folders
    assert run.path is None and run.tables == saved.tables and run.groups == saved.groups
    for name in saved.tables:
        if name != "timing":
            pd.testing.assert_frame_equal(run.table(name), saved.table(name))
    assert all(run.results[n].forecasts.equals(r.forecasts) for n, r in saved.results.items())
    assert "not saved" in run.describe() and "not saved" in capsys.readouterr().out
    with pytest.raises(KeyError, match="no table"):
        run.table("nothing")


def test_the_timing_table_covers_steps_and_models(small):
    t = run_experiment(small, save=False, verbose=False).table("timing")
    assert list(t.index) == [
        "returns and proxies", "data tables", "in-sample tables", "forecasts", "forecast tables",
        "total", "GARCH-NORMAL", "RealGARCH-garman_klass_overnight"]
    parts = ["first_estimation", "re_estimations", "daily_updates"]
    models = t.loc["GARCH-NORMAL":]
    assert (models[parts].sum(axis=1) - models["seconds"]).abs().max() < 0.03   # rounding
    assert t.loc[:"forecast tables", "seconds"].sum() <= t.loc["total", "seconds"] + 0.05
    assert t.loc["total", "seconds"] > 0


def test_a_separate_training_target_reaches_only_the_ml_models(small):
    def run(**changes):
        c = settings(small, TEST_END="2022-07-15", XGB_TUNE="never", HYBRID_TUNE="never",
                     HYBRID_SPECS=[("GARCH", "t", "features")], LSTM_HYBRID_SPECS=[],
                     MODELS=["GARCH-T", "RealGARCH-garman_klass_overnight", "XGB-Standalone",
                             "XGB-GARCH-T-feat", "XGB-COMB"], **changes)
        prices, _ = load_ohlc(c["TICKER"], c["FULL_DATA_START"], c["FULL_DATA_END"],
                              directory=c["DATA_SNAPSHOT_DIR"])
        return forecast(c, prepare_from_settings(c, prices), verbose=False)

    same, other = run(), run(ML_TARGET_PROXY="squared")
    changed = {n for n in same if not same[n].forecasts.equals(other[n].forecasts)}
    assert changed == {"XGB-Standalone", "XGB-GARCH-T-feat", "XGB-COMB"}
    assert all(same[n].actuals.equals(other[n].actuals) for n in same)


def test_forecasts_are_kept_when_a_later_table_fails(small, monkeypatch):
    def broken(*args):
        raise RuntimeError("a test failed")
    monkeypatch.setattr("volatility_pipeline.experiment.run.forecast_tables", broken)
    c = settings(small, MODELS=["GARCH-NORMAL"])
    with pytest.raises(RuntimeError, match="a test failed"):
        run_experiment(c, verbose=False)
    folder, = (repo_root() / c["EXPORT_ROOT"] / "BZ=F").iterdir()
    assert (folder / "forecasts.csv").is_file()


def test_a_single_model_can_run_without_the_benchmark(small):
    run = run_experiment(settings(small, MODELS=["GARCH-T"]), verbose=False)
    assert list(run.results) == ["GARCH-T"] and "dm_vs_benchmark" not in run.tables


def test_a_run_needs_a_market_and_a_label():
    for c, missing in ((settings(A1, RUN_LABEL="main"), "TICKER"),
                       (settings(A1, TICKER="BZ=F"), "RUN_LABEL")):
        with pytest.raises(ValueError, match=f"{missing} is not set"):
            run_experiment(c)
