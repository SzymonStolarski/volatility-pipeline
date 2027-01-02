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
    A1, GROUP_COLOURS, build_models, describe_models, differences, duration, forecast, group_of,
    model_names, run_experiment, settings, timing_summary,
)
from volatility_pipeline.experiment.progress import NotebookView
from volatility_pipeline.experiment.settings import FOLLOWS, RENAMED, RUN_SETTINGS, _plain, current_names
from volatility_pipeline.models import (
    LSTM_HYPERPARAMETERS, LSTM_SEARCH_SPACE, XGB_HYPERPARAMETERS, XGB_SEARCH_SPACE,
)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def test_a1_holds_the_settings_of_the_notebook():
    cells = json.loads((repo_root() / "A1_main.ipynb").read_text(encoding="utf-8"))["cells"]
    cell = next(s for s in ("".join(c["source"]) for c in cells) if "\nGARCH_SPECS = [" in s)
    namespace = {"os": os, "run_directory": run_directory}
    exec(cell, namespace)
    notebook = current_names({k: _plain(v) for k, v in collect_config(namespace).items()})
    # Settings added after A1 are not in the notebook; the A1 guard shows they change nothing.
    assert {k: v for k, v in notebook.items() if k in A1} == {k: A1[k] for k in notebook if k in A1}
    # What is left names the run, or has no effect on a result.
    assert set(notebook) - set(A1) - set(RUN_SETTINGS) == {
        "EXPORT_DIR", "EXPORT_RESULTS", "LSTM_PARALLEL_JOBS", "TRAIN_START"}


def test_a1_cannot_be_changed():
    with pytest.raises(TypeError):
        A1["REFIT_EVERY"] = 5
    with pytest.raises(TypeError):
        A1["XGB_STANDALONE_SEARCH_SPACE"]["max_depth"] = (1, 2)
    c = settings(A1)
    c["REFIT_EVERY"], c["XGB_STANDALONE_SEARCH_SPACE"]["max_depth"] = 5, (1, 2)
    assert A1["REFIT_EVERY"] == 10 and A1["XGB_STANDALONE_SEARCH_SPACE"]["max_depth"] == (2, 7)


def test_a1_searches_what_its_notebook_searches():
    """The notebook names no ranges, so it gets those of the models."""
    for kind in ("STANDALONE", "HYBRID"):
        assert A1[f"XGB_{kind}_SEARCH_SPACE"] == _plain(XGB_SEARCH_SPACE)
        assert A1[f"LSTM_{kind}_SEARCH_SPACE"] == _plain(LSTM_SEARCH_SPACE)
    for space, described in ((XGB_SEARCH_SPACE, XGB_HYPERPARAMETERS),
                             (LSTM_SEARCH_SPACE, LSTM_HYPERPARAMETERS)):
        assert list(space) == list(described)


@pytest.mark.parametrize("change, message", [
    ({"ROLL_HANDLNG": "drop"}, "Did you mean ROLL_HANDLING"),
    ({"roll_handling": "drop"}, "Did you mean ROLL_HANDLING"),
    ({"ROLL_HANDLING": "dropped"}, "ROLL_HANDLING is 'dropped'"),
    ({"VARIANCE_PROXY": "yang_zhang"}, "VARIANCE_PROXY is"),
    ({"TEST_LOSS": "QLIKE"}, "TEST_LOSS is"),
    ({"COMBINER_MODELS": "xgb"}, "must be a list"),
    ({"COMBINER_MODELS": None}, "must be a list"),
    ({"MODELS": "GARCH-T"}, "list of names"),
    ({"XGB_HYBRID_SPECS": [("GARCH", "t", "feature")]}, "an entry looks like"),
    ({"XGB_HYBRID_SPECS": [("GARCH", "t")]}, "an entry looks like"),
    ({"WINDOW_SIZE": 750}, "no effect"),
    ({"TEST_START": "2022-01-03"}, "must come after"),
    ({"TICKER": "XX=F"}, "no contract-roll rule"),
    ({"GARCH_SPECS": [("TGARCH", "t")]}, "an entry looks like"),
    ({"GARCH_SPECS": ("GARCH", "t")}, "an entry looks like"),
    ({"REFIT_EVERY": 0}, "whole number from 1"),
    ({"REFIT_EVERY": 2.5}, "whole number from 1"),
    ({"N_AHEAD": 5}, "N_AHEAD is 5"),
    ({"PROXY_FLOOR_Q": 5}, "between 0 and 1"),
    ({"PARALLEL_JOBS": 0}, "-1 for one per core"),
    ({"MCS_BLOCK_SIZE": "root"}, "MCS_BLOCK_SIZE is 'root'"),
    ({"TEST_END": "31.12.2025"}, "a date written as"),
    ({"TEST_END": "2026-12-31"}, "prices end before 2026-06-30"),
    ({"FULL_DATA_START": "2023-01-01"}, "before the data start"),
    # Without these errors, the value would be ignored without a word
    ({"XGB_STANDALONE_PARAMS": {"max_depth": 3}}, "no effect on max_depth: the search chooses that"),
    ({"LSTM_STANDALONE_HIDDEN_SIZE": 64}, "no effect on hidden_size: the search chooses that"),
    # Hyperparameters
    ({"XGB_STANDALONE_SEARCH_SPACE": {}}, "at least one hyperparameter"),
    ({"XGB_STANDALONE_SEARCH_SPACE": {"depth": (2, 4)}}, "'depth' cannot be searched"),
    ({"XGB_HYBRID_SEARCH_SPACE": {"max_depth": (4, 2)}}, "must be \\(lowest, highest\\)"),
    ({"XGB_STANDALONE_SEARCH_SPACE": {"max_depth": (2.5, 4)}}, "a whole number from 1"),
    ({"XGB_STANDALONE_SEARCH_SPACE": {"reg_alpha": (0, 1)}}, "must be above 0"),
    ({"LSTM_STANDALONE_SEARCH_SPACE": {"lookback": [5, 10]}}, "'lookback' cannot be searched"),
    ({"LSTM_STANDALONE_SEARCH_SPACE": {"hidden_size": []}}, "a whole number from 1"),
    ({"XGB_STANDALONE_PARAMS": {"depth": 3}}, "XGBoost has no parameter 'depth'"),
    ({"XGB_STANDALONE_PARAMS": {"max_depth": 0}}, "a whole number from 1"),
    ({"XGB_STANDALONE_PARAMS": {"random_state": 1}}, "the seed is RANDOM_SEED"),
    ({"XGB_STANDALONE_OPTUNA_JOBS": 4}, "must be one of \\(1,\\)"),
    # ... and these would stop a run after all its forecasts
    ({"GARCH_SPECS": [("GARCH", "t")]}, "at least two"),
    ({"COMBINER_GARCH_SPECS": [("GARCH", "t"), ("GARCH", "ged")]}, "are not there"),
    ({"GARCH_SPECS": [], "GARCH_EW": False}, "no GARCH model to combine"),
])
def test_a_wrong_setting_is_an_error(change, message):
    with pytest.raises(ValueError, match=message):
        settings(A1, **change)


def test_settings_that_follow_another_one():
    c = settings(A1, ML_N_LAGS=20, PROXY_FLOOR_Q=None, GARCH_SPECS=[("GARCH", "t")],
                 GARCH_EW=False)
    assert (c["XGB_STANDALONE_N_LAGS"], c["XGB_HYBRID_N_LAGS"]) == (20, 20)
    assert (c["LSTM_STANDALONE_LOOKBACK"], c["LSTM_HYBRID_LOOKBACK"]) == (20, 20)
    assert (c["ML_TARGET_FLOOR_Q"], c["REALGARCH_FLOOR_Q"]) == (0.01, 0.001)
    assert c["COMBINER_GARCH_SPECS"] == (("GARCH", "t"),)
    # Set itself, it stays, also when these settings are the starting point of others.
    own = settings(A1, LSTM_STANDALONE_LOOKBACK=5)
    assert (own["LSTM_STANDALONE_LOOKBACK"], own["XGB_STANDALONE_N_LAGS"]) == (5, 10)
    later = settings(own, ML_N_LAGS=20)
    assert (later["LSTM_STANDALONE_LOOKBACK"], later["XGB_STANDALONE_N_LAGS"]) == (5, 20)
    assert settings(later) == later


def test_the_hybrids_follow_the_standalone_models():
    pairs = [(n, n.replace("STANDALONE", "HYBRID")) for n in A1 if "_STANDALONE_" in n]
    assert len(pairs) == 7 + 14
    assert all(FOLLOWS[hybrid][0] == alone and A1[hybrid] == A1[alone] for alone, hybrid in pairs)

    fixed = dict(XGB_STANDALONE_TUNE="never", XGB_STANDALONE_PARAMS={"max_depth": 3, "gamma": 0.1},
                 LSTM_STANDALONE_TUNE="never", LSTM_STANDALONE_HIDDEN_SIZE=64)
    c = settings(A1, TICKER="BZ=F", **fixed)
    assert all(c[hybrid] == c[alone] for alone, hybrid in pairs)
    assert settings(A1, LSTM_HYBRID_TUNE="never")["LSTM_STANDALONE_TUNE"] == "first"

    # Searched hybrids take over values they do not need. That is no mistake of the user ...
    c = settings(A1, TICKER="BZ=F", **fixed, XGB_HYBRID_TUNE="first", LSTM_HYBRID_TUNE="first")
    assert settings(c) == c
    tuning = describe_models(c)["tuning"]
    assert tuning["XGB-Standalone"] == "none; fixed max_depth 3, gamma 0.1"
    assert tuning["XGB-COMB"] == "once, 50 trials; fixed gamma 0.1"
    assert tuning["LSTM-Standalone"] == "none; fixed hidden_size 64"
    assert tuning["LSTM-COMB"] == "once, 20 trials"
    # ... but the same values set for the hybrids are.
    for own in ({"XGB_HYBRID_PARAMS": {"max_depth": 3}}, {"LSTM_HYBRID_HIDDEN_SIZE": 64}):
        with pytest.raises(ValueError, match="HYBRID_.* has no effect on"):
            settings(A1, **fixed, XGB_HYBRID_TUNE="first", LSTM_HYBRID_TUNE="first", **own)


def test_old_names_are_refused_and_understood_in_saved_runs():
    for old, message in {
            "XGB_TUNE": "XGB_TUNE is now XGB_STANDALONE_TUNE, and XGB_HYBRID_TUNE follows it",
            "HYBRID_TUNE": r"HYBRID_TUNE is now XGB_HYBRID_TUNE\.",
            "LSTM_LR": "LSTM_LR is now LSTM_STANDALONE_LR, and LSTM_HYBRID_LR follows it",
            "HYBRID_SPECS": "HYBRID_SPECS is now XGB_HYBRID_SPECS"}.items():
        with pytest.raises(ValueError, match=message):
            settings(A1, **{old: None})
    assert not set(RENAMED) & set(A1)
    assert {new for names in RENAMED.values() for new in names} <= set(A1)
    saved = {"XGB_TUNE": "never", "HYBRID_TUNE": "first", "LSTM_LR": 0.1, "N_BOOT": 1000}
    assert current_names(saved) == {
        "XGB_STANDALONE_TUNE": "never", "XGB_HYBRID_TUNE": "first", "LSTM_STANDALONE_LR": 0.1,
        "LSTM_HYBRID_LR": 0.1, "N_BOOT": 1000}
    c = settings(A1, XGB_STANDALONE_TUNE="never", XGB_HYBRID_TUNE="first")
    assert "XGB_STANDALONE_TUNE" not in differences(c, start=saved)
    assert differences(c, start=saved)["LSTM_HYBRID_LR"] == (0.1, 0.001)


def test_differences_name_what_changed_and_not_how_the_run_is_called():
    assert differences(settings(A1, TICKER="NG=F", RUN_LABEL="main")) == {}
    c = settings(A1, TICKER="NG=F", RUN_LABEL="x", ROLL_HANDLING="drop")
    assert differences(c) == {"ROLL_HANDLING": ("adjust", "drop")}
    assert differences(c, start=c) == {}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def test_model_names_groups_and_selection():
    c = settings(A1, XGB_HYBRID_SPECS=[("GARCH", "normal", "features"), ("EGARCH", "t", "residual")])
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
    c = settings(A1, ML_N_LAGS=7, RANDOM_SEED=5, ASYM_ORDER=0, XGB_STANDALONE_N_TRIALS=3,
                 XGB_HYBRID_N_TRIALS=4, LSTM_STANDALONE_TUNE="never", LSTM_STANDALONE_HIDDEN_SIZE=8,
                 LSTM_STANDALONE_WINSOR_LIMITS=[0.02, 0.03])
    measure = pd.Series([1.0], index=pd.PeriodIndex(["2020-01-01"], freq="D"))
    made = {n: make() for n, make in build_models(c, {"garman_klass_overnight": measure}).items() if make}
    assert (made["XGB-Standalone"].n_lags, made["XGB-Standalone"].n_trials) == (7, 3)
    assert (made["XGB-COMB"].n_lags, made["XGB-COMB"].n_trials, made["XGB-COMB"].asym_order) == (7, 4, 0)
    for name in ("LSTM-Standalone", "LSTM-COMB"):
        m = made[name]
        assert (m.lookback, m.hidden_size, m.seed, m.winsor_limits) == (7, 8, 5, (0.02, 0.03))
    # Each setting of the LSTM hybrids, changed on its own, reaches LSTM-COMB and nothing else.
    other = dict(LOOKBACK=6, HIDDEN_SIZE=5, NUM_LAYERS=2, DROPOUT=0.3, LR=0.5, MAX_EPOCHS=4, PATIENCE=3,
                 BATCH_SIZE=9, VAL_FRACTION=0.3, TUNE="never", N_TRIALS=2, WINSOR_LIMITS=(0.1, 0.1),
                 SEARCH_SPACE={"lr": (0.1, 0.2)}, RETRANSFORM="none")
    assert {f"LSTM_HYBRID_{n}" for n in other} == {
        n for n in A1 if n.startswith("LSTM_HYBRID_") and n != "LSTM_HYBRID_SPECS"}
    split = build_models(settings(A1, **{f"LSTM_HYBRID_{n}": v for n, v in other.items()}),
                         {"garman_klass_overnight": measure})
    plain = build_models(A1, {"garman_klass_overnight": measure})
    for n, value in other.items():
        attribute = n.lower()
        assert getattr(split["LSTM-COMB"](), attribute) == value, n
        assert (getattr(split["LSTM-Standalone"](), attribute)
                == getattr(plain["LSTM-Standalone"](), attribute)), n
    assert made["EGARCH-T"].o == 0
    assert all(m.seed == m.final_seed == 5 for n, m in made.items() if n.startswith("XGB"))
    a1 = {n: make() for n, make in build_models(A1, {"garman_klass_overnight": measure}).items() if make}
    assert (a1["XGB-COMB"].seed, a1["XGB-COMB"].final_seed) == (42, 0)      # as in the article


ML_MODELS = ["XGB-Standalone", "XGB-COMB", "LSTM-Standalone", "LSTM-COMB"]
FAST = dict(XGB_STANDALONE_N_TRIALS=3, LSTM_STANDALONE_N_TRIALS=3, LSTM_STANDALONE_MAX_EPOCHS=3)


def test_hyperparameters_are_searched_or_fixed_as_the_settings_say(small):
    """A search stays in its ranges; what is not searched has the value that was set."""
    def used(**changes):
        run = run_experiment(settings(small, TEST_END="2022-08-05", MODELS=ML_MODELS, **FAST,
                                      **changes), save=False, verbose=False)
        return run.table("hyperparameters")

    xgb = {"max_depth": (2, 3), "learning_rate": (0.1, 0.2)}
    some = used(XGB_STANDALONE_SEARCH_SPACE=xgb, XGB_STANDALONE_PARAMS={"n_estimators": 20},
                XGB_HYBRID_PARAMS={"n_estimators": 30, "gamma": 0.5},
                LSTM_STANDALONE_SEARCH_SPACE={"hidden_size": [4, 6]}, LSTM_STANDALONE_LR=0.02,
                LSTM_STANDALONE_BATCH_SIZE=100, LSTM_HYBRID_SEARCH_SPACE={"hidden_size": [3, 5]})
    assert (some["n_searches"] == 1).all()
    for name, trees in (("XGB-Standalone", 20), ("XGB-COMB", 30)):
        row = some.loc[name]
        assert row["max_depth"] in (2, 3) and 0.1 <= row["learning_rate"] <= 0.2
        assert (row["n_estimators"], row["subsample"]) == (trees, 0.8)      # set, and the package's
    assert some.loc["XGB-COMB", "gamma"] == 0.5
    for name, sizes in (("LSTM-Standalone", (4, 6)), ("LSTM-COMB", (3, 5))):
        row = some.loc[name]
        assert row["hidden_size"] in sizes
        assert (row["lr"], row["batch_size"], row["num_layers"]) == (0.02, 100, 1)

    none = used(XGB_STANDALONE_TUNE="never", LSTM_STANDALONE_TUNE="never", XGB_HYBRID_PARAMS=None,
                XGB_STANDALONE_PARAMS={"max_depth": 6, "n_estimators": 15},
                LSTM_STANDALONE_HIDDEN_SIZE=5, LSTM_STANDALONE_NUM_LAYERS=2, LSTM_HYBRID_HIDDEN_SIZE=7)
    assert (none["n_searches"].fillna(0) == 0).all()
    assert tuple(none.loc["XGB-Standalone", ["max_depth", "n_estimators", "learning_rate"]]) == (6, 15, 0.05)
    assert tuple(none.loc["XGB-COMB", ["max_depth", "n_estimators"]]) == (4, 200)
    assert tuple(none.loc["LSTM-Standalone", ["hidden_size", "num_layers", "lr"]]) == (5, 2, 0.001)
    assert tuple(none.loc["LSTM-COMB", ["hidden_size", "num_layers", "lr"]]) == (7, 2, 0.001)


def test_one_seed_decides_everything_random(small):
    """The same seed repeats a run exactly; another one reaches every random part."""
    def run(**changes):
        return run_experiment(settings(
            small, TEST_END="2022-08-05", XGB_HYBRID_SPECS=[("GARCH", "t", "residual")],
            MODELS=["GARCH-NORMAL", "GARCH-T", *ML_MODELS, "XGB-GARCH-T-resid", "LSTM-GARCH-T-resid"],
            **FAST, **changes), save=False, verbose=False)

    one, again, other = run(), run(PARALLEL_JOBS=3), run(RANDOM_SEED=7)
    for name, result in one.results.items():
        assert result.forecasts.equals(again.results[name].forecasts), name
        assert result.forecasts.equals(other.results[name].forecasts) == (
            name in ("GARCH-NORMAL", "GARCH-T")), name
    for name in set(one.tables) - {"timing"}:
        pd.testing.assert_frame_equal(one.table(name), again.table(name))
    for table, column in (("residual_diagnostics", "PIT AD p"), ("residual_diagnostics", "PIT KS p"),
                          ("residual_diagnostics", "KS-N p")):
        assert not one.table(table)[column].equals(other.table(table)[column]), column


def test_the_overview_has_a_row_per_version_of_a_model():
    brent = settings(A1, TICKER="BZ=F", RUN_LABEL="main")
    fewer = settings(A1, TICKER="NG=F", RUN_LABEL="fewer", XGB_STANDALONE_TUNE="never",
                     GARCH_SPECS=[s for s in A1["GARCH_SPECS"] if s != ("FIGARCH", "t")])
    alone = describe_models(brent)
    assert list(alone.index) == model_names(brent) and (alone["Brent, main"] == "✓").all()
    assert alone.loc["XGB-COMB", "inputs"] == (
        "10 days of returns and their squares + all 10 GARCH models")
    assert alone.loc["XGB-COMB", "tuning"] == "once, 50 trials"
    assert alone.loc["GARCH-T", "learns to forecast"] == "returns (likelihood)"

    both = describe_models(brent, fewer)
    for c, column in ((brent, "Brent, main"), (fewer, "Henry Hub, fewer")):
        assert sorted(both.index[both[column] == "✓"]) == sorted(model_names(c))
    changed = both.index[both.index.duplicated()]
    assert set(changed) == {"XGB-Standalone", "GARCH-EW", "XGB-COMB", "LSTM-COMB"}
    assert list(both.loc["XGB-Standalone", "tuning"]) == ["once, 50 trials", "none"]
    own = describe_models(settings(
        A1, TICKER="BZ=F", XGB_STANDALONE_SEARCH_SPACE={"max_depth": (2, 4)},
        XGB_STANDALONE_PARAMS={"gamma": 0.1},
        LSTM_STANDALONE_TUNE="never", LSTM_STANDALONE_HIDDEN_SIZE=64))
    assert own.loc["XGB-Standalone", "tuning"] == (
        "once, 50 trials; searches max_depth 2 to 4; fixed gamma 0.1")
    assert own.loc["LSTM-COMB", "tuning"] == "none; fixed hidden_size 64"

    kept = settings(A1, TICKER="BZ=F", GARCH_SPECS=[*A1["GARCH_SPECS"], ("GARCH", "ged")],
                    COMBINER_GARCH_SPECS=A1["GARCH_SPECS"])
    assert describe_models(kept).loc["GARCH-EW", "inputs"] == (
        "mean of 10 GARCH models, without GARCH-GED")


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
        "returns and proxies", "data tables", "in-sample tables", "forecasts",
        "GARCH-NORMAL", "RealGARCH-garman_klass_overnight", "forecast tables", "total"]
    parts = ["first_estimation", "re_estimations", "daily_updates"]
    models = t[t["part_of"] == "forecasts"]
    assert list(models.index) == ["GARCH-NORMAL", "RealGARCH-garman_klass_overnight"]
    assert (models[parts].sum(axis=1) - models["seconds"]).abs().max() < 0.03   # rounding
    steps = t[t["part_of"] == "run"]
    assert 0 < steps["seconds"].sum() <= t.loc["total", "seconds"] + 0.05


def test_the_timing_summary_adds_up_the_runs(small):
    runs = [run_experiment(settings(small, RUN_LABEL=label), save=False, verbose=False)
            for label in ("one", "two")]
    t = timing_summary(runs)
    assert list(t.index) == ["Brent, one", "Brent, two", "all runs"]
    assert t.columns[-1] == "total" and "GARCH-NORMAL" not in t.columns
    assert t.loc["Brent, one", "total"] == runs[0].table("timing").loc["total", "seconds"]
    assert np.allclose(t.loc["all runs"], t.iloc[:2].sum())


@pytest.mark.parametrize("seconds, text", [
    (0, "0.0 s"), (59.94, "59.9 s"), (59.96, "1:00 min"), (332.4, "5:32 min"), (3910, "1:05:10 h")])
def test_durations_are_written_for_reading(seconds, text):
    assert duration(seconds) == text


class _Screen:
    def update(self, html):
        self.html = html.data


def test_the_notebook_view_shows_each_model_and_folds_when_finished(small):
    prices, _ = load_ohlc(small["TICKER"], small["FULL_DATA_START"], small["FULL_DATA_END"],
                          directory=small["DATA_SNAPSHOT_DIR"])
    results = forecast(small, prepare_from_settings(small, prices), verbose=False)
    view = NotebookView("Brent, <small>", model_names(small), "qlike", handle=_Screen())
    view.step("forecasts")
    view.on_models({"GARCH-NORMAL": 48, "RealGARCH-garman_klass_overnight": 12, "GARCH-T": -1}, 48,
                   {"GARCH-NORMAL": results["GARCH-NORMAL"]})
    now = view.handle.html
    assert "12 of 48 days" in now and "waiting" in now and "Brent, &lt;small&gt;" in now
    assert f"{results['GARCH-NORMAL'].metrics()['QLIKE']:.4f}" in now
    assert "GARCH-T" in now and "GARCH-EW" in now and "<details>" not in now
    view.finish("not saved")
    assert "<details>" in view.handle.html and "not saved</summary>" in view.handle.html
    view.stopped(KeyboardInterrupt())
    assert "stopped" in view.handle.html


def test_a_separate_training_target_reaches_only_the_ml_models(small):
    def run(**changes):
        c = settings(small, TEST_END="2022-07-15", XGB_STANDALONE_TUNE="never",
                     XGB_HYBRID_SPECS=[("GARCH", "t", "features")], LSTM_HYBRID_SPECS=[],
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
