"""
Tests for reading saved runs back.

What must hold: a loaded run gives the same numbers as the run that was saved,
damaged files are refused, and the index never loses text written by hand.
"""
import json

import numpy as np
import pandas as pd
import pytest

from volatility_pipeline.data import load_ohlc, prepare_series
from volatility_pipeline.evaluation import (
    ForecastResult, arch_mcs, dm_vs_benchmark, export_run, list_runs, load_run, rescore,
    update_run_index,
)
from volatility_pipeline.evaluation.saved_runs import _INDEX_END, _INDEX_START

MODELS = ("GARCH-NORMAL", "XGB-COMB", "GARCH-EW")


def _results(n=60, seed=4):
    rng = np.random.default_rng(seed)
    idx = pd.PeriodIndex(pd.bdate_range("2022-07-01", periods=n), freq="D")
    act = pd.Series(rng.lognormal(-8, 0.5, n), index=idx)
    return {m: ForecastResult(m, act.mean() * pd.Series(rng.lognormal(0, 0.1 * k, n), index=idx), act,
                              proxy="garman_klass_overnight", train_target="garman_klass_overnight")
            for k, m in enumerate(MODELS, 1)}


def _save(folder, results=None, **config):
    results = results or _results()
    tables = {"dm_vs_benchmark": dm_vs_benchmark(results)}
    return export_run(folder, results, tables=tables, group_of=lambda m: m.split("-")[0],
                      config={"TICKER": "BZ=F", "RUN_LABEL": "main", **config},
                      extra={"roll_days": ["2022-07-29"]})


def test_a_loaded_run_equals_the_saved_one_bit_for_bit(tmp_path):
    results = _results()
    run = load_run(_save(tmp_path / "run", results))
    assert list(run.results) == list(MODELS)
    for m, r in results.items():
        got = run.results[m]
        assert got.forecasts.index.equals(r.forecasts.index)
        assert (got.forecasts.to_numpy() == r.forecasts.to_numpy()).all()
        assert (got.actuals.to_numpy() == r.actuals.to_numpy()).all()
        assert (got.proxy, got.train_target, got.metrics()) == (r.proxy, r.train_target, r.metrics())
    pd.testing.assert_frame_equal(dm_vs_benchmark(run.results), dm_vs_benchmark(results))
    pd.testing.assert_frame_equal(arch_mcs(run.results, n_boot=100), arch_mcs(results, n_boot=100))
    assert run.groups["XGB-COMB"] == "XGB" and run.market == "Brent" and run.label == "main"
    assert list(run.roll_days) == [pd.Timestamp("2022-07-29")]
    assert run.table("dm_vs_benchmark").shape[0] == 2 and "metrics" in run.tables
    with pytest.raises(KeyError, match="no table"):
        run.table("nothing")


def test_changed_or_incomplete_files_are_refused(tmp_path):
    out = _save(tmp_path / "run")
    file = out / "forecasts.csv"
    good = file.read_text()

    edited = pd.read_csv(file, index_col=0, float_precision="round_trip")
    edited.iloc[5, 2] *= 1.01
    edited.to_csv(file)
    with pytest.raises(ValueError, match="one of the files was changed"):
        load_run(out)
    file.write_text("\n".join(good.splitlines()[:-3]) + "\n")
    with pytest.raises(ValueError, match="has 57 days"):
        load_run(out)
    file.write_text(good.replace("XGB-COMB", "XGB-OTHER"))
    with pytest.raises(ValueError, match="does not hold the models"):
        load_run(out)
    file.write_text(good)
    load_run(out)
    with pytest.raises(FileNotFoundError, match="not a run folder"):
        load_run(tmp_path)


def test_list_runs_finds_kept_runs_only(tmp_path):
    a = _save(tmp_path / "A1" / "results" / "BZ=F" / "r1")
    _save(tmp_path / "A2" / "results" / "NG=F" / "r2", TICKER="NG=F", RUN_PURPOSE="a check")
    _save(tmp_path / "A1" / "results" / "_copies" / "r3")
    broken = tmp_path / "A1" / "results" / "BZ=F" / "r4"
    broken.mkdir()
    (broken / "run_config.json").write_text("{")
    with pytest.warns(UserWarning, match="r4"):
        runs = list_runs(tmp_path)
    assert set(zip(runs["article"], runs["folder"])) == {("A1", "BZ=F/r1"), ("A2", "NG=F/r2")}
    row = runs.set_index("folder").loc["NG=F/r2"]
    assert (row["market"], row["purpose"], row["test_days"]) == ("Henry Hub", "a check", 60)
    assert load_run(runs.set_index("folder").loc["BZ=F/r1", "path"]).path == a
    assert list_runs(tmp_path / "A2" / "nothing-here").empty


def test_try_outs_are_listed_when_their_folder_is_named(tmp_path):
    _save(tmp_path / "experiments" / "A2" / "results" / "BZ=F" / "2027-01-04_0900_main")
    _save(tmp_path / "results" / "BZ=F" / "2027-01-04_1000_quick-main", RUN_LABEL="quick-main")
    runs = list_runs(tmp_path / "experiments", tmp_path / "results").set_index("article")
    assert runs["folder"].to_dict() == {"A2": "BZ=F/2027-01-04_0900_main",
                                        "results": "BZ=F/2027-01-04_1000_quick-main"}
    assert load_run(runs.loc["results", "path"]).label == "quick-main"


def test_the_index_adds_runs_and_keeps_text_written_by_hand(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"# Runs\n\nabove\n\n{_INDEX_START}\n{_INDEX_END}\n\nbelow\n")
    _save(tmp_path / "A1" / "results" / "BZ=F" / "r1")
    _save(tmp_path / "A1" / "results" / "BZ=F" / "r2", RUN_PURPOSE="sliding | 500")

    info = update_run_index(readme, tmp_path)
    assert len(info["added"]) == 2 and info["purpose_missing"] == ["A1/results/BZ=F/r1"]
    text = readme.read_text()
    assert "sliding / 500" in text and text.startswith("# Runs\n\nabove") and text.endswith("below\n")

    # Hand-written cells, and a run that is only on another computer, must survive.
    line = next(x for x in text.splitlines() if "`BZ=F/r1`" in x)
    mine = line.replace("**purpose missing**", "my words").replace("|  |", "| my_notebook |")
    elsewhere = mine.replace("BZ=F/r1", "BZ=F/r0")
    readme.write_text(text.replace(line, f"{elsewhere}\n{mine}"))
    before = readme.read_text()
    info = update_run_index(readme, tmp_path)
    assert readme.read_text() == before
    assert info == {"added": [], "purpose_missing": [],
                    "not_on_this_computer": ["A1/results/BZ=F/r0"]}

    readme.write_text("no table here")
    with pytest.raises(ValueError, match="needs the lines"):
        update_run_index(readme, tmp_path)


def test_market_data_is_rebuilt_from_the_pinned_prices_only(tmp_path):
    rng = np.random.default_rng(0)
    n = 700
    c = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = c * np.exp(rng.normal(0, 0.005, n))
    prices = pd.DataFrame({
        "Open": o, "High": np.maximum(o, c) * 1.01, "Low": np.minimum(o, c) * 0.99, "Close": c,
    }, index=pd.bdate_range("2020-01-01", periods=n, name="Date"))
    data = tmp_path / "data"
    span = {"FULL_DATA_START": "2020-01-01", "FULL_DATA_END": "2023-01-01"}
    df, info = load_ohlc("BZ=F", *span.values(), directory=data, downloader=lambda *a: prices.copy())
    settings = dict(TICKER="BZ=F", **span, DATA_SNAPSHOT_DIR=str(data), TRAIN_END="2021-12-31",
                    VARIANCE_PROXY="garman_klass_overnight", ML_TARGET_PROXY=None,
                    REALIZED_GARCH_SPECS=[], ROLL_HANDLING="adjust", PROXY_FLOOR_Q=0.01)
    made = prepare_series(df["Open"], df["High"], df["Low"], df["Close"],
                          proxies=["garman_klass_overnight"], train_end="2021-12-31",
                          roll_rule="BZ=F").to_period_index()
    actual = made.proxies["garman_klass_overnight"].loc["2022-01-03":]
    results = {"GARCH-NORMAL": ForecastResult("GARCH-NORMAL", actual * 1.1, actual,
                                              proxy="garman_klass_overnight")}
    out = export_run(tmp_path / "run", results, config=settings, extra={"data": info})

    run = load_run(out)
    market = run.market_data(extra_proxies=["parkinson"])
    pd.testing.assert_series_equal(market.returns, made.returns)
    assert (market.proxies["garman_klass_overnight"].loc[actual.index].to_numpy()
            == run.results["GARCH-NORMAL"].actuals.to_numpy()).all()
    assert "parkinson" in market.proxies
    assert rescore(run.results, market.proxies["squared"], "squared")["GARCH-NORMAL"].proxy == "squared"

    record = json.loads((out / "run_config.json").read_text())
    record["extra"]["data"]["sha256"] = "0" * 64
    (out / "run_config.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="not the price file this run used"):
        load_run(out).market_data()
    for f in data.iterdir():
        f.unlink()
    with pytest.raises(FileNotFoundError, match="price file of this run"):
        load_run(out).market_data()
    assert not list(data.iterdir())                       # and it did not download one
