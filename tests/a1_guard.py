"""
Recompute article A1's forecasts and compare them with the saved ones.

Used by test_a1_guard.py, which starts this file once per job, several at a time:

    python tests/a1_guard.py <run folder> <groups> <days | all> <output.json>

The models are built from the settings saved with the run, the way the cells of
A1_main.ipynb build them. Nothing is written except the output file.
"""
from __future__ import annotations

import json
import platform
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from volatility_pipeline.evaluation import (
    RollingEvaluator, equal_weight_combination, load_run, run_provenance,
)
from volatility_pipeline.models import (
    LSTMHybridModel, LSTMVolatilityModel, XGBHybridModel, XGBVolatilityModel,
    make_garch, make_realized_garch, tuned_factory,
)

# The reference: the runs article A1 reports. Named one by one, so that a later
# re-run saved next to them never becomes the reference by accident.
RESULTS = "experiments/A1_matched_evaluation/results"
MAIN_RUNS = ("BZ=F/2026-10-11_1724_main", "NG=F/2026-10-11_1738_main")
ROBUSTNESS_RUNS = (
    "BZ=F/2026-10-17_1328_roll-drop", "NG=F/2026-10-17_1348_roll-drop",
    "BZ=F/2026-10-17_1403_sliding750", "NG=F/2026-10-17_1408_sliding750",
)
MODELS = (
    "GARCH-NORMAL", "GARCH-T", "GJR-GARCH-NORMAL", "GJR-GARCH-T", "EGARCH-NORMAL", "EGARCH-T",
    "APARCH-NORMAL", "APARCH-T", "FIGARCH-NORMAL", "FIGARCH-T",
    "RealGARCH-garman_klass_overnight", "XGB-Standalone", "LSTM-Standalone", "GARCH-EW",
    "XGB-COMB", "LSTM-COMB",
)
# Groups that share a job, slowest job first. Together they cover MODELS.
JOBS = ("lstmcomb", "lstm", "garch,realized,xgb,xgbcomb")


def _specs(group: str, c: dict, proxies: dict) -> tuple[list, int]:
    """(factory, name) pairs of one model group, and the notebook's worker count."""
    name = lambda t, d: f"{t}-{d.upper()}"
    combined = [tuple(s) for s in c["COMBINER_GARCH_SPECS"]]
    if group == "garch":
        return [(partial(make_garch, t, d, asym_order=c["ASYM_ORDER"]), name(t, d))
                for t, d in c["GARCH_SPECS"]], c["PARALLEL_JOBS"]
    if group == "realized":
        return [(partial(make_realized_garch, proxies[m], floor_q=c["REALGARCH_FLOOR_Q"]),
                 f"RealGARCH-{m}") for m in c["REALIZED_GARCH_SPECS"]], 1
    if group == "xgb":
        return [(tuned_factory(
            XGBVolatilityModel, tune=c["XGB_TUNE"], n_lags=c["XGB_N_LAGS"],
            use_returns=c["XGB_USE_RETURNS"], n_trials=c["XGB_N_TRIALS"],
            optuna_n_jobs=c["XGB_OPTUNA_JOBS"], xgb_params=c["XGB_PARAMS"],
            target_floor_q=c["ML_TARGET_FLOOR_Q"]), "XGB-Standalone")], 1
    if group == "xgbcomb":
        return [(tuned_factory(
            XGBHybridModel, tune=c["HYBRID_TUNE"], garch_specs=combined,
            asym_order=c["ASYM_ORDER"], mode="features", n_lags=c["HYBRID_N_LAGS"],
            use_returns=c["HYBRID_USE_RETURNS"], n_trials=c["HYBRID_N_TRIALS"],
            optuna_n_jobs=c["HYBRID_OPTUNA_JOBS"], xgb_params=c["HYBRID_PARAMS"],
            target_floor_q=c["ML_TARGET_FLOOR_Q"]), "XGB-COMB")], 1
    lstm = dict(
        tune=c["LSTM_TUNE"], n_trials=c["LSTM_N_TRIALS"], lookback=c["LSTM_LOOKBACK"],
        hidden_size=c["LSTM_HIDDEN_SIZE"], num_layers=c["LSTM_NUM_LAYERS"],
        dropout=c["LSTM_DROPOUT"], lr=c["LSTM_LR"], max_epochs=c["LSTM_MAX_EPOCHS"],
        patience=c["LSTM_PATIENCE"], batch_size=c["LSTM_BATCH_SIZE"],
        val_fraction=c["LSTM_VAL_FRACTION"], winsor_limits=tuple(c["LSTM_WINSOR_LIMITS"]),
        target_floor_q=c["ML_TARGET_FLOOR_Q"], retransform=c["LSTM_RETRANSFORM"],
        seed=c["RANDOM_SEED"], device=c["LSTM_DEVICE"])
    if group == "lstm":
        return [(tuned_factory(LSTMVolatilityModel, **lstm), "LSTM-Standalone")], 1
    if group == "lstmcomb":
        return [(tuned_factory(LSTMHybridModel, garch_specs=combined, asym_order=c["ASYM_ORDER"],
                               mode="features", **lstm), "LSTM-COMB")], 1
    raise ValueError(f"unknown model group {group!r}")


def recompute(folder: str, groups: list[str], days: int | None) -> dict[str, dict]:
    """Forecast the first `days` test days again (None: all) and compare, per model."""
    run = load_run(folder)
    c = run.config
    market = run.market_data()
    r = market.returns
    train = r[r.index <= c["TRAIN_END"]]
    test = r[(r.index >= c["TEST_START"]) & (r.index <= c["TEST_END"])].iloc[:days]
    target = market.proxies[c["ML_TARGET_PROXY"]] if c["ML_TARGET_PROXY"] else None
    evaluator = RollingEvaluator(n_ahead=c["N_AHEAD"], refit_every=c["REFIT_EVERY"],
                                 window_type=c["WINDOW_TYPE"], window_size=c["WINDOW_SIZE"])
    out = {}
    for group in groups:
        specs, n_jobs = _specs(group, c, market.proxies)
        new = evaluator.evaluate_many(
            specs, train, test, actuals_series=market.proxies[c["VARIANCE_PROXY"]],
            train_target_series=None if group in ("garch", "realized") else target,
            verbose=False, n_jobs=n_jobs)
        if group == "garch" and c["GARCH_EW"]:
            members = [f"{t}-{d.upper()}" for t, d in c["COMBINER_GARCH_SPECS"]]
            new["GARCH-EW"] = equal_weight_combination(new, members, name="GARCH-EW")
        for model, result in new.items():
            out[model] = compare(result.forecasts, run.results[model].forecasts.iloc[:days])
    return out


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


def likely_cause(record: dict) -> str:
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


if __name__ == "__main__":
    folder, groups, days, output = sys.argv[1:]
    found = recompute(folder, groups.split(","), None if days == "all" else int(days))
    Path(output).write_text(json.dumps(found))
