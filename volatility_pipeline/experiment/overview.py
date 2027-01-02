"""
Tables about several setups or runs at once, for the notebook that starts them.

    describe_models   before running: which models each setup has, and what they learn from
    timing_summary    after running: how long each run and all of them together took
"""
from __future__ import annotations

import pandas as pd

from ..evaluation.saved_runs import MARKET_NAMES
from ..models import LSTM_HYPERPARAMETERS, XGB_HYPERPARAMETERS
from .models import GROUP_COLOURS, garch_name, group_of, model_names
from .settings import A1


def _garch_inputs(c) -> str:
    """The GARCH models behind a combiner or GARCH-EW, in words."""
    inputs = [garch_name(f, d) for f, d in c["COMBINER_GARCH_SPECS"]]
    own = [garch_name(f, d) for f, d in c["GARCH_SPECS"]]
    missing = [n for n in own if n not in inputs]
    extra = [n for n in inputs if n not in own]
    if len(inputs) <= 3:
        return ", ".join(inputs)
    if not missing and not extra:
        return f"all {len(inputs)} GARCH models"
    return (f"{len(inputs)} GARCH models" + (f", without {', '.join(missing)}" if missing else "")
            + (f", also {', '.join(extra)}" if extra else ""))


def _range(name: str, values) -> str:
    h = {**XGB_HYPERPARAMETERS, **LSTM_HYPERPARAMETERS}[name]
    return "/".join(map(str, values)) if h.choices else f"{values[0]} to {values[1]}"


def _tuning(c, prefix: str) -> str:
    """How the hyperparameters are set; ranges and values only where they are not A1's."""
    trials = c[f"{prefix}_N_TRIALS"]
    text = {"never": "none", "first": f"once, {trials} trials",
            "always": f"every time, {trials} trials"}[c[f"{prefix}_TUNE"]]
    space = {} if c[f"{prefix}_TUNE"] == "never" else c[f"{prefix}_SEARCH_SPACE"]
    if space and space != A1[f"{prefix}_SEARCH_SPACE"]:
        text += "; searches " + ", ".join(f"{h} {_range(h, values)}" for h, values in space.items())
    fixed = (c[f"{prefix}_PARAMS"] or {}) if prefix.startswith("XGB") else {
        h: c[f"{prefix}_{h.upper()}"] for h in LSTM_HYPERPARAMETERS
        if c[f"{prefix}_{h.upper()}"] != A1[f"{prefix}_{h.upper()}"]}
    fixed = {h: value for h, value in fixed.items() if h not in space}
    if fixed:
        text += "; fixed " + ", ".join(f"{h} {value}" for h, value in fixed.items())
    return text


def _description(c, name: str) -> dict:
    group = group_of(name)
    out = {"group": group, "inputs": "", "learns to forecast": "", "tuning": ""}
    if group in ("GARCH", "Realized GARCH"):
        out |= {"inputs": "returns", "learns to forecast": "returns (likelihood)"}
        if group == "Realized GARCH":
            measure = name.removeprefix("RealGARCH-")
            out |= {"inputs": f"returns + {measure}",
                    "learns to forecast": f"returns and {measure} (likelihood)"}
    elif group == "GARCH equal-weight":
        out["inputs"] = "mean of " + _garch_inputs(c)
    elif "XGB" in group or "LSTM" in group:
        lstm = "LSTM" in group
        prefix = ("LSTM" if lstm else "XGB") + ("_STANDALONE" if "Standalone" in group else "_HYBRID")
        lags = c[f"{prefix}_LOOKBACK" if lstm else f"{prefix}_N_LAGS"]
        out["inputs"] = f"{lags} days of returns and their squares"
        if "Combiner" in group:
            out["inputs"] += " + " + _garch_inputs(c)
        elif "Hybrid" in group:
            out["inputs"] += " + " + name.split("-", 1)[1].rsplit("-", 1)[0]
        out["learns to forecast"] = c["ML_TARGET_PROXY"] or c["VARIANCE_PROXY"]
        out["tuning"] = _tuning(c, prefix)
    return out


def describe_models(*setups) -> pd.DataFrame:
    """
    One row per model, one column per setup with a tick where the setup runs it.

    A model whose definition differs between setups has a row for each version: XGB-COMB
    with ten GARCH inputs and XGB-COMB with nine are two different models.
    """
    rows = {}
    for k, c in enumerate(setups):
        for name in model_names(c):
            d = _description(c, name)
            rows.setdefault((name, *d.values()), {"model": name, **d, "in": set()})["in"].add(k)
    order = list(GROUP_COLOURS)
    rank = lambda r: order.index(r["group"]) if r["group"] in order else len(order)
    table = [[*(v for k, v in r.items() if k != "in"),
              *("\u2713" if k in r["in"] else "" for k in range(len(setups)))]
             for r in sorted(rows.values(), key=rank)]
    labels = [f"{MARKET_NAMES.get(c['TICKER'], c['TICKER'])}, {c['RUN_LABEL'] or 'no label'}"
              for c in setups]
    return pd.DataFrame(table, columns=["model", "group", "inputs", "learns to forecast", "tuning",
                                        *labels]).set_index("model")


def timing_summary(runs) -> pd.DataFrame:
    """
    Seconds per run (rows) and step (columns), the total last, and a last row with the sum
    of all runs.
    """
    rows = []
    for run in runs:
        t = run.table("timing")
        rows.append(t.loc[t["part_of"] != "forecasts", "seconds"].rename(f"{run.market}, {run.label}"))
    table = pd.DataFrame(rows)
    table.loc["all runs"] = table.sum()
    return table.rename_axis(index="run", columns=None)
