"""
The models a set of settings describes: how each one is built, what it is called, and
the group and colour it is reported under.
"""
from __future__ import annotations

from functools import partial
from typing import Callable, Mapping

from ..models import (
    LSTMHybridModel, LSTMVolatilityModel, XGBHybridModel, XGBVolatilityModel,
    make_garch, make_realized_garch, tuned_factory,
)
from .settings import seed

EQUAL_WEIGHT = "GARCH-EW"

#: Colour of each group in figures, in reporting order.
GROUP_COLOURS = {
    "GARCH": "steelblue",
    "Realized GARCH": "slategray",
    "Standalone XGB": "darkorange",
    "XGB Hybrid (features)": "teal",
    "XGB Hybrid (residual)": "darkorchid",
    "Standalone LSTM": "indianred",
    "LSTM Hybrid (features)": "seagreen",
    "LSTM Hybrid (residual)": "goldenrod",
    "GARCH equal-weight": "navy",
    "XGB Combiner": "darkcyan",
    "LSTM Combiner": "olive",
}


def group_of(name: str) -> str:
    """The group a model name belongs to."""
    fixed = {EQUAL_WEIGHT: "GARCH equal-weight", "XGB-COMB": "XGB Combiner",
             "LSTM-COMB": "LSTM Combiner"}
    if name in fixed:
        return fixed[name]
    if name.startswith("RealGARCH-"):
        return "Realized GARCH"
    for family in ("XGB", "LSTM"):
        if name.startswith(f"{family}-"):
            if name.endswith("-feat"):
                return f"{family} Hybrid (features)"
            if name.endswith("-resid"):
                return f"{family} Hybrid (residual)"
            return f"Standalone {family}"
    return "GARCH"


def garch_name(family: str, dist: str) -> str:
    return f"{family}-{dist.upper()}"


def build_models(c: Mapping, measures: Mapping) -> dict[str, Callable | None]:
    """
    {name: function that makes the model}, for every model in the settings `c`, in
    reporting order. `measures` holds the realized measures by proxy name.

    GARCH-EW has None: it is not estimated but averaged from the GARCH forecasts.
    """
    def xgb(cls, prefix, **inputs):
        return tuned_factory(
            cls, tune=c[f"{prefix}_TUNE"], n_lags=c[f"{prefix}_N_LAGS"],
            use_returns=c[f"{prefix}_USE_RETURNS"], n_trials=c[f"{prefix}_N_TRIALS"],
            optuna_n_jobs=c[f"{prefix}_OPTUNA_JOBS"], xgb_params=c[f"{prefix}_PARAMS"],
            search_space=c[f"{prefix}_SEARCH_SPACE"], target_floor_q=c["ML_TARGET_FLOOR_Q"],
            seed=c["RANDOM_SEED"], final_seed=seed(c, in_a1=0), **inputs)

    def lstm(cls, prefix, **inputs):
        own = ("tune", "n_trials", "search_space", "lookback", "hidden_size", "num_layers", "dropout",
               "lr", "max_epochs", "patience", "batch_size", "val_fraction", "winsor_limits",
               "retransform")
        return tuned_factory(
            cls, **{name: c[f"{prefix}_{name.upper()}"] for name in own},
            target_floor_q=c["ML_TARGET_FLOOR_Q"], seed=c["RANDOM_SEED"], device=c["LSTM_DEVICE"],
            **inputs)

    def one_garch(family, dist, mode):
        return dict(garch_model_type=family, garch_dist=dist, mode=mode, asym_order=c["ASYM_ORDER"])

    short = {"features": "feat", "residual": "resid"}
    all_garch = dict(garch_specs=c["COMBINER_GARCH_SPECS"], mode="features",
                     asym_order=c["ASYM_ORDER"])

    models = [(garch_name(f, d), partial(make_garch, f, d, asym_order=c["ASYM_ORDER"]))
              for f, d in c["GARCH_SPECS"]]
    models += [(f"RealGARCH-{m}",
                partial(make_realized_garch, measures[m], floor_q=c["REALGARCH_FLOOR_Q"]))
               for m in c["REALIZED_GARCH_SPECS"]]
    models += [("XGB-Standalone", xgb(XGBVolatilityModel, "XGB_STANDALONE"))]
    models += [(f"XGB-{garch_name(f, d)}-{short[m]}",
                xgb(XGBHybridModel, "XGB_HYBRID", **one_garch(f, d, m)))
               for f, d, m in c["XGB_HYBRID_SPECS"]]
    models += [("LSTM-Standalone", lstm(LSTMVolatilityModel, "LSTM_STANDALONE"))]
    models += [(f"LSTM-{garch_name(f, d)}-{short[m]}",
                lstm(LSTMHybridModel, "LSTM_HYBRID", **one_garch(f, d, m)))
               for f, d, m in c["LSTM_HYBRID_SPECS"]]
    if c["GARCH_EW"]:
        models += [(EQUAL_WEIGHT, None)]
    if "xgb" in c["COMBINER_MODELS"]:
        models += [("XGB-COMB", xgb(XGBHybridModel, "XGB_HYBRID", **all_garch))]
    if "lstm" in c["COMBINER_MODELS"]:
        models += [("LSTM-COMB", lstm(LSTMHybridModel, "LSTM_HYBRID", **all_garch))]

    out = dict(models)
    if len(out) != len(models):
        names = [name for name, _ in models]
        raise ValueError(f"listed twice: {sorted({n for n in names if names.count(n) > 1})}.")
    return out


def model_names(c: Mapping) -> list[str]:
    """The models a run with these settings reports, in reporting order."""
    every = list(build_models(c, dict.fromkeys(c["REALIZED_GARCH_SPECS"])))
    if c["MODELS"] is None:
        return every
    unknown = [m for m in c["MODELS"] if m not in every]
    if unknown or not c["MODELS"]:
        raise ValueError(f"MODELS names {unknown or 'no model'}; these settings have {every}.")
    return [m for m in every if m in c["MODELS"]]
