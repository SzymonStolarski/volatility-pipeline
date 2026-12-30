"""
The settings of a run.

`A1` holds article A1's settings: the values in the settings cell of A1_main.ipynb,
which also explains the choices. Any other run is written as its differences from a
starting point:

    settings(A1, TICKER="NG=F", RUN_LABEL="roll-drop", ROLL_HANDLING="drop")

A name that does not exist, or a value that cannot work, is an error at once and not
after an hour of computing. `differences` says how two sets of settings differ.
"""
from __future__ import annotations

from difflib import get_close_matches
from types import MappingProxyType
from typing import Mapping

from ..data import ROLL_HANDLING_MODES, SNAPSHOT_MODES
from ..data.rolls import resolve_roll_rule
from ..evaluation import PROXY_REGISTRY
from ..evaluation.metrics import LOSS_FUNCTIONS
from ..models import TUNE_MODES

_GARCH_FAMILY = tuple((family, dist)
                      for family in ("GARCH", "GJR-GARCH", "EGARCH", "APARCH", "FIGARCH")
                      for dist in ("normal", "t"))

#: Article A1. Read-only, so that no notebook can change it by accident.
A1: Mapping = MappingProxyType({
    # Data. Dates are inclusive, except FULL_DATA_END
    "FULL_DATA_START":      "2010-01-01",
    "FULL_DATA_END":        "2026-06-30",
    "TRAIN_END":            "2022-06-30",
    "TEST_START":           "2022-07-01",
    "TEST_END":             "2026-06-30",   # follows FULL_DATA_END
    "DATA_SNAPSHOT":        "auto",         # "auto" | "refresh" | "off"
    "DATA_SNAPSHOT_DIR":    None,           # None: <repo>/data

    # What the models learn from and are scored on
    "VARIANCE_PROXY":       "garman_klass_overnight",   # scoring; names: PROXY_REGISTRY
    "ML_TARGET_PROXY":      None,           # training target of XGB and LSTM; None: VARIANCE_PROXY
    "ROLL_HANDLING":        "adjust",       # "adjust" | "drop" | "none"
    "PROXY_FLOOR_Q":        0.01,           # quantile of positive training values; None: no floor
    "ML_TARGET_FLOOR_Q":    0.0,            # follows PROXY_FLOOR_Q (0.01 without that floor)
    "REALGARCH_FLOOR_Q":    0.0,            # follows PROXY_FLOOR_Q (0.001 without that floor)

    # Rolling evaluation
    "N_AHEAD":              1,
    "REFIT_EVERY":          10,             # days between re-estimations
    "WINDOW_TYPE":          "expanding",    # "expanding" | "sliding"
    "WINDOW_SIZE":          None,           # days, for "sliding"; None: the training length

    # Which models
    "MODELS":               None,           # None: all; or names from model_names()
    "GARCH_SPECS":          _GARCH_FAMILY,
    "ASYM_ORDER":           1,              # leverage term of EGARCH and APARCH: 1 | 0
    "REALIZED_GARCH_SPECS": ("garman_klass_overnight",),
    "GARCH_EW":             True,           # equal-weight mean of COMBINER_GARCH_SPECS
    "COMBINER_MODELS":      ("xgb", "lstm"),
    "COMBINER_GARCH_SPECS": _GARCH_FAMILY,  # follows GARCH_SPECS
    "HYBRID_SPECS":         (),             # single-base hybrids: (family, dist, "features" | "residual")
    "LSTM_HYBRID_SPECS":    (),             # follows HYBRID_SPECS

    # Machine learning. *_TUNE: "never" | "first" | "always"
    "ML_N_LAGS":            10,             # lagged returns and squared returns
    "XGB_N_LAGS":           10,             # follows ML_N_LAGS
    "XGB_USE_RETURNS":      True,
    "XGB_TUNE":             "first",
    "XGB_N_TRIALS":         50,
    "XGB_OPTUNA_JOBS":      1,
    "XGB_PARAMS":           None,
    "HYBRID_N_LAGS":        10,             # follows ML_N_LAGS; HYBRID_*: XGB-COMB and XGB hybrids
    "HYBRID_USE_RETURNS":   True,
    "HYBRID_TUNE":          "first",
    "HYBRID_N_TRIALS":      50,
    "HYBRID_OPTUNA_JOBS":   1,
    "HYBRID_PARAMS":        None,
    "LSTM_LOOKBACK":        10,             # follows ML_N_LAGS
    "LSTM_HIDDEN_SIZE":     32,
    "LSTM_NUM_LAYERS":      1,
    "LSTM_DROPOUT":         0.2,
    "LSTM_LR":              1e-3,
    "LSTM_MAX_EPOCHS":      100,
    "LSTM_PATIENCE":        10,
    "LSTM_BATCH_SIZE":      32,
    "LSTM_VAL_FRACTION":    0.15,
    "LSTM_TUNE":            "first",
    "LSTM_N_TRIALS":        20,
    "LSTM_WINSOR_LIMITS":   (0.01, 0.01),
    "LSTM_RETRANSFORM":     "smearing",     # "smearing" | "none"
    "LSTM_DEVICE":          "cpu",          # None: the Mac's GPU, which changes the numbers

    # Tests and reporting
    "TEST_LOSS":            "qlike",        # loss of DM and MCS
    "DM_BENCHMARK":         "GARCH-NORMAL",
    "DM_ALPHA":             0.05,
    "MCS_ALPHA":            0.05,
    "MCS_BLOCK_SIZE":       "sqrt",         # "sqrt" | "cbrt" | days
    "N_BOOT":               1000,
    "RANDOM_SEED":          42,
    "REPORT_METRICS":       ("QLIKE", "RMSE"),

    "PARALLEL_JOBS":        -1,             # processes; -1: one per core
})

#: Settings that name one run instead of describing the method, so A1 has no value for them.
RUN_SETTINGS: Mapping = MappingProxyType({
    "TICKER":      None,        # needed: "BZ=F" | "NG=F"
    "RUN_LABEL":   None,        # needed: ends the folder name, e.g. "main"
    "RUN_PURPOSE": "",          # one line for the table in experiments/README.md
    "EXPORT_ROOT": "results",   # where run folders go; "results" is for throwaway runs
})

# Settings that take their value from another one, unless they are set themselves.
_FOLLOWS = {
    "TEST_END":             lambda c: c["FULL_DATA_END"],
    "ML_TARGET_FLOOR_Q":    lambda c: 0.01 if c["PROXY_FLOOR_Q"] is None else 0.0,
    "REALGARCH_FLOOR_Q":    lambda c: 0.001 if c["PROXY_FLOOR_Q"] is None else 0.0,
    "COMBINER_GARCH_SPECS": lambda c: c["GARCH_SPECS"],
    "LSTM_HYBRID_SPECS":    lambda c: c["HYBRID_SPECS"],
    "XGB_N_LAGS":           lambda c: c["ML_N_LAGS"],
    "HYBRID_N_LAGS":        lambda c: c["ML_N_LAGS"],
    "LSTM_LOOKBACK":        lambda c: c["ML_N_LAGS"],
}

_ALLOWED = {
    "DATA_SNAPSHOT": SNAPSHOT_MODES,
    "VARIANCE_PROXY": tuple(PROXY_REGISTRY),
    "ML_TARGET_PROXY": (None, *PROXY_REGISTRY),
    "ROLL_HANDLING": ROLL_HANDLING_MODES,
    "WINDOW_TYPE": ("expanding", "sliding"),
    "XGB_TUNE": TUNE_MODES, "HYBRID_TUNE": TUNE_MODES, "LSTM_TUNE": TUNE_MODES,
    "LSTM_RETRANSFORM": ("smearing", "none"),
    "TEST_LOSS": tuple(LOSS_FUNCTIONS),
}
_ALLOWED_ITEMS = {
    "REALIZED_GARCH_SPECS": tuple(PROXY_REGISTRY),
    "COMBINER_MODELS": ("xgb", "lstm"),
    "REPORT_METRICS": ("QLIKE", "RMSE", "MAE", "MSE"),
}


def _plain(value):
    """Lists as tuples, so that settings read back from a saved run compare equal."""
    return tuple(_plain(v) for v in value) if isinstance(value, (list, tuple)) else value


def settings(start: Mapping, **changes) -> dict:
    """
    All settings of a run: those of `start` (A1, or an earlier result of this function)
    with `changes`.

    A setting marked "follows" in A1 changes together with the one it follows, unless it
    is set itself: ML_N_LAGS=20 also gives the LSTM 20 days.
    """
    known = {**A1, **RUN_SETTINGS}
    for name in (*start, *changes):
        if name not in known:
            close = get_close_matches(name.upper(), known, n=1)
            raise ValueError(f"there is no setting {name!r}."
                             + (f" Did you mean {close[0]}?" if close else ""))
    before = {**known, **start}
    c = {name: _plain(value) for name, value in {**before, **changes}.items()}
    for name, rule in _FOLLOWS.items():
        if name not in changes and _plain(before[name]) == _plain(rule(before)):
            c[name] = rule(c)
    _check(c)
    return c


def _check(c: dict) -> None:
    for name, allowed in _ALLOWED.items():
        if c[name] not in allowed:
            raise ValueError(f"{name} is {c[name]!r}; it can be one of {allowed}.")
    for name, allowed in _ALLOWED_ITEMS.items():
        if not isinstance(c[name], tuple) or any(v not in allowed for v in c[name]):
            raise ValueError(f"{name} is {c[name]!r}; it is a list with values from {allowed}.")
    if not isinstance(c["MODELS"], (tuple, type(None))):
        raise ValueError(f'MODELS is {c["MODELS"]!r}; it is a list of names, or None for all models.')
    for name in ("HYBRID_SPECS", "LSTM_HYBRID_SPECS"):
        for spec in c[name]:
            if len(spec) != 3 or spec[2] not in ("features", "residual"):
                raise ValueError(f'{name} has {spec!r}; an entry looks like '
                                 f'("GARCH", "t", "features") or ("GARCH", "t", "residual").')
    if not c["TRAIN_END"] < c["TEST_START"] <= c["TEST_END"]:
        raise ValueError(f"the test period {c['TEST_START']} to {c['TEST_END']} must come after "
                         f"the training period, which ends on {c['TRAIN_END']}.")
    if c["WINDOW_SIZE"] is not None and c["WINDOW_TYPE"] != "sliding":
        raise ValueError('WINDOW_SIZE has no effect without WINDOW_TYPE="sliding".')
    if c["TICKER"] is not None and c["ROLL_HANDLING"] != "none":
        resolve_roll_rule(c["TICKER"])


def differences(c: Mapping, start: Mapping = A1) -> dict:
    """{setting: (value in `start`, value in `c`)} where they differ, run names left out."""
    return {name: (_plain(start.get(name)), _plain(c.get(name))) for name in A1
            if _plain(start.get(name)) != _plain(c.get(name))}
