"""
The settings of a run.

A scenario is written as its differences from a starting point:

    settings(A1, TICKER="NG=F", RUN_LABEL="roll-drop", ROLL_HANDLING="drop")

What every setting means and which values it can have is in SETTINGS.md, and in a notebook
behind `explain("ROLL_HANDLING")`; both come from reference.py. A name that does not exist,
or a value that cannot work, is an error at once and not after an hour of computing.

`A1` is the starting point so far: article A1's settings, as in the settings cell of
A1_main.ipynb. `differences` says how two sets of settings differ.
"""
from __future__ import annotations

from difflib import get_close_matches
from types import MappingProxyType
from typing import Mapping

from ..data.rolls import resolve_roll_rule
from .reference import REFERENCE

_GARCH_FAMILY = tuple((family, dist)
                      for family in ("GARCH", "GJR-GARCH", "EGARCH", "APARCH", "FIGARCH")
                      for dist in ("normal", "t"))

_XGB_RANGES = MappingProxyType({
    "n_estimators": (50, 500), "max_depth": (2, 7), "learning_rate": (0.01, 0.3),
    "subsample": (0.5, 1.0), "colsample_bytree": (0.5, 1.0), "min_child_weight": (1, 20),
    "reg_alpha": (1e-4, 10.0), "reg_lambda": (1e-4, 10.0)})
_LSTM_RANGES = MappingProxyType({
    "hidden_size": (16, 32, 64), "num_layers": (1, 2), "dropout": (0.0, 0.4),
    "lr": (1e-4, 1e-2), "batch_size": (32, 64, 128)})

#: Article A1. Read-only, so that no notebook can change it by accident. The meaning and the
#: options of every setting are in SETTINGS.md. ..._HYBRID_... is for the combiner too.
A1: Mapping = MappingProxyType({
    # Data
    "FULL_DATA_START":      "2010-01-01",
    "FULL_DATA_END":        "2026-06-30",
    "TRAIN_END":            "2022-06-30",
    "TEST_START":           "2022-07-01",
    "TEST_END":             "2026-06-30",
    "DATA_SNAPSHOT":        "auto",
    "DATA_SNAPSHOT_DIR":    None,

    # What the models learn from and are scored on
    "VARIANCE_PROXY":       "garman_klass_overnight",
    "ML_TARGET_PROXY":      None,
    "ROLL_HANDLING":        "adjust",
    "PROXY_FLOOR_Q":        0.01,
    "ML_TARGET_FLOOR_Q":    0.0,
    "REALGARCH_FLOOR_Q":    0.0,

    # Rolling evaluation
    "N_AHEAD":              1,
    "REFIT_EVERY":          10,
    "WINDOW_TYPE":          "expanding",
    "WINDOW_SIZE":          None,

    # Which models
    "MODELS":               None,
    "GARCH_SPECS":          _GARCH_FAMILY,
    "ASYM_ORDER":           1,
    "REALIZED_GARCH_SPECS": ("garman_klass_overnight",),
    "GARCH_EW":             True,
    "COMBINER_MODELS":      ("xgb", "lstm"),
    "COMBINER_GARCH_SPECS": _GARCH_FAMILY,
    "XGB_HYBRID_SPECS":     (),
    "LSTM_HYBRID_SPECS":    (),

    # Machine learning
    "ML_N_LAGS":            10,
    "LSTM_DEVICE":          "cpu",

    "XGB_STANDALONE_N_LAGS":         10,
    "XGB_STANDALONE_USE_RETURNS":    True,
    "XGB_STANDALONE_TUNE":           "first",
    "XGB_STANDALONE_N_TRIALS":       50,
    "XGB_STANDALONE_OPTUNA_JOBS":    1,
    "XGB_STANDALONE_SEARCH_SPACE":   _XGB_RANGES,
    "XGB_STANDALONE_PARAMS":         None,

    "XGB_HYBRID_N_LAGS":             10,
    "XGB_HYBRID_USE_RETURNS":        True,
    "XGB_HYBRID_TUNE":               "first",
    "XGB_HYBRID_N_TRIALS":           50,
    "XGB_HYBRID_OPTUNA_JOBS":        1,
    "XGB_HYBRID_SEARCH_SPACE":       _XGB_RANGES,
    "XGB_HYBRID_PARAMS":             None,

    "LSTM_STANDALONE_LOOKBACK":      10,
    "LSTM_STANDALONE_HIDDEN_SIZE":   32,
    "LSTM_STANDALONE_NUM_LAYERS":    1,
    "LSTM_STANDALONE_DROPOUT":       0.2,
    "LSTM_STANDALONE_LR":            1e-3,
    "LSTM_STANDALONE_MAX_EPOCHS":    100,
    "LSTM_STANDALONE_PATIENCE":      10,
    "LSTM_STANDALONE_BATCH_SIZE":    32,
    "LSTM_STANDALONE_VAL_FRACTION":  0.15,
    "LSTM_STANDALONE_TUNE":          "first",
    "LSTM_STANDALONE_N_TRIALS":      20,
    "LSTM_STANDALONE_SEARCH_SPACE":  _LSTM_RANGES,
    "LSTM_STANDALONE_WINSOR_LIMITS": (0.01, 0.01),
    "LSTM_STANDALONE_RETRANSFORM":   "smearing",

    "LSTM_HYBRID_LOOKBACK":          10,
    "LSTM_HYBRID_HIDDEN_SIZE":       32,
    "LSTM_HYBRID_NUM_LAYERS":        1,
    "LSTM_HYBRID_DROPOUT":           0.2,
    "LSTM_HYBRID_LR":                1e-3,
    "LSTM_HYBRID_MAX_EPOCHS":        100,
    "LSTM_HYBRID_PATIENCE":          10,
    "LSTM_HYBRID_BATCH_SIZE":        32,
    "LSTM_HYBRID_VAL_FRACTION":      0.15,
    "LSTM_HYBRID_TUNE":              "first",
    "LSTM_HYBRID_N_TRIALS":          20,
    "LSTM_HYBRID_SEARCH_SPACE":      _LSTM_RANGES,
    "LSTM_HYBRID_WINSOR_LIMITS":     (0.01, 0.01),
    "LSTM_HYBRID_RETRANSFORM":       "smearing",

    # Tests and reporting
    "TEST_LOSS":            "qlike",
    "DM_BENCHMARK":         "GARCH-NORMAL",
    "DM_ALPHA":             0.05,
    "MCS_ALPHA":            0.05,
    "MCS_BLOCK_SIZE":       "sqrt",
    "N_BOOT":               1000,
    "RANDOM_SEED":          42,
    "REPORT_METRICS":       ("QLIKE", "RMSE"),

    "PARALLEL_JOBS":        -1,
})

#: Settings that name one run instead of describing the method, so A1 has no value for them.
RUN_SETTINGS: Mapping = MappingProxyType({
    "TICKER":      None,
    "RUN_LABEL":   None,
    "RUN_PURPOSE": "",
    "EXPORT_ROOT": "results",
})

# What can be set for the standalone models and for the hybrids: N_LAGS, TUNE, ...
_XGB, _LSTM = ([name.removeprefix(group) for name in A1 if name.startswith(group)]
               for group in ("XGB_STANDALONE_", "LSTM_STANDALONE_"))

#: Settings that take their value from another one, unless they are set themselves:
#: {setting: (the one it follows, its value)}. One that is followed comes before its followers.
FOLLOWS = {
    "TEST_END":             ("FULL_DATA_END", lambda v: v),
    "ML_TARGET_FLOOR_Q":    ("PROXY_FLOOR_Q", lambda v: 0.01 if v is None else 0.0),
    "REALGARCH_FLOOR_Q":    ("PROXY_FLOOR_Q", lambda v: 0.001 if v is None else 0.0),
    "COMBINER_GARCH_SPECS": ("GARCH_SPECS", lambda v: v),
    "LSTM_HYBRID_SPECS":    ("XGB_HYBRID_SPECS", lambda v: v),
    "XGB_STANDALONE_N_LAGS":    ("ML_N_LAGS", lambda v: v),
    "LSTM_STANDALONE_LOOKBACK": ("ML_N_LAGS", lambda v: v),
    **{f"XGB_HYBRID_{n}": (f"XGB_STANDALONE_{n}", lambda v: v) for n in _XGB},
    **{f"LSTM_HYBRID_{n}": (f"LSTM_STANDALONE_{n}", lambda v: v) for n in _LSTM},
}

#: Names until January 2027, which A1_main.ipynb and the saved runs of article A1 have:
#: {old name: the names in its place}
RENAMED = {
    "HYBRID_SPECS": ("XGB_HYBRID_SPECS",),
    **{f"XGB_{n}": (f"XGB_STANDALONE_{n}",) for n in _XGB},
    **{f"HYBRID_{n}": (f"XGB_HYBRID_{n}",) for n in _XGB},
    **{f"LSTM_{n}": (f"LSTM_STANDALONE_{n}", f"LSTM_HYBRID_{n}") for n in _LSTM},
}


def _plain(value):
    """Lists as tuples, so that settings read back from a saved run compare equal."""
    if isinstance(value, Mapping):
        return {name: _plain(v) for name, v in value.items()}
    return tuple(_plain(v) for v in value) if isinstance(value, (list, tuple)) else value


def seed(c: Mapping, in_a1: int) -> int:
    """
    RANDOM_SEED for the two places that had a fixed seed of their own, `in_a1`, in article
    A1. With A1's RANDOM_SEED they keep it, so that its results stay; any other RANDOM_SEED
    reaches them like everything else.
    """
    return in_a1 if c["RANDOM_SEED"] == A1["RANDOM_SEED"] else c["RANDOM_SEED"]


def current_names(config: Mapping) -> dict:
    """The settings of a saved run, e.g. `run.config`, with the old names replaced."""
    return {new: value for name, value in config.items() for new in RENAMED.get(name, (name,))}


def unknown_setting(name: str) -> ValueError:
    if name.upper() in RENAMED:
        new = RENAMED[name.upper()][0]
        follower = next((n for n, (source, _) in FOLLOWS.items() if source == new), "")
        return ValueError(f"{name} is now {new}"
                          + (f", and {follower} follows it unless you set it." if follower else "."))
    close = get_close_matches(name.upper(), REFERENCE, n=1)
    return ValueError(f"there is no setting {name!r}."
                      + (f" Did you mean {close[0]}?" if close else ""))


def settings(start: Mapping, **changes) -> dict:
    """
    All settings of a run: those of `start` (A1, or an earlier result of this function)
    with `changes`. What you do not name keeps its value from `start`.

    A setting that follows another one (FOLLOWS) changes together with it, unless it is
    set itself: XGB_STANDALONE_TUNE="never" also holds for XGB-COMB.
    """
    known = {**A1, **RUN_SETTINGS}
    for name in (*start, *changes):
        if name not in known:
            raise unknown_setting(name)
    before = {**known, **start}
    c = {name: _plain(value) for name, value in {**before, **changes}.items()}
    for name, (source, rule) in FOLLOWS.items():
        if name not in changes and _plain(before[name]) == _plain(rule(before[source])):
            c[name] = _plain(rule(c[source]))
    _check(c, changes)
    return c


def _check(c: dict, changes: Mapping) -> None:
    for name, setting in REFERENCE.items():
        mistake = setting.mistake(c[name])
        if mistake:
            raise ValueError(f'{name} is {c[name]!r}; {mistake}. explain("{name}") says more.')
        if setting.only_with and c[name] != A1[name]:
            other, needed = setting.only_with
            if c[other] != needed:
                raise ValueError(f"{name} has no effect without {other}={needed!r}.")
        # A hybrid that is searched can have taken over values fixed for the standalone model.
        # The search replaces them, so only values set for the hybrid itself are a mistake.
        taken_over = (name in FOLLOWS and name not in changes
                      and c[name] == FOLLOWS[name][1](c[FOLLOWS[name][0]]))
        if setting.fixes and c[name] != A1[name] and not taken_over:
            tune, space = f"{setting.fixes}_TUNE", f"{setting.fixes}_SEARCH_SPACE"
            fixed = c[name] if isinstance(c[name], dict) else [setting.hyperparameter]
            both = [h for h in fixed if h in c[space]]
            if c[tune] != "never" and both:
                raise ValueError(
                    f"{name} has no effect on {', '.join(both)}: the search chooses that. Set "
                    f'{tune}="never" to run without a search, or leave it out of {space}.')

    if not c["FULL_DATA_START"] < c["TRAIN_END"]:
        raise ValueError(f"the training period ends on {c['TRAIN_END']}, before the data start "
                         f"on {c['FULL_DATA_START']}.")
    if not c["TRAIN_END"] < c["TEST_START"] <= c["TEST_END"]:
        raise ValueError(f"the test period {c['TEST_START']} to {c['TEST_END']} must come after "
                         f"the training period, which ends on {c['TRAIN_END']}.")
    if c["TEST_END"] > c["FULL_DATA_END"]:
        raise ValueError(f"the test period ends on {c['TEST_END']}, but the prices end before "
                         f"{c['FULL_DATA_END']}. Set FULL_DATA_END to the day after the last one "
                         f"you need.")
    if c["TICKER"] is not None and c["ROLL_HANDLING"] != "none":
        resolve_roll_rule(c["TICKER"])

    inputs = c["COMBINER_GARCH_SPECS"]
    if c["COMBINER_MODELS"] and not inputs:
        raise ValueError("the combiners have no GARCH model to combine. Set COMBINER_GARCH_SPECS, "
                         "or COMBINER_MODELS=[] to run without them.")
    if c["GARCH_EW"] and (c["MODELS"] is None or "GARCH-EW" in c["MODELS"]):
        missing = [spec for spec in inputs if spec not in c["GARCH_SPECS"]]
        if missing or len(inputs) < 2:
            raise ValueError(
                "GARCH-EW averages at least two of the models in GARCH_SPECS, "
                + (f"but {missing} of COMBINER_GARCH_SPECS are not there" if missing
                   else f"but has {len(inputs)}")
                + ". Set GARCH_EW=False to run without it.")


def differences(c: Mapping, start: Mapping = A1) -> dict:
    """
    {setting: (value in `start`, value in `c`)} where they differ, run names left out. Both
    can be the settings of a saved run, `run.config`.
    """
    c, start = current_names(c), current_names(start)
    return {name: (_plain(start.get(name)), _plain(c.get(name))) for name in A1
            if _plain(start.get(name)) != _plain(c.get(name))}
