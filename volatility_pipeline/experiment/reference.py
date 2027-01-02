"""
What every setting means and which values it can have.

This is the one place where a setting is described. Three things are made from it:

    settings()     refuses a value that is not possible
    explain()      shows an entry in a notebook
    SETTINGS.md    the manual; update_manual() writes its reference part

Options are read from the code that implements them (PROXY_REGISTRY, TUNE_MODES, ...), so
a new one appears here by itself, without a meaning. Hyperparameters are described next to
their models, in XGB_HYPERPARAMETERS and LSTM_HYPERPARAMETERS. tests/test_manual.py then asks for it.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from numbers import Integral, Real
from pathlib import Path
from typing import Callable, Iterable, Mapping

from ..data import ROLL_HANDLING_MODES, SNAPSHOT_MODES
from ..data.rolls import ROLL_RULES
from ..evaluation import PROXY_REGISTRY
from ..evaluation.metrics import LOSS_FUNCTIONS
from ..models import (
    LSTM_HYPERPARAMETERS, TUNE_MODES, XGB_HYPERPARAMETERS, XGB_SEARCH_SPACE,
)
from ..models.garch_models import _ARCH_DIST, _ARCH_VOL
from ..models.tuning import space_problem
from ..models.xgb_models import _DEFAULT_XGB_PARAMS, xgb


@dataclass(frozen=True)
class Setting:
    what: str                           # one line: what it decides
    more: str = ""                      # what to know before changing it
    options: Mapping | None = None      # {value: meaning}
    many: bool = False                  # the value is a list of options
    parts: Mapping | None = None        # {part: {value: meaning}}; the value is a list of tuples
    kind: str = ""                      # any other value, in words ...
    valid: Callable | None = None       # ... and the check that it is one
    none: str = ""                      # what None means; empty: None is not possible
    problem: Callable | None = None     # for a dict: what is wrong with it, in words
    entries: Mapping | None = None      # for a dict: {what it can contain: meaning}
    only_with: tuple = ()               # (setting, value): without it, this one has no effect
    fixes: str = ""                     # fixed values for this search: "XGB", "HYBRID" or "LSTM" ...
    hyperparameter: str = ""            # ... and for which one, unless it is a dict
    related: tuple = ()

    @property
    def expected(self) -> str:
        """The possible values in words."""
        if self.parts:
            entry = tuple(next(iter(values)) for values in self.parts.values())
            words = [f"a list; an entry looks like {entry}"]
        elif self.many:
            words = [f"a list with values from {tuple(self.options)}"]
        elif self.options:
            words = [f"one of {tuple(self.options)}"]
        else:
            words = []
        return ", or ".join(words + [w for w in (self.kind, "None" if self.none else "") if w])

    def mistake(self, value) -> str:
        """Why `value` is not possible; empty if it is."""
        if value is not None and self.problem:
            return self.problem(value)
        return "" if self.accepts(value) else f"it must be {self.expected}"

    def accepts(self, value) -> bool:
        if value is None:
            return bool(self.none)
        if self.parts:
            return isinstance(value, tuple) and all(
                isinstance(entry, tuple) and len(entry) == len(self.parts)
                and all(v in tuple(values) for v, values in zip(entry, self.parts.values()))
                for entry in value)
        if self.many:
            return isinstance(value, tuple) and all(v in tuple(self.options) for v in value)
        return (value in tuple(self.options or ())) or bool(self.valid and self.valid(value))


# ---------------------------------------------------------------------------
# Kinds of values
# ---------------------------------------------------------------------------

def _options(values: Iterable, meanings: Mapping) -> dict:
    """The options the code has, each with its meaning; empty where it is missing."""
    return {value: meanings.get(value, "") for value in values}


def _is_number(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _whole(low: int) -> dict:
    return dict(kind=f"a whole number from {low}",
                valid=lambda v: isinstance(v, Integral) and not isinstance(v, bool) and v >= low)


def _share(zero: bool = False) -> dict:
    return dict(kind="a number from 0 to below 1" if zero else "a number between 0 and 1",
                valid=lambda v: _is_number(v) and (0 <= v < 1 if zero else 0 < v < 1))


def _is_date(value) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


def _is_text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _params_problem(params) -> str:
    """What is wrong with fixed hyperparameters of XGB; empty if nothing is."""
    if not isinstance(params, Mapping) or not params:
        return f"it must be {_PARAMS['kind']}, or None"
    for name, value in params.items():
        if name in ("random_state", "n_jobs", "verbosity"):
            return f"{name} is set by the package; the seed is RANDOM_SEED"
        if name not in xgb.XGBRegressor().get_params():
            return f"XGBoost has no parameter {name!r}"
        h = XGB_HYPERPARAMETERS.get(name)
        if h and not h.accepts(value):
            return f"{name} is {value!r}; it must be {h.possible}"
    return ""


_PARAMS = dict(
    kind='a dict with the values to use, e.g. {"max_depth": 3, "n_estimators": 300}',
    problem=_params_problem,
    entries={name: f"{h.what} Possible: {h.possible}. If you set nothing: "
                   f"{XGB_SEARCH_SPACE[name][0]} to {XGB_SEARCH_SPACE[name][1]} in a search, "
                   f"{_DEFAULT_XGB_PARAMS[name]} without." for name, h in XGB_HYPERPARAMETERS.items()})
_XGB_SPACE = dict(
    kind='a dict with the lowest and the highest value to try, e.g. {"max_depth": (2, 4)}',
    problem=lambda v: space_problem(v, XGB_HYPERPARAMETERS), entries=_PARAMS["entries"])
_LSTM_SPACE = dict(
    kind='a dict with the values to try, e.g. {"hidden_size": [16, 32], "lr": (0.001, 0.01)}',
    problem=lambda v: space_problem(v, LSTM_HYPERPARAMETERS),
    entries={name: f"{'A list of the values to try' if h.choices else 'The lowest and the highest value'}"
                   f", each one {h.possible}. Without a search: LSTM_{name.upper()}."
             for name, h in LSTM_HYPERPARAMETERS.items()})


def _lstm_value(name: str) -> Setting:
    """The fixed value of one hyperparameter of the LSTM models."""
    h = LSTM_HYPERPARAMETERS[name]
    return Setting(h.what, kind=h.possible, valid=h.accepts, fixes="LSTM", hyperparameter=name,
                   related=("LSTM_TUNE", "LSTM_SEARCH_SPACE"))


_DATE = dict(kind='a date written as "2026-06-30"', valid=_is_date)
_PROCESSES = dict(kind="a whole number from 1, or -1 for one per core",
                  valid=lambda v: v == -1 or _whole(1)["valid"](v))

_PROXIES = _options(PROXY_REGISTRY, {
    "garman_klass_overnight":
        "Whole day: Garman-Klass (open, high, low, close) plus the squared overnight return.",
    "rogers_satchell_overnight":
        "Whole day: Rogers-Satchell plus the squared overnight return. Unlike "
        "garman_klass_overnight, not inflated by a steady rise or fall during the day.",
    "squared":
        "Whole day: the squared daily return. Right on average but very noisy, so tests find "
        "fewer differences between models.",
    "garman_klass":
        "Trading session only: Garman-Klass, without the overnight move.",
    "parkinson":
        "Trading session only: from the high and the low. The simplest one; a steady rise or "
        "fall inflates it the most.",
    "rogers_satchell":
        "Trading session only: open, high, low, close; not inflated by a steady rise or fall.",
})
_FAMILIES = _options(_ARCH_VOL, {
    "GARCH": "The basic model: a gain and a loss of the same size have the same effect.",
    "GJR-GARCH": "A loss can have a different effect than a gain.",
    "EGARCH": "Models the logarithm of the variance; gains and losses can differ (ASYM_ORDER).",
    "APARCH": "Also estimates the power of the volatility; gains and losses can differ (ASYM_ORDER).",
    "FIGARCH": "Long memory: the effect of a shock fades very slowly. The slowest to estimate.",
})
_ERRORS = _options(_ARCH_DIST, {
    "normal": "Normal errors.",
    "t": "Student-t errors: large moves are more likely.",
    "ged": "Generalized error distribution: another way to allow larger moves.",
})
_MODES = {
    "features": "XGB or LSTM forecasts the variance, with the GARCH forecast as one more input.",
    "residual": "XGB or LSTM forecasts the error of the GARCH model, which is added to its forecast.",
}
_GARCH_MODELS = {"family": _FAMILIES, "errors": _ERRORS}
_HYBRIDS = {"family": _FAMILIES, "errors": _ERRORS, "mode": _MODES}
_TUNING = _options(TUNE_MODES, {
    "never": "No search: the values you fix are used.",
    "first": "One search at the first estimation; its result is kept for the whole test period.",
    "always": "A new search at every re-estimation. Very slow, hours for an LSTM.",
})
_ONE_AT_A_TIME = {1: "One after another. With more, the order in which they finish would change the "
                     "result from run to run."}
_YES_NO = {True: "Yes.", False: "No."}


# ---------------------------------------------------------------------------
# The settings, by the decision they belong to
# ---------------------------------------------------------------------------

#: {topic: {setting: Setting}}, in the order in which a scenario is thought through.
TOPICS: Mapping[str, Mapping[str, Setting]] = {
    "Market and period": {
        "TICKER": Setting(
            "The market, by its Yahoo Finance name.",
            "Another market needs its contract-roll rule first (ROLL_RULES in "
            'volatility_pipeline/data/rolls.py). Without a rule it runs only with ROLL_HANDLING="none".',
            options=_options(ROLL_RULES, {"BZ=F": "Brent crude oil.", "NG=F": "Henry Hub natural gas."}),
            kind="another Yahoo ticker", valid=_is_text,
            none="Not chosen yet; a run needs it.", related=("ROLL_HANDLING",)),
        "FULL_DATA_START": Setting(
            "The first day of the price data, and of the training period.", **_DATE),
        "FULL_DATA_END": Setting(
            "The day after the last day of the price data.",
            'This day itself is not included: for prices up to 31 December 2026 write "2027-01-01". '
            "Each pair of start and end dates has its own price file, so new dates never change "
            "the data of earlier runs.", related=("TEST_END", "DATA_SNAPSHOT"), **_DATE),
        "TRAIN_END": Setting(
            "The last day of the first training period.",
            "The models are estimated on the days up to here before the first forecast. The proxy "
            "floor is measured on these days too.",
            related=("TEST_START", "WINDOW_TYPE"), **_DATE),
        "TEST_START": Setting(
            "The first day that is forecast and scored.",
            "Use the day after TRAIN_END: trading days between the two are not used at all.", **_DATE),
        "TEST_END": Setting(
            "The last day that is forecast and scored.",
            "An early date, two months after TEST_START for instance, makes a quick try-out. The "
            "test period needs at least 20 trading days.",
            related=("TEST_START",), **_DATE),
        "DATA_SNAPSHOT": Setting(
            "Whether prices come from the saved file or from Yahoo.",
            "A saved file keeps runs repeatable, because Yahoo sometimes corrects old prices.",
            options=_options(SNAPSHOT_MODES, {
                "auto": "Use the saved file; download and save it if there is none.",
                "refresh": "Download again and replace the saved file. Not for the dates of a "
                           "finished article: its runs could no longer be repeated exactly.",
                "off": "Always download, and save nothing.",
            }), related=("DATA_SNAPSHOT_DIR",)),
        "DATA_SNAPSHOT_DIR": Setting(
            "The folder of the saved price files.",
            kind="a folder", valid=lambda v: _is_text(v) or isinstance(v, Path),
            none="The folder data/ of the repository."),
    },
    "The variance to forecast": {
        "VARIANCE_PROXY": Setting(
            "The measure of each day's variance that all models are scored on.",
            "The true variance cannot be observed, so a proxy stands in for it. GARCH models "
            "forecast the variance of the whole day, so a whole-day proxy is the fair one; a "
            "session-only proxy makes their forecasts look too high. XGB and LSTM also learn to "
            "forecast this proxy, unless ML_TARGET_PROXY says otherwise. Losses of runs with "
            "different proxies cannot be compared.",
            options=_PROXIES, related=("ML_TARGET_PROXY", "REALIZED_GARCH_SPECS", "PROXY_FLOOR_Q")),
        "ML_TARGET_PROXY": Setting(
            "The measure of variance that XGB and LSTM learn to forecast.",
            "Scoring stays on VARIANCE_PROXY. This separates the model from its information: "
            'trained on "squared", XGB and LSTM learn from daily returns only, as GARCH does. '
            "GARCH and Realized GARCH are not affected.",
            options=_PROXIES, none="The same as VARIANCE_PROXY.", related=("VARIANCE_PROXY",)),
        "ROLL_HANDLING": Setting(
            "What happens on days when the price series switches to the next contract.",
            "On such a day the price jumps without a real market move.",
            options=_options(ROLL_HANDLING_MODES, {
                "adjust": "Keep the day, without the jump: its return is from open to close, and "
                          "the overnight part of a proxy is 0.",
                "drop": "Remove the day everywhere: estimation, inputs and scoring.",
                "none": "Leave the jump in the data.",
            }), related=("TICKER",)),
        "PROXY_FLOOR_Q": Setting(
            "The floor for very small proxy values.",
            "Values below this quantile are raised to it; 0.01 is the lowest 1% of the positive "
            "training values. Days with almost no variance would otherwise dominate models that "
            "learn its logarithm.",
            none="No floor.", related=("ML_TARGET_FLOOR_Q", "REALGARCH_FLOOR_Q"), **_share()),
        "ML_TARGET_FLOOR_Q": Setting(
            "A second floor, only for what XGB and LSTM learn to forecast.",
            "0 means none. It becomes 0.01 by itself when PROXY_FLOOR_Q is None, so there is "
            "always exactly one floor.", **_share(zero=True)),
        "REALGARCH_FLOOR_Q": Setting(
            "A second floor, only for the measure in Realized GARCH.",
            "0 means none. It becomes 0.001 by itself when PROXY_FLOOR_Q is None.",
            **_share(zero=True)),
    },
    "Rolling evaluation": {
        "N_AHEAD": Setting(
            "How many days ahead the forecasts are.", "Longer horizons are not implemented yet.",
            options={1: "The next trading day."}),
        "REFIT_EVERY": Setting(
            "After how many test days the models are estimated again.",
            "In between, the parameters stay and only the newest returns are added. Most of the "
            "computing time is re-estimation: 1 can take up to ten times as long as 10.",
            related=("WINDOW_TYPE",), **_whole(1)),
        "WINDOW_TYPE": Setting(
            "Which past days a re-estimation uses.",
            options={"expanding": "All days from FULL_DATA_START on; the sample grows.",
                     "sliding": "Only the last WINDOW_SIZE days; old days drop out."},
            related=("WINDOW_SIZE", "REFIT_EVERY")),
        "WINDOW_SIZE": Setting(
            "The length of the sliding window in trading days.",
            "250 is about a year. It cannot be longer than the first training period. Short "
            "windows react faster to new market conditions, but leave little data for XGB, LSTM "
            "and FIGARCH.",
            none="As many days as the first training period has.",
            only_with=("WINDOW_TYPE", "sliding"), **_whole(1)),
    },
    "Models": {
        "MODELS": Setting(
            "Which of the scenario's models are run.",
            "The settings below define the models; this one picks from them by name, for instance "
            "for a quick try-out. model_names(c) lists the names.",
            kind="a list of names",
            valid=lambda v: isinstance(v, tuple) and bool(v) and all(_is_text(n) for n in v),
            none="All of them.", related=("GARCH_SPECS", "DM_BENCHMARK")),
        "GARCH_SPECS": Setting(
            "The GARCH models, each as (family, errors).",
            "GARCH-EW, XGB-COMB and LSTM-COMB use the same list, unless COMBINER_GARCH_SPECS is "
            "set. An empty list, [], runs none.",
            parts=_GARCH_MODELS, related=("COMBINER_GARCH_SPECS", "ASYM_ORDER")),
        "ASYM_ORDER": Setting(
            "Whether gains and losses can have different effects in EGARCH and APARCH.",
            "The other families are not affected.",
            options={1: "Yes, as in the literature.", 0: "No: the symmetric versions."},
            related=("GARCH_SPECS",)),
        "REALIZED_GARCH_SPECS": Setting(
            "The Realized GARCH models, one for each measure of variance in the list.",
            "Realized GARCH also learns from a measure built from the day's prices, not only from "
            "returns. An empty list runs none.",
            options=_PROXIES, many=True, related=("VARIANCE_PROXY",)),
        "GARCH_EW": Setting(
            "Whether GARCH-EW is reported: the plain average of the GARCH forecasts.",
            "The simple benchmark for the combiners. It needs at least two GARCH models.",
            options=_YES_NO, related=("COMBINER_GARCH_SPECS",)),
        "COMBINER_MODELS": Setting(
            "The combiners: one XGB or LSTM that gets the forecasts of all GARCH models.",
            "XGB-COMB uses the HYBRID_ settings, LSTM-COMB the LSTM_ settings. An empty list runs none.",
            options={"xgb": "XGB-COMB.", "lstm": "LSTM-COMB."}, many=True,
            related=("COMBINER_GARCH_SPECS", "HYBRID_SPECS")),
        "COMBINER_GARCH_SPECS": Setting(
            "The GARCH models that go into the combiners and into GARCH-EW.",
            "Set it to use fewer of them there than are reported on their own.",
            parts=_GARCH_MODELS, related=("GARCH_SPECS", "COMBINER_MODELS", "GARCH_EW")),
        "HYBRID_SPECS": Setting(
            "Hybrids of XGB and one GARCH model, each as (family, errors, mode).",
            "Unlike the combiners, each one uses a single GARCH model. An empty list runs none.",
            parts=_HYBRIDS, related=("LSTM_HYBRID_SPECS", "COMBINER_MODELS", "HYBRID_TUNE")),
        "LSTM_HYBRID_SPECS": Setting(
            "Hybrids of LSTM and one GARCH model, each as (family, errors, mode).",
            "With only HYBRID_SPECS set, every XGB hybrid also gets its LSTM version. Write "
            "LSTM_HYBRID_SPECS=[] to have the XGB ones alone.",
            parts=_HYBRIDS, related=("HYBRID_SPECS",)),
    },
    "Machine learning: inputs and XGB": {
        "ML_N_LAGS": Setting(
            "How many past days XGB, LSTM, the hybrids and the combiners see.",
            "For each of these days they get the return and the squared return. It is never tuned, "
            "so that XGB and LSTM are compared on the same information.",
            related=("XGB_N_LAGS", "HYBRID_N_LAGS", "LSTM_LOOKBACK"), **_whole(1)),
        "XGB_N_LAGS": Setting(
            "How many past days XGB-Standalone sees.",
            "Set it only to give this model other information than the rest.", **_whole(1)),
        "XGB_USE_RETURNS": Setting(
            "Whether XGB-Standalone sees the returns next to the squared returns.",
            "Without them it cannot tell a gain from a loss.", options=_YES_NO),
        "XGB_TUNE": Setting(
            "When the hyperparameters of XGB-Standalone are searched.",
            "Use the same cadence for XGB, the hybrids and LSTM; otherwise the comparison favours "
            "the one that is tuned more.",
            options=_TUNING,
            related=("XGB_SEARCH_SPACE", "XGB_N_TRIALS", "XGB_PARAMS", "HYBRID_TUNE", "LSTM_TUNE")),
        "XGB_N_TRIALS": Setting(
            "How many combinations a search for XGB-Standalone tries.",
            'Not used with XGB_TUNE="never".', related=("XGB_SEARCH_SPACE",), **_whole(1)),
        "XGB_OPTUNA_JOBS": Setting(
            "How many combinations of a search for XGB-Standalone are tried at the same time.",
            "The models already run side by side, see PARALLEL_JOBS.", options=_ONE_AT_A_TIME),
        "XGB_SEARCH_SPACE": Setting(
            "Which hyperparameters of XGB-Standalone are searched, and between which values.",
            "This is the whole list: a hyperparameter that is not in it is not searched and keeps "
            'its value from XGB_PARAMS. To change one range and keep the rest, write '
            '{**A1["XGB_SEARCH_SPACE"], "max_depth": (2, 4)}. Not used with XGB_TUNE="never".',
            related=("XGB_TUNE", "XGB_PARAMS", "HYBRID_SEARCH_SPACE"), **_XGB_SPACE),
        "XGB_PARAMS": Setting(
            "The values of hyperparameters of XGB-Standalone that are not searched.",
            "What you leave out keeps the package's value, see the table. Any other parameter of "
            "XGBoost's XGBRegressor is possible too.",
            none="The package's values for all of them.", fixes="XGB",
            related=("XGB_TUNE", "XGB_SEARCH_SPACE", "HYBRID_PARAMS"), **_PARAMS),
        "HYBRID_N_LAGS": Setting(
            "How many past days XGB-COMB and the XGB hybrids see.",
            "Set it only to give these models other information than the rest.", **_whole(1)),
        "HYBRID_USE_RETURNS": Setting(
            "Whether XGB-COMB and the XGB hybrids see the returns next to the squared returns.",
            options=_YES_NO),
        "HYBRID_TUNE": Setting(
            "When the hyperparameters of XGB-COMB and the XGB hybrids are searched.",
            options=_TUNING,
            related=("HYBRID_SEARCH_SPACE", "HYBRID_N_TRIALS", "HYBRID_PARAMS", "XGB_TUNE", "LSTM_TUNE")),
        "HYBRID_N_TRIALS": Setting(
            "How many combinations a search for XGB-COMB and each XGB hybrid tries.",
            'Not used with HYBRID_TUNE="never".', related=("HYBRID_SEARCH_SPACE",), **_whole(1)),
        "HYBRID_OPTUNA_JOBS": Setting(
            "How many combinations of such a search are tried at the same time.",
            options=_ONE_AT_A_TIME),
        "HYBRID_SEARCH_SPACE": Setting(
            "Which hyperparameters of XGB-COMB and the XGB hybrids are searched, and between which "
            "values.", "Works as XGB_SEARCH_SPACE, with HYBRID_PARAMS for the rest.",
            related=("HYBRID_TUNE", "HYBRID_PARAMS", "XGB_SEARCH_SPACE"), **_XGB_SPACE),
        "HYBRID_PARAMS": Setting(
            "The values of hyperparameters of XGB-COMB and the XGB hybrids that are not searched.",
            "Works as XGB_PARAMS.", none="The package's values for all of them.", fixes="HYBRID",
            related=("HYBRID_TUNE", "HYBRID_SEARCH_SPACE", "XGB_PARAMS"), **_PARAMS),
    },
    "Machine learning: LSTM": {
        "LSTM_LOOKBACK": Setting(
            "How many past days the LSTM models see.",
            "Set it only to give LSTM other information than XGB.", **_whole(1)),
        "LSTM_TUNE": Setting(
            "When the hyperparameters of the LSTM models are searched.",
            "Without a search, the network is the one you describe with LSTM_HIDDEN_SIZE, "
            "LSTM_NUM_LAYERS, LSTM_DROPOUT, LSTM_LR and LSTM_BATCH_SIZE.",
            options=_TUNING, related=("LSTM_SEARCH_SPACE", "LSTM_N_TRIALS", "XGB_TUNE", "HYBRID_TUNE")),
        "LSTM_N_TRIALS": Setting(
            "How many combinations a search for an LSTM model tries.",
            'Every trial trains a whole network. Not used with LSTM_TUNE="never".',
            related=("LSTM_SEARCH_SPACE",), **_whole(1)),
        "LSTM_SEARCH_SPACE": Setting(
            "Which hyperparameters of the LSTM models are searched, and which values are tried.",
            "This is the whole list: a hyperparameter that is not in it is not searched and keeps "
            "the value of its own setting. To change one entry and keep the rest, write "
            '{**A1["LSTM_SEARCH_SPACE"], "hidden_size": [8, 16]}. Not used with LSTM_TUNE="never".',
            related=("LSTM_TUNE", "LSTM_HIDDEN_SIZE", "LSTM_NUM_LAYERS", "LSTM_DROPOUT", "LSTM_LR",
                     "LSTM_BATCH_SIZE"), **_LSTM_SPACE),
        "LSTM_HIDDEN_SIZE": _lstm_value("hidden_size"),
        "LSTM_NUM_LAYERS": _lstm_value("num_layers"),
        "LSTM_DROPOUT": _lstm_value("dropout"),
        "LSTM_LR": _lstm_value("lr"),
        "LSTM_BATCH_SIZE": _lstm_value("batch_size"),
        "LSTM_MAX_EPOCHS": Setting(
            "The most passes through the training data.",
            "Training usually stops earlier, see LSTM_PATIENCE. Never tuned.",
            related=("LSTM_PATIENCE",), **_whole(1)),
        "LSTM_PATIENCE": Setting(
            "Training stops after this many passes without improvement on the validation days.",
            "Never tuned.", related=("LSTM_MAX_EPOCHS", "LSTM_VAL_FRACTION"), **_whole(1)),
        "LSTM_VAL_FRACTION": Setting(
            "The share of the training days kept apart to decide when training stops.",
            "Always the most recent ones. Never tuned.", related=("LSTM_PATIENCE",), **_share()),
        "LSTM_WINSOR_LIMITS": Setting(
            "The share of extreme inputs that is cut, as (lowest, highest).",
            "(0.01, 0.01) limits the lowest and the highest 1% of the returns and squared returns "
            "the network sees; (0, 0) cuts nothing. What it learns to forecast is not cut.",
            kind="two numbers from 0 to below 0.5",
            valid=lambda v: isinstance(v, tuple) and len(v) == 2
            and all(_is_number(x) and 0 <= x < 0.5 for x in v)),
        "LSTM_RETRANSFORM": Setting(
            "How the network's output, a logarithm, becomes a variance.",
            'Hybrids in "residual" mode do not use logarithms and are not affected.',
            options={"smearing": "With Duan's correction, so the forecast is right on average.",
                     "none": "Without it. The forecasts are far too low; only to show the effect."}),
        "LSTM_DEVICE": Setting(
            "Where the networks are computed.",
            "The device changes the numbers slightly, so use one for all runs you compare.",
            options={"cpu": "The processor. A repeated run gives identical numbers.",
                     "mps": "The graphics unit of a Mac. Identical repetition is not guaranteed.",
                     "cuda": "An NVIDIA graphics card. Identical repetition is not guaranteed."},
            none="A graphics unit if there is one, otherwise the processor: another computer can "
                 "give other numbers."),
    },
    "Tests and tables": {
        "TEST_LOSS": Setting(
            "The loss that the Diebold-Mariano test and the MCS compare models on.",
            "The same proxy and the same loss are needed to compare two runs.",
            options=_options(LOSS_FUNCTIONS, {
                "qlike": "Punishes forecasts that are too low more. Ranks models correctly with a "
                         "noisy proxy too, if that proxy is right on average.",
                "squared": "The squared error. Ranks correctly under the same condition, but a few extreme "
                           "days decide the result.",
                "absolute": "The absolute error. Extreme days count less, but a noisy proxy can "
                            "change the ranking.",
            }), related=("VARIANCE_PROXY", "REPORT_METRICS")),
        "REPORT_METRICS": Setting(
            "The columns of the table of results, metrics.csv.",
            options={"QLIKE": "The mean QLIKE loss.",
                     "RMSE": "The root of the mean squared error.",
                     "MAE": "The mean absolute error.",
                     "MSE": "The mean squared error."},
            many=True, related=("TEST_LOSS",)),
        "DM_BENCHMARK": Setting(
            "The model that the Diebold-Mariano test compares every other model with.",
            "If this model is not part of the run, the table dm_vs_benchmark is left out.",
            kind="the name of a model, see model_names(c)", valid=_is_text, related=("DM_ALPHA",)),
        "DM_ALPHA": Setting(
            "The significance level of the Diebold-Mariano test.",
            "0.05 is 5%.", related=("DM_BENCHMARK",), **_share()),
        "MCS_ALPHA": Setting(
            "The significance level of the Model Confidence Set.",
            "0.05 gives the set that holds the best model with 95% confidence. A higher level "
            "gives a smaller set.", related=("MCS_BLOCK_SIZE",), **_share()),
        "MCS_BLOCK_SIZE": Setting(
            "The average block length, in days, of the bootstrap in the MCS.",
            "Blocks keep neighbouring days together, because their losses are related.",
            options={"sqrt": "The square root of the number of test days: 31 for 1,000 days.",
                     "cbrt": "The cube root: 10 for 1,000 days."},
            related=("N_BOOT",), **_whole(1)),
        "N_BOOT": Setting(
            "The number of bootstrap samples in the MCS and the normality tests.",
            "More makes the p-values more exact and the tests slower.", **_whole(1)),
        "RANDOM_SEED": Setting(
            "The one seed of everything random.",
            "It is used by the hyperparameter searches, XGB, LSTM, and the bootstraps and "
            "simulations in the tests. The same settings with the same seed give identical numbers, "
            "also with another PARALLEL_JOBS. GARCH has no randomness. With 42, two places keep "
            "the seed of their own they had in article A1, so that its results stay the same: the "
            "fit of XGB after a search, and the Anderson-Darling test of the GARCH residuals.",
            kind="a whole number from 0", valid=_whole(0)["valid"]),
    },
    "Name, saving and computing": {
        "RUN_LABEL": Setting(
            'A short name of the scenario, e.g. "sliding500"; the run\'s folder name ends with it.',
            kind="a text", valid=_is_text, none="Not chosen yet; needed to save a run."),
        "RUN_PURPOSE": Setting(
            "One line on why the run is made, for the table in experiments/README.md.",
            kind="a text", valid=lambda v: isinstance(v, str)),
        "EXPORT_ROOT": Setting(
            "The folder that gets the run's folder.",
            '"results" is for try-outs. For runs to keep, use "experiments/<article>/results".',
            kind="a folder", valid=lambda v: _is_text(v) or isinstance(v, Path)),
        "PARALLEL_JOBS": Setting(
            "How many models are computed at the same time.",
            "It changes the speed, not the results. Use fewer than all cores to keep working on "
            "the computer meanwhile.", **_PROCESSES),
    },
}

#: {setting: Setting}
REFERENCE: Mapping[str, Setting] = {name: s for entries in TOPICS.values()
                                    for name, s in entries.items()}
