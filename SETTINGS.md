# Settings manual

How to set up a new scenario: which decisions you make, what you can choose, and what every
setting does. The second half, [Reference](#reference), describes all settings one by one.

In a notebook, `explain()` shows the same descriptions:

```python
from volatility_pipeline.experiment import explain

explain()                     # all settings, by topic
explain("VARIANCE_PROXY")     # one setting with its options
explain("proxy")              # every setting that has to do with this word
```

## 1. What a scenario is

A scenario is one complete set of settings: the market, the period, how the true variance is
measured, the models, how they are estimated and how they are compared. One scenario gives one
run, and one folder of results.

You write only the settings your scenario is about. All others come from a starting point, so
that no setting is ever left open:

```python
from volatility_pipeline.experiment import (
    A1, describe_models, differences, explain, model_names, run_experiment, settings,
)

c = settings(A1, TICKER="NG=F", RUN_LABEL="sliding500", WINDOW_TYPE="sliding", WINDOW_SIZE=500)
```

Here `A1`, the settings of the first article, is the starting point. It is only that: you can
change every value, and [make a starting point of your own](#5-your-own-starting-point).

## 2. Creating a scenario, step by step

### Step 1: write down the question

One sentence, for example: "Do the results hold if the models forget old data?" It tells you
which settings must change. Leave the rest alone: if two things change at once, you cannot tell
which of them made the difference.

### Step 2: go through the decisions

| Decision | Ask yourself | Settings |
|---|---|---|
| Market and period | Which market? Where does the training end and the test begin? | [Market and period](#market-and-period) |
| The true variance | What are the forecasts compared with? What do XGB and LSTM learn? What happens on roll days? | [The variance to forecast](#the-variance-to-forecast) |
| Estimation over time | All past data, or only the most recent? How often are the models estimated again? | [Rolling evaluation](#rolling-evaluation) |
| Models | Which GARCH models? Combiners, or hybrids with one GARCH model? | [Models](#models) |
| Machine learning | How many past days do the models see? Are their hyperparameters [searched or fixed](#4-xgb-and-lstm-searched-or-fixed-hyperparameters)? | [All models](#machine-learning-all-models), XGB: [alone](#machine-learning-xgb-standalone) and [hybrids](#machine-learning-xgb-comb-and-xgb-hybrids), LSTM: [alone](#machine-learning-lstm-standalone) and [hybrids](#machine-learning-lstm-comb-and-lstm-hybrids) |
| Comparison | Which loss, which benchmark, which significance level? | [Tests and tables](#tests-and-tables) |
| Name and place | What is the run called, and is it a try-out or one to keep? | [Name, saving and computing](#name-saving-and-computing) |

### Step 3: write it down

Name what you decided in `settings(...)`. To see every setting at once, start from the
[template](#template-with-every-setting) and delete the lines you do not change.

A misspelled name or a value that cannot work stops here, with a message that says what is
possible.

### Step 4: check what you got

```python
explain(c=c)            # every value of the scenario; * marks those that differ from A1's
differences(c)          # only the values that differ
describe_models(c)      # the models, what each one is built from and what it learns
```

Look at the values you did *not* choose too: they are part of your scenario.

### Step 5: try it, then run it

Two test months and a few models take a minute at most and show whether everything works:

```python
quick = settings(c, RUN_LABEL="try-out", TEST_END="2022-08-31",
                 MODELS=["GARCH-NORMAL", "XGB-Standalone"])
run_experiment(quick, save=False)
```

Then the real one. With 16 models and four test years it takes six to seven minutes on a
10-core Mac, most of it for LSTM and the combiners:

```python
run = run_experiment(c)
```

`A2_main.ipynb` does these steps for several scenarios in a row.

## 3. Examples

**Another period.** Prices up to 31 December 2026, and a test period that starts in 2020. The end
of the test follows the end of the data.

```python
c = settings(A1, TICKER="BZ=F", RUN_LABEL="from-2020",
             FULL_DATA_END="2027-01-01", TRAIN_END="2019-12-31", TEST_START="2020-01-01")
```

**Another measure of the true variance**, for scoring, for XGB and LSTM, and for Realized GARCH:

```python
c = settings(A1, TICKER="BZ=F", RUN_LABEL="rogers-satchell",
             VARIANCE_PROXY="rogers_satchell_overnight",
             REALIZED_GARCH_SPECS=["rogers_satchell_overnight"])
```

**The same information for all models.** XGB and LSTM learn from daily returns only, as GARCH
does, and are scored as before:

```python
c = settings(A1, TICKER="NG=F", RUN_LABEL="ml-on-returns", ML_TARGET_PROXY="squared")
```

**Only recent data**, and estimation every week instead of every two weeks:

```python
c = settings(A1, TICKER="NG=F", RUN_LABEL="sliding750-weekly",
             WINDOW_TYPE="sliding", WINDOW_SIZE=750, REFIT_EVERY=5)
```

**Other GARCH models.** Three models, all with GED errors. The average and the combiners use
these three as well:

```python
c = settings(A1, TICKER="BZ=F", RUN_LABEL="ged",
             GARCH_SPECS=[("GARCH", "ged"), ("GJR-GARCH", "ged"), ("EGARCH", "ged")],
             DM_BENCHMARK="GARCH-GED")
```

**Hybrids with one GARCH model** instead of the combiners: one XGB and one LSTM hybrid for each
GARCH model in the list.

```python
c = settings(A1, TICKER="BZ=F", RUN_LABEL="single-hybrids", COMBINER_MODELS=[],
             XGB_HYBRID_SPECS=[("GARCH", "normal", "features"), ("EGARCH", "t", "features")])
```

**Several scenarios at once**, here two markets with three window lengths:

```python
SETUPS = [settings(A1, TICKER=ticker, RUN_LABEL=f"sliding{days}",
                   WINDOW_TYPE="sliding", WINDOW_SIZE=days)
          for ticker in ("BZ=F", "NG=F") for days in (500, 750, 1000)]
describe_models(*SETUPS)
```

## 4. XGB and LSTM: searched or fixed hyperparameters

Hyperparameters, such as the depth of the trees or the size of the network, can be set in two
ways. `..._TUNE` decides which:

| | `..._TUNE` | What you specify |
|---|---|---|
| **Optuna searches** them | `"first"`: once; `"always"`: at every re-estimation | the ranges in `..._SEARCH_SPACE`, and the number of tries in `..._N_TRIALS` |
| **You fix** them | `"never"` | the values: for XGB in `..._PARAMS`; for LSTM in `..._HIDDEN_SIZE`, `..._NUM_LAYERS`, `..._DROPOUT`, `..._LR`, `..._BATCH_SIZE` |

A search tries its combinations on the first 80% of the training days and keeps the one that
forecasts the last 20% best. It never sees the test period.

The start of a name says which models a setting is for:

| Settings | Models | If you do not set them |
|---|---|---|
| `XGB_STANDALONE_...` | XGB-Standalone | as in A1 |
| `XGB_HYBRID_...` | XGB-COMB and the XGB hybrids | the value of `XGB_STANDALONE_...` |
| `LSTM_STANDALONE_...` | LSTM-Standalone | as in A1 |
| `LSTM_HYBRID_...` | LSTM-COMB and the LSTM hybrids | the value of `LSTM_STANDALONE_...` |

So what you set for a standalone model also holds for its combiner and hybrids. Set the
`..._HYBRID_...` one only where they should differ.

**A search in your own ranges.** A search space is the whole list of what is searched. To change
one range and keep the others, take over A1's list first, as here:

```python
c = settings(A1, TICKER="BZ=F", RUN_LABEL="smaller-models",
             XGB_STANDALONE_SEARCH_SPACE={**A1["XGB_STANDALONE_SEARCH_SPACE"], "max_depth": (2, 4)},
             LSTM_STANDALONE_SEARCH_SPACE={**A1["LSTM_STANDALONE_SEARCH_SPACE"], "hidden_size": [8, 16]},
             LSTM_STANDALONE_N_TRIALS=40)
```

XGB's ranges, and `dropout` and `lr` of LSTM, are (lowest, highest). `hidden_size`, `num_layers`
and `batch_size` are lists of the values to try.

**Some searched, the others fixed.** What is not in the search space keeps its fixed value:

```python
c = settings(A1, TICKER="BZ=F", RUN_LABEL="fixed-architecture",
             XGB_STANDALONE_SEARCH_SPACE={"n_estimators": (50, 300), "learning_rate": (0.01, 0.1)},
             XGB_STANDALONE_PARAMS={"max_depth": 3},
             LSTM_STANDALONE_SEARCH_SPACE={"lr": (0.0001, 0.01), "dropout": (0.0, 0.4)},
             LSTM_STANDALONE_HIDDEN_SIZE=64, LSTM_STANDALONE_NUM_LAYERS=2)
```

**Everything fixed**, without Optuna:

```python
c = settings(A1, TICKER="BZ=F", RUN_LABEL="no-search",
             XGB_STANDALONE_TUNE="never",
             XGB_STANDALONE_PARAMS={"n_estimators": 300, "max_depth": 3},
             LSTM_STANDALONE_TUNE="never",
             LSTM_STANDALONE_HIDDEN_SIZE=64, LSTM_STANDALONE_NUM_LAYERS=1,
             LSTM_STANDALONE_DROPOUT=0.1, LSTM_STANDALONE_LR=0.001, LSTM_STANDALONE_BATCH_SIZE=64)
```

**Something else for the combiners and hybrids.** LSTM-COMB also gets the GARCH forecasts as
inputs, so here it may try larger networks than LSTM-Standalone, and more combinations:

```python
c = settings(A1, TICKER="BZ=F", RUN_LABEL="larger-combiner",
             LSTM_HYBRID_SEARCH_SPACE={**A1["LSTM_HYBRID_SEARCH_SPACE"], "hidden_size": [32, 64, 128]},
             LSTM_HYBRID_N_TRIALS=40)
```

The [template](#template-with-every-setting) has a complete block for a search in the standard ranges,
a search in your own, and no search.

What you leave out of `XGB_STANDALONE_PARAMS` keeps the package's value; the
[reference](#xgb_standalone_search_space) lists them. Before a run, `describe_models(c)` shows what is
searched and what is fixed. After it, `run.table("hyperparameters")` shows the values every model
was estimated with.

## 5. Your own starting point

Decisions that hold for a whole article belong in one place, and its scenarios start from there:

```python
ARTICLE = settings(A1, FULL_DATA_END="2027-01-01", VARIANCE_PROXY="rogers_satchell_overnight",
                   EXPORT_ROOT="experiments/my_article/results")

main = settings(ARTICLE, TICKER="NG=F", RUN_LABEL="main")
robust = settings(ARTICLE, TICKER="NG=F", RUN_LABEL="roll-drop", ROLL_HANDLING="drop")

differences(robust, start=main)      # what the robustness run changes
```

If several notebooks need it, put it at the end of `volatility_pipeline/experiment/settings.py`,
read-only like `A1`, so that no notebook can change it by accident:

```python
from types import MappingProxyType

ARTICLE = MappingProxyType(settings(A1, FULL_DATA_END="2027-01-01"))
```

Once an article is submitted, leave its starting point as it is.

## 6. Repeating a run exactly

The same settings give identical forecasts, tests and tables each time. One setting,
`RANDOM_SEED`, decides everything that is random: the searches, XGB, LSTM, and the bootstraps
and simulations in the tests. The number of models computed at the same time does not matter.

To see how much of a result is luck, run the same scenario with other seeds. The GARCH models
have no randomness, so only XGB, LSTM and the p-values of the simulated tests change:

```python
SETUPS = [settings(A1, TICKER="NG=F", RUN_LABEL=f"seed{n}", RANDOM_SEED=n) for n in (1, 2, 3)]
```

Identical numbers also need the same prices, package versions and kind of computer. So keep
`DATA_SNAPSHOT="auto"` and `LSTM_DEVICE="cpu"`. Every run saves its package versions and the
fingerprint of its price file.

## 7. Easy to get wrong

- **Some settings follow others.** `ML_N_LAGS=20` also gives LSTM 20 days, and a shorter
  `GARCH_SPECS` also changes the combiners and GARCH-EW. To prevent it, set the following one
  yourself. The reference says "the value of ..." where this happens.
- **Realized GARCH does not follow.** A new `VARIANCE_PROXY` changes the scoring and what XGB and
  LSTM learn, but Realized GARCH keeps the measure in `REALIZED_GARCH_SPECS`.
- **`FULL_DATA_END` is the day after the last one.** And do not run on the day the data end: the
  last prices may not be final yet.
- **No gap between training and test.** Trading days between `TRAIN_END` and `TEST_START` are not
  used at all.
- **A hyperparameter is either searched or fixed.** Setting `LSTM_STANDALONE_HIDDEN_SIZE` while
  the search chooses it is an error: switch the search off, or take it out of the search space.
- **Combiners and hybrids follow the standalone models.** `XGB_STANDALONE_TUNE="never"` also
  ends the search for XGB-COMB. Add `XGB_HYBRID_TUNE="first"` to keep it.
- **A1's notebook has older names.** `XGB_TUNE` in `A1_main.ipynb` and in saved runs of article A1
  is `XGB_STANDALONE_TUNE` here, and `HYBRID_TUNE` is `XGB_HYBRID_TUNE`. An old name is an error
  that says the new one.
- **Losses are not always comparable.** Two runs can be compared directly only with the same
  market, test days, `VARIANCE_PROXY` and `ROLL_HANDLING`.
- **Choose the main scenario before you see results.** If you pick the best of many, its
  advantage is partly luck. Report the others as robustness checks.

## 8. What no setting can change

| You want | What it takes |
|---|---|
| another market | its contract-roll rule in `ROLL_RULES`, `volatility_pipeline/data/rolls.py` |
| forecasts for more than one day ahead | an extension of `volatility_pipeline/evaluation/rolling_forecast.py` |
| another measure of variance | a function and a line in `PROXY_REGISTRY`, `volatility_pipeline/evaluation/proxies.py`. It must give the variance of one day; Yang-Zhang averages over several, so it is not an option |
| another model | see "Changing which models exist" in `experiments/README.md` |
| a search over another hyperparameter | a line in `XGB_HYPERPARAMETERS`, `volatility_pipeline/models/xgb_models.py`, or `LSTM_HYPERPARAMETERS`, `volatility_pipeline/models/lstm_models.py` |

## 9. Keeping this manual up to date

The sections above are written by hand. The reference below is made from
`volatility_pipeline/experiment/reference.py`, so change a description there and then run:

```python
from volatility_pipeline.experiment import update_manual

update_manual()
```

The tests fail if a setting or an option has no description, if the reference is out of date, or
if an example above does not work any more.

# Reference

Each description starts with what the setting decides. "If you leave it out" is the value you get
when you start from `A1` and do not name the setting.

<!-- reference:start (written by update_manual, from volatility_pipeline/experiment/reference.py) -->

| Topic | Settings |
|---|---|
| [Market and period](#market-and-period) | [`TICKER`](#ticker), [`FULL_DATA_START`](#full_data_start), [`FULL_DATA_END`](#full_data_end), [`TRAIN_END`](#train_end), [`TEST_START`](#test_start), [`TEST_END`](#test_end), [`DATA_SNAPSHOT`](#data_snapshot), [`DATA_SNAPSHOT_DIR`](#data_snapshot_dir) |
| [The variance to forecast](#the-variance-to-forecast) | [`VARIANCE_PROXY`](#variance_proxy), [`ML_TARGET_PROXY`](#ml_target_proxy), [`ROLL_HANDLING`](#roll_handling), [`PROXY_FLOOR_Q`](#proxy_floor_q), [`ML_TARGET_FLOOR_Q`](#ml_target_floor_q), [`REALGARCH_FLOOR_Q`](#realgarch_floor_q) |
| [Rolling evaluation](#rolling-evaluation) | [`N_AHEAD`](#n_ahead), [`REFIT_EVERY`](#refit_every), [`WINDOW_TYPE`](#window_type), [`WINDOW_SIZE`](#window_size) |
| [Models](#models) | [`MODELS`](#models), [`GARCH_SPECS`](#garch_specs), [`ASYM_ORDER`](#asym_order), [`REALIZED_GARCH_SPECS`](#realized_garch_specs), [`GARCH_EW`](#garch_ew), [`COMBINER_MODELS`](#combiner_models), [`COMBINER_GARCH_SPECS`](#combiner_garch_specs), [`XGB_HYBRID_SPECS`](#xgb_hybrid_specs), [`LSTM_HYBRID_SPECS`](#lstm_hybrid_specs) |
| [Machine learning: all models](#machine-learning-all-models) | [`ML_N_LAGS`](#ml_n_lags), [`LSTM_DEVICE`](#lstm_device) |
| [Machine learning: XGB-Standalone](#machine-learning-xgb-standalone) | [`XGB_STANDALONE_N_LAGS`](#xgb_standalone_n_lags), [`XGB_STANDALONE_USE_RETURNS`](#xgb_standalone_use_returns), [`XGB_STANDALONE_TUNE`](#xgb_standalone_tune), [`XGB_STANDALONE_N_TRIALS`](#xgb_standalone_n_trials), [`XGB_STANDALONE_OPTUNA_JOBS`](#xgb_standalone_optuna_jobs), [`XGB_STANDALONE_SEARCH_SPACE`](#xgb_standalone_search_space), [`XGB_STANDALONE_PARAMS`](#xgb_standalone_params) |
| [Machine learning: XGB-COMB and XGB hybrids](#machine-learning-xgb-comb-and-xgb-hybrids) | [`XGB_HYBRID_N_LAGS`](#xgb_hybrid_n_lags), [`XGB_HYBRID_USE_RETURNS`](#xgb_hybrid_use_returns), [`XGB_HYBRID_TUNE`](#xgb_hybrid_tune), [`XGB_HYBRID_N_TRIALS`](#xgb_hybrid_n_trials), [`XGB_HYBRID_OPTUNA_JOBS`](#xgb_hybrid_optuna_jobs), [`XGB_HYBRID_SEARCH_SPACE`](#xgb_hybrid_search_space), [`XGB_HYBRID_PARAMS`](#xgb_hybrid_params) |
| [Machine learning: LSTM-Standalone](#machine-learning-lstm-standalone) | [`LSTM_STANDALONE_LOOKBACK`](#lstm_standalone_lookback), [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune), [`LSTM_STANDALONE_N_TRIALS`](#lstm_standalone_n_trials), [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space), [`LSTM_STANDALONE_HIDDEN_SIZE`](#lstm_standalone_hidden_size), [`LSTM_STANDALONE_NUM_LAYERS`](#lstm_standalone_num_layers), [`LSTM_STANDALONE_DROPOUT`](#lstm_standalone_dropout), [`LSTM_STANDALONE_LR`](#lstm_standalone_lr), [`LSTM_STANDALONE_BATCH_SIZE`](#lstm_standalone_batch_size), [`LSTM_STANDALONE_MAX_EPOCHS`](#lstm_standalone_max_epochs), [`LSTM_STANDALONE_PATIENCE`](#lstm_standalone_patience), [`LSTM_STANDALONE_VAL_FRACTION`](#lstm_standalone_val_fraction), [`LSTM_STANDALONE_WINSOR_LIMITS`](#lstm_standalone_winsor_limits), [`LSTM_STANDALONE_RETRANSFORM`](#lstm_standalone_retransform) |
| [Machine learning: LSTM-COMB and LSTM hybrids](#machine-learning-lstm-comb-and-lstm-hybrids) | [`LSTM_HYBRID_LOOKBACK`](#lstm_hybrid_lookback), [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune), [`LSTM_HYBRID_N_TRIALS`](#lstm_hybrid_n_trials), [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space), [`LSTM_HYBRID_HIDDEN_SIZE`](#lstm_hybrid_hidden_size), [`LSTM_HYBRID_NUM_LAYERS`](#lstm_hybrid_num_layers), [`LSTM_HYBRID_DROPOUT`](#lstm_hybrid_dropout), [`LSTM_HYBRID_LR`](#lstm_hybrid_lr), [`LSTM_HYBRID_BATCH_SIZE`](#lstm_hybrid_batch_size), [`LSTM_HYBRID_MAX_EPOCHS`](#lstm_hybrid_max_epochs), [`LSTM_HYBRID_PATIENCE`](#lstm_hybrid_patience), [`LSTM_HYBRID_VAL_FRACTION`](#lstm_hybrid_val_fraction), [`LSTM_HYBRID_WINSOR_LIMITS`](#lstm_hybrid_winsor_limits), [`LSTM_HYBRID_RETRANSFORM`](#lstm_hybrid_retransform) |
| [Tests and tables](#tests-and-tables) | [`TEST_LOSS`](#test_loss), [`REPORT_METRICS`](#report_metrics), [`DM_BENCHMARK`](#dm_benchmark), [`DM_ALPHA`](#dm_alpha), [`MCS_ALPHA`](#mcs_alpha), [`MCS_BLOCK_SIZE`](#mcs_block_size), [`N_BOOT`](#n_boot), [`RANDOM_SEED`](#random_seed) |
| [Name, saving and computing](#name-saving-and-computing) | [`RUN_LABEL`](#run_label), [`RUN_PURPOSE`](#run_purpose), [`EXPORT_ROOT`](#export_root), [`PARALLEL_JOBS`](#parallel_jobs) |

## Market and period

### TICKER

**The market, by its Yahoo Finance name.** Another market needs its contract-roll rule first (`ROLL_RULES` in `volatility_pipeline/data/rolls.py`). Without a rule it runs only with `ROLL_HANDLING="none"`.

- If you leave it out: `None`
- Or: another Yahoo ticker
- `None`: Not chosen yet; a run needs it.
- See also: [`ROLL_HANDLING`](#roll_handling)

| Options | Meaning |
|---|---|
| `"NG=F"` | Henry Hub natural gas. |
| `"BZ=F"` | Brent crude oil. |

### FULL_DATA_START

**The first day of the price data, and of the training period.**

- If you leave it out: `"2010-01-01"`
- Value: a date written as `"2026-06-30"`

### FULL_DATA_END

**The day after the last day of the price data.** This day itself is not included: for prices up to 31 December 2026 write `"2027-01-01"`. Each pair of start and end dates has its own price file, so new dates never change the data of earlier runs.

- If you leave it out: `"2026-06-30"`
- Also changes, unless set themselves: [`TEST_END`](#test_end)
- Value: a date written as `"2026-06-30"`
- See also: [`TEST_END`](#test_end), [`DATA_SNAPSHOT`](#data_snapshot)

### TRAIN_END

**The last day of the first training period.** The models are estimated on the days up to here before the first forecast. The proxy floor is measured on these days too.

- If you leave it out: `"2022-06-30"`
- Value: a date written as `"2026-06-30"`
- See also: [`TEST_START`](#test_start), [`WINDOW_TYPE`](#window_type)

### TEST_START

**The first day that is forecast and scored.** Use the day after `TRAIN_END`: trading days between the two are not used at all.

- If you leave it out: `"2022-07-01"`
- Value: a date written as `"2026-06-30"`

### TEST_END

**The last day that is forecast and scored.** An early date, two months after `TEST_START` for instance, makes a quick try-out. The test period needs at least 20 trading days.

- If you leave it out: the value of [`FULL_DATA_END`](#full_data_end)
- Value: a date written as `"2026-06-30"`
- See also: [`TEST_START`](#test_start)

### DATA_SNAPSHOT

**Whether prices come from the saved file or from Yahoo.** A saved file keeps runs repeatable, because Yahoo sometimes corrects old prices.

- If you leave it out: `"auto"`
- See also: [`DATA_SNAPSHOT_DIR`](#data_snapshot_dir)

| Options | Meaning |
|---|---|
| `"auto"` | Use the saved file; download and save it if there is none. |
| `"refresh"` | Download again and replace the saved file. Not for the dates of a finished article: its runs could no longer be repeated exactly. |
| `"off"` | Always download, and save nothing. |

### DATA_SNAPSHOT_DIR

**The folder of the saved price files.**

- If you leave it out: `None`
- Value: a folder
- `None`: The folder data/ of the repository.

## The variance to forecast

### VARIANCE_PROXY

**The measure of each day's variance that all models are scored on.** The true variance cannot be observed, so a proxy stands in for it. GARCH models forecast the variance of the whole day, so a whole-day proxy is the fair one; a session-only proxy makes their forecasts look too high. XGB and LSTM also learn to forecast this proxy, unless `ML_TARGET_PROXY` says otherwise. Losses of runs with different proxies cannot be compared.

- If you leave it out: `"garman_klass_overnight"`
- See also: [`ML_TARGET_PROXY`](#ml_target_proxy), [`REALIZED_GARCH_SPECS`](#realized_garch_specs), [`PROXY_FLOOR_Q`](#proxy_floor_q)

| Options | Meaning |
|---|---|
| `"garman_klass"` | Trading session only: Garman-Klass, without the overnight move. |
| `"parkinson"` | Trading session only: from the high and the low. The simplest one; a steady rise or fall inflates it the most. |
| `"rogers_satchell"` | Trading session only: open, high, low, close; not inflated by a steady rise or fall. |
| `"garman_klass_overnight"` | Whole day: Garman-Klass (open, high, low, close) plus the squared overnight return. |
| `"rogers_satchell_overnight"` | Whole day: Rogers-Satchell plus the squared overnight return. Unlike garman_klass_overnight, not inflated by a steady rise or fall during the day. |
| `"squared"` | Whole day: the squared daily return. Right on average but very noisy, so tests find fewer differences between models. |

### ML_TARGET_PROXY

**The measure of variance that XGB and LSTM learn to forecast.** Scoring stays on `VARIANCE_PROXY`. This separates the model from its information: trained on `"squared"`, XGB and LSTM learn from daily returns only, as GARCH does. GARCH and Realized GARCH are not affected.

- If you leave it out: `None`
- `None`: The same as `VARIANCE_PROXY`.
- See also: [`VARIANCE_PROXY`](#variance_proxy)
- Options: the same as for [`VARIANCE_PROXY`](#variance_proxy)

### ROLL_HANDLING

**What happens on days when the price series switches to the next contract.** On such a day the price jumps without a real market move.

- If you leave it out: `"adjust"`
- See also: [`TICKER`](#ticker)

| Options | Meaning |
|---|---|
| `"adjust"` | Keep the day, without the jump: its return is from open to close, and the overnight part of a proxy is 0. |
| `"drop"` | Remove the day everywhere: estimation, inputs and scoring. |
| `"none"` | Leave the jump in the data. |

### PROXY_FLOOR_Q

**The floor for very small proxy values.** Values below this quantile are raised to it; 0.01 is the lowest 1% of the positive training values. Days with almost no variance would otherwise dominate models that learn its logarithm.

- If you leave it out: `0.01`
- Also changes, unless set themselves: [`ML_TARGET_FLOOR_Q`](#ml_target_floor_q), [`REALGARCH_FLOOR_Q`](#realgarch_floor_q)
- Value: a number between 0 and 1
- `None`: No floor.
- See also: [`ML_TARGET_FLOOR_Q`](#ml_target_floor_q), [`REALGARCH_FLOOR_Q`](#realgarch_floor_q)

### ML_TARGET_FLOOR_Q

**A second floor, only for what XGB and LSTM learn to forecast.** 0 means none. It becomes 0.01 by itself when `PROXY_FLOOR_Q` is None, so there is always exactly one floor.

- If you leave it out: `0.0`, or `0.01` when [`PROXY_FLOOR_Q`](#proxy_floor_q) is `None`
- Value: a number from 0 to below 1

### REALGARCH_FLOOR_Q

**A second floor, only for the measure in Realized GARCH.** 0 means none. It becomes 0.001 by itself when `PROXY_FLOOR_Q` is None.

- If you leave it out: `0.0`, or `0.001` when [`PROXY_FLOOR_Q`](#proxy_floor_q) is `None`
- Value: a number from 0 to below 1

## Rolling evaluation

### N_AHEAD

**How many days ahead the forecasts are.** Longer horizons are not implemented yet.

- If you leave it out: `1`

| Options | Meaning |
|---|---|
| `1` | The next trading day. |

### REFIT_EVERY

**After how many test days the models are estimated again.** In between, the parameters stay and only the newest returns are added. Most of the computing time is re-estimation: 1 can take up to ten times as long as 10.

- If you leave it out: `10`
- Value: a whole number from 1
- See also: [`WINDOW_TYPE`](#window_type)

### WINDOW_TYPE

**Which past days a re-estimation uses.**

- If you leave it out: `"expanding"`
- See also: [`WINDOW_SIZE`](#window_size), [`REFIT_EVERY`](#refit_every)

| Options | Meaning |
|---|---|
| `"expanding"` | All days from `FULL_DATA_START` on; the sample grows. |
| `"sliding"` | Only the last `WINDOW_SIZE` days; old days drop out. |

### WINDOW_SIZE

**The length of the sliding window in trading days.** 250 is about a year. It cannot be longer than the first training period. Short windows react faster to new market conditions, but leave little data for XGB, LSTM and FIGARCH.

- If you leave it out: `None`
- Value: a whole number from 1
- `None`: As many days as the first training period has.
- Has an effect only with [`WINDOW_TYPE`](#window_type) = `"sliding"`

## Models

### MODELS

**Which of the scenario's models are run.** The settings below define the models; this one picks from them by name, for instance for a quick try-out. `model_names(c)` lists the names.

- If you leave it out: `None`
- Value: a list of names
- `None`: All of them.
- See also: [`GARCH_SPECS`](#garch_specs), [`DM_BENCHMARK`](#dm_benchmark)

### GARCH_SPECS

**The GARCH models, each as (family, errors).** GARCH-EW, XGB-COMB and LSTM-COMB use the same list, unless `COMBINER_GARCH_SPECS` is set. An empty list, [], runs none.

- If you leave it out: `[("GARCH", "normal"), ("GARCH", "t"), ("GJR-GARCH", "normal"), ("GJR-GARCH", "t"), ("EGARCH", "normal"), ("EGARCH", "t"), ("APARCH", "normal"), ("APARCH", "t"), ("FIGARCH", "normal"), ("FIGARCH", "t")]`
- Also changes, unless set themselves: [`COMBINER_GARCH_SPECS`](#combiner_garch_specs)
- Example: `[("GARCH", "normal")]`
- See also: [`COMBINER_GARCH_SPECS`](#combiner_garch_specs), [`ASYM_ORDER`](#asym_order)

| Family | Meaning |
|---|---|
| `"GARCH"` | The basic model: a gain and a loss of the same size have the same effect. |
| `"GJR-GARCH"` | A loss can have a different effect than a gain. |
| `"EGARCH"` | Models the logarithm of the variance; gains and losses can differ (`ASYM_ORDER`). |
| `"APARCH"` | Also estimates the power of the volatility; gains and losses can differ (`ASYM_ORDER`). |
| `"FIGARCH"` | Long memory: the effect of a shock fades very slowly. The slowest to estimate. |

| Errors | Meaning |
|---|---|
| `"normal"` | Normal errors. |
| `"t"` | Student-t errors: large moves are more likely. |
| `"ged"` | Generalized error distribution: another way to allow larger moves. |

### ASYM_ORDER

**Whether gains and losses can have different effects in EGARCH and APARCH.** The other families are not affected.

- If you leave it out: `1`
- See also: [`GARCH_SPECS`](#garch_specs)

| Options | Meaning |
|---|---|
| `1` | Yes, as in the literature. |
| `0` | No: the symmetric versions. |

### REALIZED_GARCH_SPECS

**The Realized GARCH models, one for each measure of variance in the list.** Realized GARCH also learns from a measure built from the day's prices, not only from returns. An empty list runs none.

- If you leave it out: `["garman_klass_overnight"]`
- See also: [`VARIANCE_PROXY`](#variance_proxy)
- A list of these: the same as for [`VARIANCE_PROXY`](#variance_proxy)

### GARCH_EW

**Whether GARCH-EW is reported: the plain average of the GARCH forecasts.** The simple benchmark for the combiners. It needs at least two GARCH models.

- If you leave it out: `True`
- See also: [`COMBINER_GARCH_SPECS`](#combiner_garch_specs)

| Options | Meaning |
|---|---|
| `True` | Yes. |
| `False` | No. |

### COMBINER_MODELS

**The combiners: one XGB or LSTM that gets the forecasts of all GARCH models.** XGB-COMB uses the HYBRID_ settings, LSTM-COMB the LSTM_ settings. An empty list runs none.

- If you leave it out: `["xgb", "lstm"]`
- See also: [`COMBINER_GARCH_SPECS`](#combiner_garch_specs), [`XGB_HYBRID_SPECS`](#xgb_hybrid_specs)

| A list of these | Meaning |
|---|---|
| `"xgb"` | XGB-COMB. |
| `"lstm"` | LSTM-COMB. |

### COMBINER_GARCH_SPECS

**The GARCH models that go into the combiners and into GARCH-EW.** Set it to use fewer of them there than are reported on their own.

- If you leave it out: the value of [`GARCH_SPECS`](#garch_specs)
- Example: `[("GARCH", "normal")]`
- See also: [`GARCH_SPECS`](#garch_specs), [`COMBINER_MODELS`](#combiner_models), [`GARCH_EW`](#garch_ew)
- Family: the same as for [`GARCH_SPECS`](#garch_specs)
- Errors: the same as for [`GARCH_SPECS`](#garch_specs)

### XGB_HYBRID_SPECS

**Hybrids of XGB and one GARCH model, each as (family, errors, mode).** Unlike the combiners, each one uses a single GARCH model. An empty list runs none.

- If you leave it out: `[]`
- Also changes, unless set themselves: [`LSTM_HYBRID_SPECS`](#lstm_hybrid_specs)
- Example: `[("GARCH", "normal", "features")]`
- See also: [`LSTM_HYBRID_SPECS`](#lstm_hybrid_specs), [`COMBINER_MODELS`](#combiner_models), [`XGB_HYBRID_TUNE`](#xgb_hybrid_tune)
- Family: the same as for [`GARCH_SPECS`](#garch_specs)
- Errors: the same as for [`GARCH_SPECS`](#garch_specs)

| Mode | Meaning |
|---|---|
| `"features"` | XGB or LSTM forecasts the variance, with the GARCH forecast as one more input. |
| `"residual"` | XGB or LSTM forecasts the error of the GARCH model, which is added to its forecast. |

### LSTM_HYBRID_SPECS

**Hybrids of LSTM and one GARCH model, each as (family, errors, mode).** With only `XGB_HYBRID_SPECS` set, every XGB hybrid also gets its LSTM version. Write `LSTM_HYBRID_SPECS=[]` to have the XGB ones alone.

- If you leave it out: the value of [`XGB_HYBRID_SPECS`](#xgb_hybrid_specs)
- Example: `[("GARCH", "normal", "features")]`
- See also: [`XGB_HYBRID_SPECS`](#xgb_hybrid_specs)
- Family: the same as for [`GARCH_SPECS`](#garch_specs)
- Errors: the same as for [`GARCH_SPECS`](#garch_specs)

| Mode | Meaning |
|---|---|
| `"features"` | XGB or LSTM forecasts the variance, with the GARCH forecast as one more input. |
| `"residual"` | XGB or LSTM forecasts the error of the GARCH model, which is added to its forecast. |

## Machine learning: all models

### ML_N_LAGS

**How many past days XGB, LSTM, the hybrids and the combiners see.** For each of these days they get the return and the squared return. It is never tuned, so that XGB and LSTM are compared on the same information.

- If you leave it out: `10`
- Also changes, unless set themselves: [`XGB_STANDALONE_N_LAGS`](#xgb_standalone_n_lags), [`XGB_HYBRID_N_LAGS`](#xgb_hybrid_n_lags), [`LSTM_STANDALONE_LOOKBACK`](#lstm_standalone_lookback), [`LSTM_HYBRID_LOOKBACK`](#lstm_hybrid_lookback)
- Value: a whole number from 1

### LSTM_DEVICE

**Where the networks of all LSTM models are computed.** The device changes the numbers slightly, so use one for all runs you compare.

- If you leave it out: `"cpu"`
- `None`: A graphics unit if there is one, otherwise the processor: another computer can give other numbers.

| Options | Meaning |
|---|---|
| `"cpu"` | The processor. A repeated run gives identical numbers. |
| `"mps"` | The graphics unit of a Mac. Identical repetition is not guaranteed. |
| `"cuda"` | An NVIDIA graphics card. Identical repetition is not guaranteed. |

## Machine learning: XGB-Standalone

### XGB_STANDALONE_N_LAGS

**The number of past days that go into XGB-Standalone.** Set it only to give these models other information than the rest.

- If you leave it out: the value of [`ML_N_LAGS`](#ml_n_lags)
- Also changes, unless set themselves: [`XGB_HYBRID_N_LAGS`](#xgb_hybrid_n_lags)
- Value: a whole number from 1

### XGB_STANDALONE_USE_RETURNS

**Whether the returns go into XGB-Standalone next to the squared returns.** Without them the model cannot tell a gain from a loss.

- If you leave it out: `True`
- Also changes, unless set themselves: [`XGB_HYBRID_USE_RETURNS`](#xgb_hybrid_use_returns)

| Options | Meaning |
|---|---|
| `True` | Yes. |
| `False` | No. |

### XGB_STANDALONE_TUNE

**When the hyperparameters of XGB-Standalone are searched.** Use the same for XGB and LSTM; otherwise the comparison favours the one that is tuned more.

- If you leave it out: `"first"`
- Also changes, unless set themselves: [`XGB_HYBRID_TUNE`](#xgb_hybrid_tune)
- See also: [`XGB_STANDALONE_SEARCH_SPACE`](#xgb_standalone_search_space), [`XGB_STANDALONE_N_TRIALS`](#xgb_standalone_n_trials), [`XGB_STANDALONE_PARAMS`](#xgb_standalone_params), [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune)

| Options | Meaning |
|---|---|
| `"never"` | No search: the values you fix are used. |
| `"first"` | One search at the first estimation; its result is kept for the whole test period. |
| `"always"` | A new search at every re-estimation. Very slow, hours for an LSTM. |

### XGB_STANDALONE_N_TRIALS

**How many combinations a search for XGB-Standalone tries.** Not used with `XGB_STANDALONE_TUNE="never"`.

- If you leave it out: `50`
- Also changes, unless set themselves: [`XGB_HYBRID_N_TRIALS`](#xgb_hybrid_n_trials)
- Value: a whole number from 1
- See also: [`XGB_STANDALONE_SEARCH_SPACE`](#xgb_standalone_search_space)

### XGB_STANDALONE_OPTUNA_JOBS

**How many combinations of a search for XGB-Standalone are tried at the same time.** The models already run side by side, see `PARALLEL_JOBS`.

- If you leave it out: `1`
- Also changes, unless set themselves: [`XGB_HYBRID_OPTUNA_JOBS`](#xgb_hybrid_optuna_jobs)

| Options | Meaning |
|---|---|
| `1` | One after another. With more, the order in which they finish would change the result from run to run. |

### XGB_STANDALONE_SEARCH_SPACE

**Which hyperparameters of XGB-Standalone are searched, and between which values.** This is the whole list: a hyperparameter that is not in it is not searched and keeps its value from `XGB_STANDALONE_PARAMS`. To change one range and keep the rest, write `{**A1["XGB_STANDALONE_SEARCH_SPACE"], "max_depth": (2, 4)}`. Not used with `XGB_STANDALONE_TUNE="never"`.

- If you leave it out: `{"n_estimators": (50, 500), "max_depth": (2, 7), "learning_rate": (0.01, 0.3), "subsample": (0.5, 1.0), "colsample_bytree": (0.5, 1.0), "min_child_weight": (1, 20), "reg_alpha": (0.0001, 10.0), "reg_lambda": (0.0001, 10.0)}`
- Also changes, unless set themselves: [`XGB_HYBRID_SEARCH_SPACE`](#xgb_hybrid_search_space)
- Value: a dict with the lowest and the highest value to try, e.g. `{"max_depth": (2, 4)}`
- See also: [`XGB_STANDALONE_TUNE`](#xgb_standalone_tune), [`XGB_STANDALONE_PARAMS`](#xgb_standalone_params)

| Hyperparameter | Meaning |
|---|---|
| `n_estimators` | How many trees are built, each correcting the ones before. Possible: a whole number from 1. If you set nothing: 50 to 500 in a search, 200 without. |
| `max_depth` | How many splits deep a tree can go. Deeper finds finer patterns, and overfits sooner. Possible: a whole number from 1. If you set nothing: 2 to 7 in a search, 4 without. |
| `learning_rate` | How much each tree corrects. Smaller is more careful and needs more trees. Possible: above 0, at most 1. If you set nothing: 0.01 to 0.3 in a search, 0.05 without. |
| `subsample` | The share of the training days each tree sees. Possible: above 0, at most 1. If you set nothing: 0.5 to 1.0 in a search, 0.8 without. |
| `colsample_bytree` | The share of the inputs each tree sees. Possible: above 0, at most 1. If you set nothing: 0.5 to 1.0 in a search, 0.8 without. |
| `min_child_weight` | The fewest training days behind a value a tree can give. Higher overfits less. Possible: a whole number from 0. If you set nothing: 1 to 20 in a search, 5 without. |
| `reg_alpha` | L1 penalty: sets small corrections to zero. Possible: a number from 0. If you set nothing: 0.0001 to 10.0 in a search, 0.1 without. |
| `reg_lambda` | L2 penalty: makes all corrections smaller. Possible: a number from 0. If you set nothing: 0.0001 to 10.0 in a search, 1.0 without. |

### XGB_STANDALONE_PARAMS

**The values of hyperparameters of XGB-Standalone that are not searched.** What you leave out keeps the package's value, see the table. Any other parameter of XGBoost's XGBRegressor is possible too.

- If you leave it out: `None`
- Also changes, unless set themselves: [`XGB_HYBRID_PARAMS`](#xgb_hybrid_params)
- Value: a dict with the values to use, e.g. `{"max_depth": 3, "n_estimators": 300}`
- `None`: The package's values for all of them.
- See also: [`XGB_STANDALONE_TUNE`](#xgb_standalone_tune), [`XGB_STANDALONE_SEARCH_SPACE`](#xgb_standalone_search_space)
- Hyperparameter: the same as for [`XGB_STANDALONE_SEARCH_SPACE`](#xgb_standalone_search_space)

## Machine learning: XGB-COMB and XGB hybrids

### XGB_HYBRID_N_LAGS

**The number of past days that go into XGB-COMB and the XGB hybrids.** Works as `XGB_STANDALONE_N_LAGS`.

- If you leave it out: the value of [`XGB_STANDALONE_N_LAGS`](#xgb_standalone_n_lags)
- Value: a whole number from 1

### XGB_HYBRID_USE_RETURNS

**Whether the returns go into XGB-COMB and the XGB hybrids next to the squared returns.** Works as `XGB_STANDALONE_USE_RETURNS`.

- If you leave it out: the value of [`XGB_STANDALONE_USE_RETURNS`](#xgb_standalone_use_returns)

| Options | Meaning |
|---|---|
| `True` | Yes. |
| `False` | No. |

### XGB_HYBRID_TUNE

**When the hyperparameters of XGB-COMB and the XGB hybrids are searched.** Works as `XGB_STANDALONE_TUNE`.

- If you leave it out: the value of [`XGB_STANDALONE_TUNE`](#xgb_standalone_tune)
- See also: [`XGB_HYBRID_SEARCH_SPACE`](#xgb_hybrid_search_space), [`XGB_HYBRID_N_TRIALS`](#xgb_hybrid_n_trials), [`XGB_HYBRID_PARAMS`](#xgb_hybrid_params), [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune)
- Options: the same as for [`XGB_STANDALONE_TUNE`](#xgb_standalone_tune)

### XGB_HYBRID_N_TRIALS

**How many combinations a search for XGB-COMB and the XGB hybrids tries.** Works as `XGB_STANDALONE_N_TRIALS`.

- If you leave it out: the value of [`XGB_STANDALONE_N_TRIALS`](#xgb_standalone_n_trials)
- Value: a whole number from 1
- See also: [`XGB_HYBRID_SEARCH_SPACE`](#xgb_hybrid_search_space)

### XGB_HYBRID_OPTUNA_JOBS

**How many combinations of a search for XGB-COMB and the XGB hybrids are tried at the same time.** Works as `XGB_STANDALONE_OPTUNA_JOBS`.

- If you leave it out: the value of [`XGB_STANDALONE_OPTUNA_JOBS`](#xgb_standalone_optuna_jobs)

| Options | Meaning |
|---|---|
| `1` | One after another. With more, the order in which they finish would change the result from run to run. |

### XGB_HYBRID_SEARCH_SPACE

**Which hyperparameters of XGB-COMB and the XGB hybrids are searched, and between which values.** Works as `XGB_STANDALONE_SEARCH_SPACE`.

- If you leave it out: the value of [`XGB_STANDALONE_SEARCH_SPACE`](#xgb_standalone_search_space)
- Value: a dict with the lowest and the highest value to try, e.g. `{"max_depth": (2, 4)}`
- See also: [`XGB_HYBRID_TUNE`](#xgb_hybrid_tune), [`XGB_HYBRID_PARAMS`](#xgb_hybrid_params)
- Hyperparameter: the same as for [`XGB_STANDALONE_SEARCH_SPACE`](#xgb_standalone_search_space)

### XGB_HYBRID_PARAMS

**The values of hyperparameters of XGB-COMB and the XGB hybrids that are not searched.** Works as `XGB_STANDALONE_PARAMS`.

- If you leave it out: the value of [`XGB_STANDALONE_PARAMS`](#xgb_standalone_params)
- Value: a dict with the values to use, e.g. `{"max_depth": 3, "n_estimators": 300}`
- `None`: The package's values for all of them.
- See also: [`XGB_HYBRID_TUNE`](#xgb_hybrid_tune), [`XGB_HYBRID_SEARCH_SPACE`](#xgb_hybrid_search_space)
- Hyperparameter: the same as for [`XGB_STANDALONE_SEARCH_SPACE`](#xgb_standalone_search_space)

## Machine learning: LSTM-Standalone

### LSTM_STANDALONE_LOOKBACK

**The number of past days that go into LSTM-Standalone.** Set it only to give these models other information than the rest.

- If you leave it out: the value of [`ML_N_LAGS`](#ml_n_lags)
- Also changes, unless set themselves: [`LSTM_HYBRID_LOOKBACK`](#lstm_hybrid_lookback)
- Value: a whole number from 1

### LSTM_STANDALONE_TUNE

**When the hyperparameters of LSTM-Standalone are searched.** Use the same for XGB and LSTM; otherwise the comparison favours the one that is tuned more.

- If you leave it out: `"first"`
- Also changes, unless set themselves: [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune)
- See also: [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space), [`LSTM_STANDALONE_N_TRIALS`](#lstm_standalone_n_trials), [`LSTM_STANDALONE_HIDDEN_SIZE`](#lstm_standalone_hidden_size), [`LSTM_STANDALONE_NUM_LAYERS`](#lstm_standalone_num_layers), [`LSTM_STANDALONE_DROPOUT`](#lstm_standalone_dropout), [`LSTM_STANDALONE_LR`](#lstm_standalone_lr), [`LSTM_STANDALONE_BATCH_SIZE`](#lstm_standalone_batch_size), [`XGB_STANDALONE_TUNE`](#xgb_standalone_tune)
- Options: the same as for [`XGB_STANDALONE_TUNE`](#xgb_standalone_tune)

### LSTM_STANDALONE_N_TRIALS

**How many combinations a search for LSTM-Standalone tries.** Every trial trains a whole network. Not used with `LSTM_STANDALONE_TUNE="never"`.

- If you leave it out: `20`
- Also changes, unless set themselves: [`LSTM_HYBRID_N_TRIALS`](#lstm_hybrid_n_trials)
- Value: a whole number from 1
- See also: [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space)

### LSTM_STANDALONE_SEARCH_SPACE

**Which hyperparameters of LSTM-Standalone are searched, and which values are tried.** This is the whole list: a hyperparameter that is not in it is not searched and keeps the value of its own setting. To change one entry and keep the rest, write `{**A1["LSTM_STANDALONE_SEARCH_SPACE"], "hidden_size": [8, 16]}`. Not used with `LSTM_STANDALONE_TUNE="never"`.

- If you leave it out: `{"hidden_size": [16, 32, 64], "num_layers": [1, 2], "dropout": (0.0, 0.4), "lr": (0.0001, 0.01), "batch_size": [32, 64, 128]}`
- Also changes, unless set themselves: [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space)
- Value: a dict with the values to try, e.g. `{"hidden_size": [16, 32], "lr": (0.001, 0.01)}`
- See also: [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune), [`LSTM_STANDALONE_HIDDEN_SIZE`](#lstm_standalone_hidden_size), [`LSTM_STANDALONE_NUM_LAYERS`](#lstm_standalone_num_layers), [`LSTM_STANDALONE_DROPOUT`](#lstm_standalone_dropout), [`LSTM_STANDALONE_LR`](#lstm_standalone_lr), [`LSTM_STANDALONE_BATCH_SIZE`](#lstm_standalone_batch_size)

| Hyperparameter | Meaning |
|---|---|
| `hidden_size` | A list of the values to try, each one a whole number from 1. Without a search: `LSTM_STANDALONE_HIDDEN_SIZE`. |
| `num_layers` | A list of the values to try, each one a whole number from 1. Without a search: `LSTM_STANDALONE_NUM_LAYERS`. |
| `dropout` | The lowest and the highest value, each one a number from 0 to below 1. Without a search: `LSTM_STANDALONE_DROPOUT`. |
| `lr` | The lowest and the highest value, each one a number above 0. Without a search: `LSTM_STANDALONE_LR`. |
| `batch_size` | A list of the values to try, each one a whole number from 1. Without a search: `LSTM_STANDALONE_BATCH_SIZE`. |

### LSTM_STANDALONE_HIDDEN_SIZE

**The size of the network: units per layer.**

- If you leave it out: `32`
- Also changes, unless set themselves: [`LSTM_HYBRID_HIDDEN_SIZE`](#lstm_hybrid_hidden_size)
- Value: a whole number from 1
- Used when [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune) is `"never"`, or when [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space) leaves out `hidden_size`
- See also: [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune), [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space)

### LSTM_STANDALONE_NUM_LAYERS

**The number of LSTM layers.**

- If you leave it out: `1`
- Also changes, unless set themselves: [`LSTM_HYBRID_NUM_LAYERS`](#lstm_hybrid_num_layers)
- Value: a whole number from 1
- Used when [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune) is `"never"`, or when [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space) leaves out `num_layers`
- See also: [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune), [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space)

### LSTM_STANDALONE_DROPOUT

**The share of units switched off at random in training, against overfitting.**

- If you leave it out: `0.2`
- Also changes, unless set themselves: [`LSTM_HYBRID_DROPOUT`](#lstm_hybrid_dropout)
- Value: a number from 0 to below 1
- Used when [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune) is `"never"`, or when [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space) leaves out `dropout`
- See also: [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune), [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space)

### LSTM_STANDALONE_LR

**The learning rate: how large the steps of the training are.**

- If you leave it out: `0.001`
- Also changes, unless set themselves: [`LSTM_HYBRID_LR`](#lstm_hybrid_lr)
- Value: a number above 0
- Used when [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune) is `"never"`, or when [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space) leaves out `lr`
- See also: [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune), [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space)

### LSTM_STANDALONE_BATCH_SIZE

**How many training days go into one step. Larger is faster; smaller adjusts the network more often.**

- If you leave it out: `32`
- Also changes, unless set themselves: [`LSTM_HYBRID_BATCH_SIZE`](#lstm_hybrid_batch_size)
- Value: a whole number from 1
- Used when [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune) is `"never"`, or when [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space) leaves out `batch_size`
- See also: [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune), [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space)

### LSTM_STANDALONE_MAX_EPOCHS

**The most passes through the training data.** Training usually stops earlier, see `LSTM_STANDALONE_PATIENCE`. Never tuned.

- If you leave it out: `100`
- Also changes, unless set themselves: [`LSTM_HYBRID_MAX_EPOCHS`](#lstm_hybrid_max_epochs)
- Value: a whole number from 1
- See also: [`LSTM_STANDALONE_PATIENCE`](#lstm_standalone_patience)

### LSTM_STANDALONE_PATIENCE

**Training stops after this many passes without improvement on the validation days.** Never tuned.

- If you leave it out: `10`
- Also changes, unless set themselves: [`LSTM_HYBRID_PATIENCE`](#lstm_hybrid_patience)
- Value: a whole number from 1
- See also: [`LSTM_STANDALONE_MAX_EPOCHS`](#lstm_standalone_max_epochs), [`LSTM_STANDALONE_VAL_FRACTION`](#lstm_standalone_val_fraction)

### LSTM_STANDALONE_VAL_FRACTION

**The share of the training days kept apart to decide when training stops.** Always the most recent ones. Never tuned.

- If you leave it out: `0.15`
- Also changes, unless set themselves: [`LSTM_HYBRID_VAL_FRACTION`](#lstm_hybrid_val_fraction)
- Value: a number between 0 and 1
- See also: [`LSTM_STANDALONE_PATIENCE`](#lstm_standalone_patience)

### LSTM_STANDALONE_WINSOR_LIMITS

**The share of extreme inputs that is cut, as (lowest, highest).** (0.01, 0.01) limits the lowest and the highest 1% of the returns and squared returns the network sees; (0, 0) cuts nothing. What it learns to forecast is not cut.

- If you leave it out: `(0.01, 0.01)`
- Also changes, unless set themselves: [`LSTM_HYBRID_WINSOR_LIMITS`](#lstm_hybrid_winsor_limits)
- Value: two numbers from 0 to below 0.5

### LSTM_STANDALONE_RETRANSFORM

**How the network's output, a logarithm, becomes a variance.** Hybrids in `"residual"` mode do not use logarithms and are not affected.

- If you leave it out: `"smearing"`
- Also changes, unless set themselves: [`LSTM_HYBRID_RETRANSFORM`](#lstm_hybrid_retransform)

| Options | Meaning |
|---|---|
| `"smearing"` | With Duan's correction, so the forecast is right on average. |
| `"none"` | Without it. The forecasts are far too low; only to show the effect. |

## Machine learning: LSTM-COMB and LSTM hybrids

### LSTM_HYBRID_LOOKBACK

**The number of past days that go into LSTM-COMB and the LSTM hybrids.** Works as `LSTM_STANDALONE_LOOKBACK`.

- If you leave it out: the value of [`LSTM_STANDALONE_LOOKBACK`](#lstm_standalone_lookback)
- Value: a whole number from 1

### LSTM_HYBRID_TUNE

**When the hyperparameters of LSTM-COMB and the LSTM hybrids are searched.** Works as `LSTM_STANDALONE_TUNE`.

- If you leave it out: the value of [`LSTM_STANDALONE_TUNE`](#lstm_standalone_tune)
- See also: [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space), [`LSTM_HYBRID_N_TRIALS`](#lstm_hybrid_n_trials), [`LSTM_HYBRID_HIDDEN_SIZE`](#lstm_hybrid_hidden_size), [`LSTM_HYBRID_NUM_LAYERS`](#lstm_hybrid_num_layers), [`LSTM_HYBRID_DROPOUT`](#lstm_hybrid_dropout), [`LSTM_HYBRID_LR`](#lstm_hybrid_lr), [`LSTM_HYBRID_BATCH_SIZE`](#lstm_hybrid_batch_size), [`XGB_HYBRID_TUNE`](#xgb_hybrid_tune)
- Options: the same as for [`XGB_STANDALONE_TUNE`](#xgb_standalone_tune)

### LSTM_HYBRID_N_TRIALS

**How many combinations a search for LSTM-COMB and the LSTM hybrids tries.** Works as `LSTM_STANDALONE_N_TRIALS`.

- If you leave it out: the value of [`LSTM_STANDALONE_N_TRIALS`](#lstm_standalone_n_trials)
- Value: a whole number from 1
- See also: [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space)

### LSTM_HYBRID_SEARCH_SPACE

**Which hyperparameters of LSTM-COMB and the LSTM hybrids are searched, and which values are tried.** Works as `LSTM_STANDALONE_SEARCH_SPACE`.

- If you leave it out: the value of [`LSTM_STANDALONE_SEARCH_SPACE`](#lstm_standalone_search_space)
- Value: a dict with the values to try, e.g. `{"hidden_size": [16, 32], "lr": (0.001, 0.01)}`
- See also: [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune), [`LSTM_HYBRID_HIDDEN_SIZE`](#lstm_hybrid_hidden_size), [`LSTM_HYBRID_NUM_LAYERS`](#lstm_hybrid_num_layers), [`LSTM_HYBRID_DROPOUT`](#lstm_hybrid_dropout), [`LSTM_HYBRID_LR`](#lstm_hybrid_lr), [`LSTM_HYBRID_BATCH_SIZE`](#lstm_hybrid_batch_size)

| Hyperparameter | Meaning |
|---|---|
| `hidden_size` | A list of the values to try, each one a whole number from 1. Without a search: `LSTM_HYBRID_HIDDEN_SIZE`. |
| `num_layers` | A list of the values to try, each one a whole number from 1. Without a search: `LSTM_HYBRID_NUM_LAYERS`. |
| `dropout` | The lowest and the highest value, each one a number from 0 to below 1. Without a search: `LSTM_HYBRID_DROPOUT`. |
| `lr` | The lowest and the highest value, each one a number above 0. Without a search: `LSTM_HYBRID_LR`. |
| `batch_size` | A list of the values to try, each one a whole number from 1. Without a search: `LSTM_HYBRID_BATCH_SIZE`. |

### LSTM_HYBRID_HIDDEN_SIZE

**The size of the network: units per layer.**

- If you leave it out: the value of [`LSTM_STANDALONE_HIDDEN_SIZE`](#lstm_standalone_hidden_size)
- Value: a whole number from 1
- Used when [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune) is `"never"`, or when [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space) leaves out `hidden_size`
- See also: [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune), [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space)

### LSTM_HYBRID_NUM_LAYERS

**The number of LSTM layers.**

- If you leave it out: the value of [`LSTM_STANDALONE_NUM_LAYERS`](#lstm_standalone_num_layers)
- Value: a whole number from 1
- Used when [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune) is `"never"`, or when [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space) leaves out `num_layers`
- See also: [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune), [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space)

### LSTM_HYBRID_DROPOUT

**The share of units switched off at random in training, against overfitting.**

- If you leave it out: the value of [`LSTM_STANDALONE_DROPOUT`](#lstm_standalone_dropout)
- Value: a number from 0 to below 1
- Used when [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune) is `"never"`, or when [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space) leaves out `dropout`
- See also: [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune), [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space)

### LSTM_HYBRID_LR

**The learning rate: how large the steps of the training are.**

- If you leave it out: the value of [`LSTM_STANDALONE_LR`](#lstm_standalone_lr)
- Value: a number above 0
- Used when [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune) is `"never"`, or when [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space) leaves out `lr`
- See also: [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune), [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space)

### LSTM_HYBRID_BATCH_SIZE

**How many training days go into one step. Larger is faster; smaller adjusts the network more often.**

- If you leave it out: the value of [`LSTM_STANDALONE_BATCH_SIZE`](#lstm_standalone_batch_size)
- Value: a whole number from 1
- Used when [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune) is `"never"`, or when [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space) leaves out `batch_size`
- See also: [`LSTM_HYBRID_TUNE`](#lstm_hybrid_tune), [`LSTM_HYBRID_SEARCH_SPACE`](#lstm_hybrid_search_space)

### LSTM_HYBRID_MAX_EPOCHS

**The most passes through the training data.** Works as `LSTM_STANDALONE_MAX_EPOCHS`.

- If you leave it out: the value of [`LSTM_STANDALONE_MAX_EPOCHS`](#lstm_standalone_max_epochs)
- Value: a whole number from 1
- See also: [`LSTM_HYBRID_PATIENCE`](#lstm_hybrid_patience)

### LSTM_HYBRID_PATIENCE

**Training stops after this many passes without improvement on the validation days.** Works as `LSTM_STANDALONE_PATIENCE`.

- If you leave it out: the value of [`LSTM_STANDALONE_PATIENCE`](#lstm_standalone_patience)
- Value: a whole number from 1
- See also: [`LSTM_HYBRID_MAX_EPOCHS`](#lstm_hybrid_max_epochs), [`LSTM_HYBRID_VAL_FRACTION`](#lstm_hybrid_val_fraction)

### LSTM_HYBRID_VAL_FRACTION

**The share of the training days kept apart to decide when training stops.** Works as `LSTM_STANDALONE_VAL_FRACTION`.

- If you leave it out: the value of [`LSTM_STANDALONE_VAL_FRACTION`](#lstm_standalone_val_fraction)
- Value: a number between 0 and 1
- See also: [`LSTM_HYBRID_PATIENCE`](#lstm_hybrid_patience)

### LSTM_HYBRID_WINSOR_LIMITS

**The share of extreme inputs that is cut, as (lowest, highest).** Works as `LSTM_STANDALONE_WINSOR_LIMITS`.

- If you leave it out: the value of [`LSTM_STANDALONE_WINSOR_LIMITS`](#lstm_standalone_winsor_limits)
- Value: two numbers from 0 to below 0.5

### LSTM_HYBRID_RETRANSFORM

**How the network's output, a logarithm, becomes a variance.** Works as `LSTM_STANDALONE_RETRANSFORM`.

- If you leave it out: the value of [`LSTM_STANDALONE_RETRANSFORM`](#lstm_standalone_retransform)

| Options | Meaning |
|---|---|
| `"smearing"` | With Duan's correction, so the forecast is right on average. |
| `"none"` | Without it. The forecasts are far too low; only to show the effect. |

## Tests and tables

### TEST_LOSS

**The loss that the Diebold-Mariano test and the MCS compare models on.** The same proxy and the same loss are needed to compare two runs.

- If you leave it out: `"qlike"`
- See also: [`VARIANCE_PROXY`](#variance_proxy), [`REPORT_METRICS`](#report_metrics)

| Options | Meaning |
|---|---|
| `"squared"` | The squared error. Ranks correctly under the same condition, but a few extreme days decide the result. |
| `"absolute"` | The absolute error. Extreme days count less, but a noisy proxy can change the ranking. |
| `"qlike"` | Punishes forecasts that are too low more. Ranks models correctly with a noisy proxy too, if that proxy is right on average. |

### REPORT_METRICS

**The columns of the table of results, metrics.csv.**

- If you leave it out: `["QLIKE", "RMSE"]`
- See also: [`TEST_LOSS`](#test_loss)

| A list of these | Meaning |
|---|---|
| `"QLIKE"` | The mean QLIKE loss. |
| `"RMSE"` | The root of the mean squared error. |
| `"MAE"` | The mean absolute error. |
| `"MSE"` | The mean squared error. |

### DM_BENCHMARK

**The model that the Diebold-Mariano test compares every other model with.** If this model is not part of the run, the table dm_vs_benchmark is left out.

- If you leave it out: `"GARCH-NORMAL"`
- Value: the name of a model, see `model_names(c)`
- See also: [`DM_ALPHA`](#dm_alpha)

### DM_ALPHA

**The significance level of the Diebold-Mariano test.** 0.05 is 5%.

- If you leave it out: `0.05`
- Value: a number between 0 and 1
- See also: [`DM_BENCHMARK`](#dm_benchmark)

### MCS_ALPHA

**The significance level of the Model Confidence Set.** 0.05 gives the set that holds the best model with 95% confidence. A higher level gives a smaller set.

- If you leave it out: `0.05`
- Value: a number between 0 and 1
- See also: [`MCS_BLOCK_SIZE`](#mcs_block_size)

### MCS_BLOCK_SIZE

**The average block length, in days, of the bootstrap in the MCS.** Blocks keep neighbouring days together, because their losses are related.

- If you leave it out: `"sqrt"`
- Or: a whole number from 1
- See also: [`N_BOOT`](#n_boot)

| Options | Meaning |
|---|---|
| `"sqrt"` | The square root of the number of test days: 31 for 1,000 days. |
| `"cbrt"` | The cube root: 10 for 1,000 days. |

### N_BOOT

**The number of bootstrap samples in the MCS and the normality tests.** More makes the p-values more exact and the tests slower.

- If you leave it out: `1000`
- Value: a whole number from 1

### RANDOM_SEED

**The one seed of everything random.** It is used by the hyperparameter searches, XGB, LSTM, and the bootstraps and simulations in the tests. The same settings with the same seed give identical numbers, also with another `PARALLEL_JOBS`. GARCH has no randomness. With 42, two places keep the seed of their own they had in article A1, so that its results stay the same: the fit of XGB after a search, and the Anderson-Darling test of the GARCH residuals.

- If you leave it out: `42`
- Value: a whole number from 0

## Name, saving and computing

### RUN_LABEL

**A short name of the scenario, e.g. `"sliding500"`; the run's folder name ends with it.**

- If you leave it out: `None`
- Value: a text
- `None`: Not chosen yet; needed to save a run.

### RUN_PURPOSE

**One line on why the run is made, for the table in `experiments/README.md`.**

- If you leave it out: `""`
- Value: a text

### EXPORT_ROOT

**The folder that gets the run's folder.** `"results"` is for try-outs. For runs to keep, use `"experiments/<article>/results"`.

- If you leave it out: `"results"`
- Value: a folder

### PARALLEL_JOBS

**How many models are computed at the same time.** It changes the speed, not the results. Use fewer than all cores to keep working on the computer meanwhile.

- If you leave it out: `-1`
- Value: a whole number from 1, or -1 for one per core

## Template with every setting

Copy it, keep one of the three blocks at the top, and delete the lines you do not change.
To switch to another block, change the name after `**` in the call.

```python
from volatility_pipeline.experiment import A1, settings

# 1. How the hyperparameters of XGB and LSTM are set. Keep one of the three blocks.

# Optuna searches all hyperparameters, in the standard ranges.
standard_search = dict(
    # XGB-Standalone; XGB-COMB and the XGB hybrids follow
    XGB_STANDALONE_TUNE="first",  # or "always"
    XGB_STANDALONE_N_TRIALS=50,
    XGB_STANDALONE_SEARCH_SPACE={"n_estimators": (50, 500), "max_depth": (2, 7),
                                 "learning_rate": (0.01, 0.3), "subsample": (0.5, 1.0),
                                 "colsample_bytree": (0.5, 1.0),
                                 "min_child_weight": (1, 20), "reg_alpha": (0.0001, 10.0),
                                 "reg_lambda": (0.0001, 10.0)},
    # LSTM-Standalone; LSTM-COMB and the LSTM hybrids follow
    LSTM_STANDALONE_TUNE="first",  # or "always"
    LSTM_STANDALONE_N_TRIALS=20,
    LSTM_STANDALONE_SEARCH_SPACE={"hidden_size": [16, 32, 64], "num_layers": [1, 2],
                                  "dropout": (0.0, 0.4), "lr": (0.0001, 0.01),
                                  "batch_size": [32, 64, 128]},
)

# Optuna searches only what you list. The rest is fixed, by you or at the package's value.
own_search = dict(
    # XGB-Standalone; XGB-COMB and the XGB hybrids follow
    XGB_STANDALONE_TUNE="first",  # or "always"
    XGB_STANDALONE_N_TRIALS=30,
    XGB_STANDALONE_SEARCH_SPACE={"n_estimators": (100, 400), "max_depth": (2, 4),
                                 "learning_rate": (0.01, 0.1)},  # searched
    XGB_STANDALONE_PARAMS={"min_child_weight": 10},  # fixed
    # LSTM-Standalone; LSTM-COMB and the LSTM hybrids follow
    LSTM_STANDALONE_TUNE="first",  # or "always"
    LSTM_STANDALONE_N_TRIALS=30,
    LSTM_STANDALONE_SEARCH_SPACE={"hidden_size": [16, 32], "lr": (0.0005, 0.005)},  # searched
    LSTM_STANDALONE_NUM_LAYERS=1,  # fixed
    LSTM_STANDALONE_DROPOUT=0.1,  # fixed
    LSTM_STANDALONE_BATCH_SIZE=64,  # fixed
)

# No Optuna: every value is yours. These are the package's, as a start.
no_search = dict(
    # XGB-Standalone; XGB-COMB and the XGB hybrids follow
    XGB_STANDALONE_TUNE="never",
    XGB_STANDALONE_PARAMS={"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05,
                           "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5,
                           "reg_alpha": 0.1, "reg_lambda": 1.0},
    # LSTM-Standalone; LSTM-COMB and the LSTM hybrids follow
    LSTM_STANDALONE_TUNE="never",
    LSTM_STANDALONE_HIDDEN_SIZE=32,
    LSTM_STANDALONE_NUM_LAYERS=1,
    LSTM_STANDALONE_DROPOUT=0.2,
    LSTM_STANDALONE_LR=0.001,
    LSTM_STANDALONE_BATCH_SIZE=32,
)

# 2. The scenario
c = settings(A1,

    # Market and period
    TICKER="BZ=F",  # or "NG=F"
    FULL_DATA_START="2010-01-01",
    FULL_DATA_END="2026-06-30",
    TRAIN_END="2022-06-30",
    TEST_START="2022-07-01",
    # TEST_END=...,  # follows FULL_DATA_END
    DATA_SNAPSHOT="auto",  # or "refresh", "off"
    DATA_SNAPSHOT_DIR=None,

    # The variance to forecast
    VARIANCE_PROXY="garman_klass_overnight",  # or 5 others, see VARIANCE_PROXY
    ML_TARGET_PROXY=None,  # or 6 others, see ML_TARGET_PROXY
    ROLL_HANDLING="adjust",  # or "drop", "none"
    PROXY_FLOOR_Q=0.01,
    # ML_TARGET_FLOOR_Q=...,  # follows PROXY_FLOOR_Q
    # REALGARCH_FLOOR_Q=...,  # follows PROXY_FLOOR_Q

    # Rolling evaluation
    N_AHEAD=1,
    REFIT_EVERY=10,
    WINDOW_TYPE="expanding",  # or "sliding"
    WINDOW_SIZE=None,

    # Models
    MODELS=None,
    GARCH_SPECS=[("GARCH", "normal"), ("GARCH", "t"), ("GJR-GARCH", "normal"),
                 ("GJR-GARCH", "t"), ("EGARCH", "normal"), ("EGARCH", "t"),
                 ("APARCH", "normal"), ("APARCH", "t"), ("FIGARCH", "normal"),
                 ("FIGARCH", "t")],
    ASYM_ORDER=1,  # or 0
    REALIZED_GARCH_SPECS=["garman_klass_overnight"],
    GARCH_EW=True,  # or False
    COMBINER_MODELS=["xgb", "lstm"],
    # COMBINER_GARCH_SPECS=...,  # follows GARCH_SPECS
    XGB_HYBRID_SPECS=[],
    # LSTM_HYBRID_SPECS=...,  # follows XGB_HYBRID_SPECS

    # Machine learning: all models
    ML_N_LAGS=10,
    LSTM_DEVICE="cpu",  # or "mps", "cuda"

    # Hyperparameters: one of the blocks above
    **standard_search,  # or **own_search, or **no_search

    # Machine learning: XGB-Standalone
    # XGB_STANDALONE_N_LAGS=...,  # follows ML_N_LAGS
    XGB_STANDALONE_USE_RETURNS=True,  # or False
    XGB_STANDALONE_OPTUNA_JOBS=1,

    # Machine learning: XGB-COMB and XGB hybrids
    # XGB_HYBRID_N_LAGS=...,  # follows XGB_STANDALONE_N_LAGS
    # XGB_HYBRID_USE_RETURNS=...,  # follows XGB_STANDALONE_USE_RETURNS
    # XGB_HYBRID_TUNE=...,  # follows XGB_STANDALONE_TUNE
    # XGB_HYBRID_N_TRIALS=...,  # follows XGB_STANDALONE_N_TRIALS
    # XGB_HYBRID_OPTUNA_JOBS=...,  # follows XGB_STANDALONE_OPTUNA_JOBS
    # XGB_HYBRID_SEARCH_SPACE=...,  # follows XGB_STANDALONE_SEARCH_SPACE
    # XGB_HYBRID_PARAMS=...,  # follows XGB_STANDALONE_PARAMS

    # Machine learning: LSTM-Standalone
    # LSTM_STANDALONE_LOOKBACK=...,  # follows ML_N_LAGS
    LSTM_STANDALONE_MAX_EPOCHS=100,
    LSTM_STANDALONE_PATIENCE=10,
    LSTM_STANDALONE_VAL_FRACTION=0.15,
    LSTM_STANDALONE_WINSOR_LIMITS=(0.01, 0.01),
    LSTM_STANDALONE_RETRANSFORM="smearing",  # or "none"

    # Machine learning: LSTM-COMB and LSTM hybrids
    # LSTM_HYBRID_LOOKBACK=...,  # follows LSTM_STANDALONE_LOOKBACK
    # LSTM_HYBRID_TUNE=...,  # follows LSTM_STANDALONE_TUNE
    # LSTM_HYBRID_N_TRIALS=...,  # follows LSTM_STANDALONE_N_TRIALS
    # LSTM_HYBRID_SEARCH_SPACE=...,  # follows LSTM_STANDALONE_SEARCH_SPACE
    # LSTM_HYBRID_HIDDEN_SIZE=...,  # follows LSTM_STANDALONE_HIDDEN_SIZE
    # LSTM_HYBRID_NUM_LAYERS=...,  # follows LSTM_STANDALONE_NUM_LAYERS
    # LSTM_HYBRID_DROPOUT=...,  # follows LSTM_STANDALONE_DROPOUT
    # LSTM_HYBRID_LR=...,  # follows LSTM_STANDALONE_LR
    # LSTM_HYBRID_BATCH_SIZE=...,  # follows LSTM_STANDALONE_BATCH_SIZE
    # LSTM_HYBRID_MAX_EPOCHS=...,  # follows LSTM_STANDALONE_MAX_EPOCHS
    # LSTM_HYBRID_PATIENCE=...,  # follows LSTM_STANDALONE_PATIENCE
    # LSTM_HYBRID_VAL_FRACTION=...,  # follows LSTM_STANDALONE_VAL_FRACTION
    # LSTM_HYBRID_WINSOR_LIMITS=...,  # follows LSTM_STANDALONE_WINSOR_LIMITS
    # LSTM_HYBRID_RETRANSFORM=...,  # follows LSTM_STANDALONE_RETRANSFORM

    # Tests and tables
    TEST_LOSS="qlike",  # or "squared", "absolute"
    REPORT_METRICS=["QLIKE", "RMSE"],
    DM_BENCHMARK="GARCH-NORMAL",
    DM_ALPHA=0.05,
    MCS_ALPHA=0.05,
    MCS_BLOCK_SIZE="sqrt",  # or "cbrt"
    N_BOOT=1000,
    RANDOM_SEED=42,

    # Name, saving and computing
    RUN_LABEL="my-scenario",
    RUN_PURPOSE="",
    EXPORT_ROOT="results",
    PARALLEL_JOBS=-1,
)
```

<!-- reference:end -->
