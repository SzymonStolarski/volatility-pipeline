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
change every value, and [make a starting point of your own](#4-your-own-starting-point).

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
| Machine learning | How many past days do the models see? Are their hyperparameters searched or fixed? | [Inputs and XGB](#machine-learning-inputs-and-xgb), [LSTM](#machine-learning-lstm) |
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
             HYBRID_SPECS=[("GARCH", "normal", "features"), ("EGARCH", "t", "features")])
```

**Fixed hyperparameters**, without any search:

```python
c = settings(A1, TICKER="BZ=F", RUN_LABEL="no-tuning",
             XGB_TUNE="never", HYBRID_TUNE="never", LSTM_TUNE="never",
             XGB_PARAMS={"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05},
             LSTM_HIDDEN_SIZE=64)
```

**Several scenarios at once**, here two markets with three window lengths:

```python
SETUPS = [settings(A1, TICKER=ticker, RUN_LABEL=f"sliding{days}",
                   WINDOW_TYPE="sliding", WINDOW_SIZE=days)
          for ticker in ("BZ=F", "NG=F") for days in (500, 750, 1000)]
describe_models(*SETUPS)
```

## 4. Your own starting point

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

## 5. Easy to get wrong

- **Some settings follow others.** `ML_N_LAGS=20` also gives LSTM 20 days, and a shorter
  `GARCH_SPECS` also changes the combiners and GARCH-EW. To prevent it, set the following one
  yourself. The reference says "the value of ..." where this happens.
- **Realized GARCH does not follow.** A new `VARIANCE_PROXY` changes the scoring and what XGB and
  LSTM learn, but Realized GARCH keeps the measure in `REALIZED_GARCH_SPECS`.
- **`FULL_DATA_END` is the day after the last one.** And do not run on the day the data end: the
  last prices may not be final yet.
- **No gap between training and test.** Trading days between `TRAIN_END` and `TEST_START` are not
  used at all.
- **A search ignores fixed hyperparameters.** `XGB_PARAMS`, `LSTM_HIDDEN_SIZE` and similar ones
  need `..._TUNE="never"`. Setting them without it is an error.
- **Losses are not always comparable.** Two runs can be compared directly only with the same
  market, test days, `VARIANCE_PROXY` and `ROLL_HANDLING`.
- **Choose the main scenario before you see results.** If you pick the best of many, its
  advantage is partly luck. Report the others as robustness checks.

## 6. What no setting can change

| You want | What it takes |
|---|---|
| another market | its contract-roll rule in `ROLL_RULES`, `volatility_pipeline/data/rolls.py` |
| forecasts for more than one day ahead | an extension of `volatility_pipeline/evaluation/rolling_forecast.py` |
| another measure of variance | a function and a line in `PROXY_REGISTRY`, `volatility_pipeline/evaluation/proxies.py`. It must give the variance of one day; Yang-Zhang averages over several, so it is not an option |
| another model | see "Changing which models exist" in `experiments/README.md` |
| other ranges for the hyperparameter search | `_optuna_tune` in `volatility_pipeline/models/xgb_models.py`, `LSTM_SEARCH_SPACE` in `volatility_pipeline/models/lstm_models.py` |

## 7. Keeping this manual up to date

Sections 1 to 6 are written by hand. The reference below is made from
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
| [Models](#models) | [`MODELS`](#models), [`GARCH_SPECS`](#garch_specs), [`ASYM_ORDER`](#asym_order), [`REALIZED_GARCH_SPECS`](#realized_garch_specs), [`GARCH_EW`](#garch_ew), [`COMBINER_MODELS`](#combiner_models), [`COMBINER_GARCH_SPECS`](#combiner_garch_specs), [`HYBRID_SPECS`](#hybrid_specs), [`LSTM_HYBRID_SPECS`](#lstm_hybrid_specs) |
| [Machine learning: inputs and XGB](#machine-learning-inputs-and-xgb) | [`ML_N_LAGS`](#ml_n_lags), [`XGB_N_LAGS`](#xgb_n_lags), [`XGB_USE_RETURNS`](#xgb_use_returns), [`XGB_TUNE`](#xgb_tune), [`XGB_N_TRIALS`](#xgb_n_trials), [`XGB_OPTUNA_JOBS`](#xgb_optuna_jobs), [`XGB_PARAMS`](#xgb_params), [`HYBRID_N_LAGS`](#hybrid_n_lags), [`HYBRID_USE_RETURNS`](#hybrid_use_returns), [`HYBRID_TUNE`](#hybrid_tune), [`HYBRID_N_TRIALS`](#hybrid_n_trials), [`HYBRID_OPTUNA_JOBS`](#hybrid_optuna_jobs), [`HYBRID_PARAMS`](#hybrid_params) |
| [Machine learning: LSTM](#machine-learning-lstm) | [`LSTM_LOOKBACK`](#lstm_lookback), [`LSTM_TUNE`](#lstm_tune), [`LSTM_N_TRIALS`](#lstm_n_trials), [`LSTM_HIDDEN_SIZE`](#lstm_hidden_size), [`LSTM_NUM_LAYERS`](#lstm_num_layers), [`LSTM_DROPOUT`](#lstm_dropout), [`LSTM_LR`](#lstm_lr), [`LSTM_BATCH_SIZE`](#lstm_batch_size), [`LSTM_MAX_EPOCHS`](#lstm_max_epochs), [`LSTM_PATIENCE`](#lstm_patience), [`LSTM_VAL_FRACTION`](#lstm_val_fraction), [`LSTM_WINSOR_LIMITS`](#lstm_winsor_limits), [`LSTM_RETRANSFORM`](#lstm_retransform), [`LSTM_DEVICE`](#lstm_device) |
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
- See also: [`COMBINER_GARCH_SPECS`](#combiner_garch_specs), [`HYBRID_SPECS`](#hybrid_specs)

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

### HYBRID_SPECS

**Hybrids of XGB and one GARCH model, each as (family, errors, mode).** Unlike the combiners, each one uses a single GARCH model. An empty list runs none.

- If you leave it out: `[]`
- Example: `[("GARCH", "normal", "features")]`
- See also: [`LSTM_HYBRID_SPECS`](#lstm_hybrid_specs), [`COMBINER_MODELS`](#combiner_models), [`HYBRID_TUNE`](#hybrid_tune)
- Family: the same as for [`GARCH_SPECS`](#garch_specs)
- Errors: the same as for [`GARCH_SPECS`](#garch_specs)

| Mode | Meaning |
|---|---|
| `"features"` | XGB or LSTM forecasts the variance, with the GARCH forecast as one more input. |
| `"residual"` | XGB or LSTM forecasts the error of the GARCH model, which is added to its forecast. |

### LSTM_HYBRID_SPECS

**Hybrids of LSTM and one GARCH model, each as (family, errors, mode).** With only `HYBRID_SPECS` set, every XGB hybrid also gets its LSTM version. Write `LSTM_HYBRID_SPECS=[]` to have the XGB ones alone.

- If you leave it out: the value of [`HYBRID_SPECS`](#hybrid_specs)
- Example: `[("GARCH", "normal", "features")]`
- See also: [`HYBRID_SPECS`](#hybrid_specs)
- Family: the same as for [`GARCH_SPECS`](#garch_specs)
- Errors: the same as for [`GARCH_SPECS`](#garch_specs)

| Mode | Meaning |
|---|---|
| `"features"` | XGB or LSTM forecasts the variance, with the GARCH forecast as one more input. |
| `"residual"` | XGB or LSTM forecasts the error of the GARCH model, which is added to its forecast. |

## Machine learning: inputs and XGB

### ML_N_LAGS

**How many past days XGB, LSTM, the hybrids and the combiners see.** For each of these days they get the return and the squared return. It is never tuned, so that XGB and LSTM are compared on the same information.

- If you leave it out: `10`
- Value: a whole number from 1
- See also: [`XGB_N_LAGS`](#xgb_n_lags), [`HYBRID_N_LAGS`](#hybrid_n_lags), [`LSTM_LOOKBACK`](#lstm_lookback)

### XGB_N_LAGS

**How many past days XGB-Standalone sees.** Set it only to give this model other information than the rest.

- If you leave it out: the value of [`ML_N_LAGS`](#ml_n_lags)
- Value: a whole number from 1

### XGB_USE_RETURNS

**Whether XGB-Standalone sees the returns next to the squared returns.** Without them it cannot tell a gain from a loss.

- If you leave it out: `True`

| Options | Meaning |
|---|---|
| `True` | Yes. |
| `False` | No. |

### XGB_TUNE

**When the hyperparameters of XGB-Standalone are searched.** Use the same cadence for XGB, the hybrids and LSTM; otherwise the comparison favours the one that is tuned more.

- If you leave it out: `"first"`
- See also: [`HYBRID_TUNE`](#hybrid_tune), [`LSTM_TUNE`](#lstm_tune), [`XGB_N_TRIALS`](#xgb_n_trials), [`XGB_PARAMS`](#xgb_params)

| Options | Meaning |
|---|---|
| `"never"` | No search: the fixed values are used. |
| `"first"` | One search at the first estimation; its result is kept for the whole test period. |
| `"always"` | A new search at every re-estimation. Very slow, hours for an LSTM. |

### XGB_N_TRIALS

**How many combinations a search for XGB-Standalone tries.** Not used with `XGB_TUNE="never"`. The ranges are in `_optuna_tune` in `volatility_pipeline/models/xgb_models.py`.

- If you leave it out: `50`
- Value: a whole number from 1

### XGB_OPTUNA_JOBS

**How many combinations of a search for XGB-Standalone are tried at the same time.** Keep 1: the models already run side by side, and with more the search can end differently each time.

- If you leave it out: `1`
- Value: a whole number from 1, or -1 for one per core

### XGB_PARAMS

**Fixed hyperparameters of XGB-Standalone.** They replace the package's own set as a whole: what you leave out gets XGBoost's default.

- If you leave it out: `None`
- Value: a dict, e.g. `{"n_estimators": 300, "max_depth": 3}`
- `None`: The package's own values, `_DEFAULT_XGB_PARAMS` in `volatility_pipeline/models/xgb_models.py`.
- Has an effect only with [`XGB_TUNE`](#xgb_tune) = `"never"`

### HYBRID_N_LAGS

**How many past days XGB-COMB and the XGB hybrids see.** Set it only to give these models other information than the rest.

- If you leave it out: the value of [`ML_N_LAGS`](#ml_n_lags)
- Value: a whole number from 1

### HYBRID_USE_RETURNS

**Whether XGB-COMB and the XGB hybrids see the returns next to the squared returns.**

- If you leave it out: `True`

| Options | Meaning |
|---|---|
| `True` | Yes. |
| `False` | No. |

### HYBRID_TUNE

**When the hyperparameters of XGB-COMB and the XGB hybrids are searched.**

- If you leave it out: `"first"`
- See also: [`XGB_TUNE`](#xgb_tune), [`LSTM_TUNE`](#lstm_tune), [`HYBRID_N_TRIALS`](#hybrid_n_trials), [`HYBRID_PARAMS`](#hybrid_params)
- Options: the same as for [`XGB_TUNE`](#xgb_tune)

### HYBRID_N_TRIALS

**How many combinations a search for XGB-COMB and each XGB hybrid tries.** Not used with `HYBRID_TUNE="never"`.

- If you leave it out: `50`
- Value: a whole number from 1

### HYBRID_OPTUNA_JOBS

**How many combinations of such a search are tried at the same time.** Keep 1, for the same reasons as `XGB_OPTUNA_JOBS`.

- If you leave it out: `1`
- Value: a whole number from 1, or -1 for one per core

### HYBRID_PARAMS

**Fixed hyperparameters of XGB-COMB and the XGB hybrids.** Works as `XGB_PARAMS`.

- If you leave it out: `None`
- Value: a dict, e.g. `{"n_estimators": 300, "max_depth": 3}`
- `None`: The package's own values.
- Has an effect only with [`HYBRID_TUNE`](#hybrid_tune) = `"never"`

## Machine learning: LSTM

### LSTM_LOOKBACK

**How many past days the LSTM models see.** Set it only to give LSTM other information than XGB.

- If you leave it out: the value of [`ML_N_LAGS`](#ml_n_lags)
- Value: a whole number from 1

### LSTM_TUNE

**When the hyperparameters of the LSTM models are searched.** The search sets `LSTM_HIDDEN_SIZE`, `LSTM_NUM_LAYERS`, `LSTM_DROPOUT`, `LSTM_LR` and `LSTM_BATCH_SIZE`, and ignores the values you give for them. Its ranges are in `LSTM_SEARCH_SPACE` in `volatility_pipeline/models/lstm_models.py`.

- If you leave it out: `"first"`
- See also: [`XGB_TUNE`](#xgb_tune), [`HYBRID_TUNE`](#hybrid_tune), [`LSTM_N_TRIALS`](#lstm_n_trials)
- Options: the same as for [`XGB_TUNE`](#xgb_tune)

### LSTM_N_TRIALS

**How many combinations a search for an LSTM model tries.** Every trial trains a whole network. Not used with `LSTM_TUNE="never"`.

- If you leave it out: `20`
- Value: a whole number from 1

### LSTM_HIDDEN_SIZE

**The size of the network: units per layer.**

- If you leave it out: `32`
- Value: a whole number from 1
- Has an effect only with [`LSTM_TUNE`](#lstm_tune) = `"never"`

### LSTM_NUM_LAYERS

**The number of LSTM layers.**

- If you leave it out: `1`
- Value: a whole number from 1
- Has an effect only with [`LSTM_TUNE`](#lstm_tune) = `"never"`

### LSTM_DROPOUT

**The share of units switched off at random in training, against overfitting.**

- If you leave it out: `0.2`
- Value: a number from 0 to below 1
- Has an effect only with [`LSTM_TUNE`](#lstm_tune) = `"never"`

### LSTM_LR

**The learning rate: how large the steps of the training are.**

- If you leave it out: `0.001`
- Value: a number above 0
- Has an effect only with [`LSTM_TUNE`](#lstm_tune) = `"never"`

### LSTM_BATCH_SIZE

**How many training days go into one step.** Larger is faster; smaller adjusts the network more often.

- If you leave it out: `32`
- Value: a whole number from 1
- Has an effect only with [`LSTM_TUNE`](#lstm_tune) = `"never"`

### LSTM_MAX_EPOCHS

**The most passes through the training data.** Training usually stops earlier, see `LSTM_PATIENCE`. Never tuned.

- If you leave it out: `100`
- Value: a whole number from 1
- See also: [`LSTM_PATIENCE`](#lstm_patience)

### LSTM_PATIENCE

**Training stops after this many passes without improvement on the validation days.** Never tuned.

- If you leave it out: `10`
- Value: a whole number from 1
- See also: [`LSTM_MAX_EPOCHS`](#lstm_max_epochs), [`LSTM_VAL_FRACTION`](#lstm_val_fraction)

### LSTM_VAL_FRACTION

**The share of the training days kept apart to decide when training stops.** Always the most recent ones. Never tuned.

- If you leave it out: `0.15`
- Value: a number between 0 and 1
- See also: [`LSTM_PATIENCE`](#lstm_patience)

### LSTM_WINSOR_LIMITS

**The share of extreme inputs that is cut, as (lowest, highest).** (0.01, 0.01) limits the lowest and the highest 1% of the returns and squared returns the network sees; (0, 0) cuts nothing. What it learns to forecast is not cut.

- If you leave it out: `(0.01, 0.01)`
- Value: two numbers from 0 to below 0.5

### LSTM_RETRANSFORM

**How the network's output, a logarithm, becomes a variance.** Hybrids in `"residual"` mode do not use logarithms and are not affected.

- If you leave it out: `"smearing"`

| Options | Meaning |
|---|---|
| `"smearing"` | With Duan's correction, so the forecast is right on average. |
| `"none"` | Without it. The forecasts are far too low; only to show the effect. |

### LSTM_DEVICE

**Where the networks are computed.** The device changes the numbers slightly, so use one for all runs you compare.

- If you leave it out: `"cpu"`
- `None`: A graphics unit if there is one, otherwise the processor.

| Options | Meaning |
|---|---|
| `"cpu"` | The processor; results can be repeated exactly. |
| `"mps"` | The graphics unit of a Mac. |
| `"cuda"` | An NVIDIA graphics card. |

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

**The starting point of the random numbers.** The same seed gives the same results. It is used by the LSTM models and the bootstraps; XGB always uses 42.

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

Copy it, and delete the lines you do not change.

```python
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
    HYBRID_SPECS=[],
    # LSTM_HYBRID_SPECS=...,  # follows HYBRID_SPECS

    # Machine learning: inputs and XGB
    ML_N_LAGS=10,
    # XGB_N_LAGS=...,  # follows ML_N_LAGS
    XGB_USE_RETURNS=True,  # or False
    XGB_TUNE="first",  # or "never", "always"
    XGB_N_TRIALS=50,
    XGB_OPTUNA_JOBS=1,
    XGB_PARAMS=None,
    # HYBRID_N_LAGS=...,  # follows ML_N_LAGS
    HYBRID_USE_RETURNS=True,  # or False
    HYBRID_TUNE="first",  # or "never", "always"
    HYBRID_N_TRIALS=50,
    HYBRID_OPTUNA_JOBS=1,
    HYBRID_PARAMS=None,

    # Machine learning: LSTM
    # LSTM_LOOKBACK=...,  # follows ML_N_LAGS
    LSTM_TUNE="first",  # or "never", "always"
    LSTM_N_TRIALS=20,
    LSTM_HIDDEN_SIZE=32,
    LSTM_NUM_LAYERS=1,
    LSTM_DROPOUT=0.2,
    LSTM_LR=0.001,
    LSTM_BATCH_SIZE=32,
    LSTM_MAX_EPOCHS=100,
    LSTM_PATIENCE=10,
    LSTM_VAL_FRACTION=0.15,
    LSTM_WINSOR_LIMITS=(0.01, 0.01),
    LSTM_RETRANSFORM="smearing",  # or "none"
    LSTM_DEVICE="cpu",  # or "mps", "cuda"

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
