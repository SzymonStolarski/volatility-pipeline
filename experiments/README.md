# Experiments

One folder per article, plus an archive of the batches that came before.
This file lists every run that is kept and what it was for.

| Folder | What it holds |
|---|---|
| `A1_matched_evaluation/` | article A1, submitted November 2026: its notebooks, results, figures and package versions |
| `archive/` | batches from June to September 2026; not to be quoted |

**In git:** code, notebooks and documentation. **Only on disk and in backups:**
prices (`<repo>/data`) and everything a run generates (`results/`, `report/`,
`figures/output/`).

## Kept runs

`Run folder` is inside the article's `results/`. For A1, `Notebook` leaves out the
common beginning `Main_pipeline_xgb_lstm_`.

<!-- run-index:start (written by update_run_index) -->
| Article | Run folder | Market | What it is | Notebook | Code | Models | Test days |
|---|---|---|---|---|---|---|---|
| `A1_matched_evaluation` | `BZ=F/2026-10-11_1724_main` | Brent | main results | `final_brent` | 035eea5 | 16 | 1004 |
| `A1_matched_evaluation` | `NG=F/2026-10-11_1738_main` | Henry Hub | main results | `final_hh` | 035eea5 | 16 | 1004 |
| `A1_matched_evaluation` | `BZ=F/2026-10-17_1328_roll-drop` | Brent | robustness: contract-roll days removed | `robust_brent_rolldrop` | 4f56f53 | 16 | 956 |
| `A1_matched_evaluation` | `NG=F/2026-10-17_1348_roll-drop` | Henry Hub | robustness: contract-roll days removed | `robust_hh_rolldrop` | 4f56f53 | 16 | 956 |
| `A1_matched_evaluation` | `BZ=F/2026-10-17_1403_sliding750` | Brent | robustness: sliding window of 750 days | `robust_brent_sliding750` | 4f56f53 | 16 | 1004 |
| `A1_matched_evaluation` | `NG=F/2026-10-17_1408_sliding750` | Henry Hub | robustness: sliding window of 750 days | `robust_hh_sliding750` | 4f56f53 | 16 | 1004 |
<!-- run-index:end -->

`update_run_index()` adds new runs to this table (last cell of `Saved_runs.ipynb`).
The columns "What it is" and "Notebook" are written by hand and never overwritten.

`A1_matched_evaluation/results/_identical_copies/` holds two earlier exports of the Brent main run
(13:47 and 14:46 on 11 October 2026). Their tables are byte-identical to the
17:24 run; only the run records differ.

## Archive

| Folder | Former name | Status | Notes |
|---|---|---|---|
| `archive/2026-06-06` | `6.06.2026` | void | before the stale-forecast fix (fb82dc1) and before EGARCH/APARCH got their leverage term (489578d) |
| `archive/2026-07-07` | `7.07.2026` | void | before fb82dc1 and 489578d |
| `archive/2026-08-01` | `1.08.2026` | void | before fb82dc1 (forecasts stale within each re-estimation block) |
| `archive/2026-08-09` | `9.08.2026` | superseded | intraday-only Garman–Klass proxy, asymmetric tuning, contract rolls untreated |
| `archive/2026-09-13` | `13.09.2026` | superseded | contract rolls untreated, no proxy floor, tuned LSTM lookback, single-base hybrids, GED |

Details and commits: `../CHANGELOG.md`. These notebooks are records: they were
written for older versions of the package, and some no longer run with today's.

## Starting a run

`SETTINGS.md` in the repository root explains how to set up a new scenario, with examples, and
describes every setting and its options.

`A2_main.ipynb` in the repository root runs setups that are written as differences from
A1. The same from any notebook, or from a script with the call below
`if __name__ == "__main__":`

```python
from volatility_pipeline.experiment import A1, run_experiment, settings

c = settings(A1, TICKER="NG=F", RUN_LABEL="sliding500", RUN_PURPOSE="sliding window of 500 days",
             WINDOW_TYPE="sliding", WINDOW_SIZE=500)
run = run_experiment(c)           # the same object as load_run gives
```

| To change | Do this |
|---|---|
| a setting of one run | name it in `settings(A1, ...)`; all names are in `SETTINGS.md` explains them, `explain()` in a notebook too |
| which models run | `MODELS=["GARCH-NORMAL", "XGB-Standalone"]`; `model_names(c)` lists them |
| the test period, for a try-out | `TEST_END="2022-08-31"` |
| where it is saved | `EXPORT_ROOT="experiments/<article>/results"`; without it, `results/` |
| whether it is saved | `run_experiment(c, save=False)` keeps the results only in the notebook |
| the starting point of a new article | `A2 = settings(A1, ...)`, then `settings(A2, TICKER=...)` |

Before running, `describe_models(c)` (or several setups: `describe_models(*SETUPS)`) lists the
models, what each is built from and which setup runs it. While running, a notebook shows one
table per run with the progress of every model; a script prints lines. Afterwards,
`run.table("timing")` says how long each step and each model took, and `timing_summary(runs)`
adds up several runs.

`A1` itself is read-only and must stay as it is: the A1 guard compares it with the
article's runs.

### Changing which models exist

"All models" are those that `build_models` in `volatility_pipeline/experiment/models.py`
lists from the settings `GARCH_SPECS`, `REALIZED_GARCH_SPECS`, `XGB_HYBRID_SPECS`,
`LSTM_HYBRID_SPECS`, `COMBINER_MODELS` and `GARCH_EW`, plus XGB and LSTM on their own.

- **Another variant of an existing model:** only a setting, e.g.
  `GARCH_SPECS=[*A1["GARCH_SPECS"], ("GARCH", "ged")]`. The combiners and GARCH-EW then
  use it too; add `COMBINER_GARCH_SPECS=A1["GARCH_SPECS"]` to keep them as in A1.
- **A new model:**
  1. a class in `volatility_pipeline/models/` with `fit(returns, target=None)`,
     `update(returns)` and `forecast_variance(horizon)`, imported in its `__init__.py`;
  2. a setting for it in `A1` in `settings.py`, switched off (`None` or `False`), and its
     description in `reference.py`, followed by `update_manual()`;
  3. in `experiment/models.py`: a line in `build_models`, a group in `group_of` and a
     colour in `GROUP_COLOURS`.
- **Changing how a model works** changes A1 too, unless the new behaviour is a setting
  whose value in `A1` keeps the old one. `python -m pytest --a1` tells.

A new table is one more entry in a function of `volatility_pipeline/experiment/tables.py`.

## Where a run is saved

`EXPORT_ROOT` in the settings decides it. The path starts at the
repository root, wherever the notebook itself is:

```python
EXPORT_ROOT = "experiments/A1_matched_evaluation/results"   # all A1 notebooks
EXPORT_ROOT = "results"                                     # a throwaway run
```

Every run gets a new folder, `<EXPORT_ROOT>/<TICKER>/<YYYY-MM-DD_HHMM>_<RUN_LABEL>/`,
timed when the settings cell runs, so a re-run never overwrites an earlier one.
For a new article, create `experiments/<article>/` and set `EXPORT_ROOT` to its
`results/`.

To record why a run was made, set `RUN_PURPOSE` (in an A1 notebook, add a line below
`RUN_LABEL`). It is saved with the run and fills "What it is" in the table above:

```python
RUN_PURPOSE = "robustness: sliding window of 500 days"
```

## Using a saved run

`Saved_runs.ipynb` in this folder shows the usual steps: list the runs, load one,
rebuild its tables, draw its figures, compare several, score against another proxy. In any
notebook:

```python
from volatility_pipeline.evaluation import list_runs, load_run

list_runs()                       # all runs under experiments/
list_runs("experiments", "results")    # with the try-outs
run = load_run("experiments/A1_matched_evaluation/results/BZ=F/2026-10-11_1724_main")
run.results                       # the same as all_results in the notebook of the run
run.config["ROLL_HANDLING"]       # any setting of the run
run.table("dm_vs_benchmark")      # a saved table; run.tables lists the names
run.market_data().proxies["squared"]   # returns and proxies, from the local prices
```

The figures take a run, saved or not:

```python
from volatility_pipeline.evaluation import figures

figures.ranking(run)              # every model against the benchmark, with DM and MCS
figures.cumulative_loss(run, ["RealGARCH-garman_klass_overnight", "XGB-COMB"])
figures.runs_and_models([run, other_run])   # only shared models and test days
figures.ranking(run).savefig("ranking.pdf")
```

`shared_results(runs)` gives the results behind the last comparison.

`load_run` checks the files against each other and stops if one was changed or is
incomplete. A folder whose name starts with `_` is not listed.
