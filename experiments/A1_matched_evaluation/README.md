# A1: matched evaluation

Article A1, submitted November 2026. The git tag `A1-submitted` marks the code
and the folder layout at submission. The package is the same for the main and
the robustness runs.

| Folder or file | What it holds | In git |
|---|---|---|
| `notebooks/` | the six notebooks behind the article, with their saved outputs | yes |
| `helper_notebooks/` | smaller versions of the main notebook: `main_pipeline` (GARCH family), `main_pipeline_xgb` and `lstm_pipeline`; not among the six behind the article | yes |
| `figures/Article_figures.ipynb` | draws the article's figures | yes |
| `figures/output/` | the figures, and the figures notebook as it was with its outputs | no |
| `results/` | one folder per run; the list is in `../README.md` | no |
| `report/` | notes on the final runs | no |
| `requirements-A1.txt` | exact package versions, equal to those in all six run records | yes |

`A1_main.ipynb` in the repository root (formerly `Main_pipeline_xgb_lstm.ipynb`)
is the template the six were copied from. It is stored without outputs.

`lstm_pipeline` picks the computing device itself (`LSTM_DEVICE = None`), which on
a Mac is the graphics chip, so its LSTM forecasts differ from the article's. With
`LSTM_DEVICE = "cpu"`, as in the article runs, the standalone LSTM matches them.

## Running a notebook again

1. Open the repository folder itself in VS Code. `.vscode/settings.json` then
   starts every notebook from the repository root, which the
   `volatility_pipeline` import needs. In another program, set the working
   folder to the repository root.
2. Choose the environment `volatility-pipeline-new`, or one built from
   `requirements-A1.txt`.
3. Run all cells. The results go to a new, time-stamped folder in `results/`.

Prices come from `<repo>/data` (`DATA_SNAPSHOT = "auto"`), and the file's hash is
checked on every load:

| File | Rows | Span | SHA-256 |
|---|---|---|---|
| `BZ=F_2010-01-01_2026-06-30.csv` | 4115 | 2010-01-04 – 2026-06-29 | `252e2a50db54168e1a1cfd9d2439e79dad16e4e77ba37805cdce78a20797d045` |
| `NG=F_2010-01-01_2026-06-30.csv` | 4147 | 2010-01-04 – 2026-06-29 | `5e0a1f6b594383da1fc19d77ee379d023d0382a37a234bfa2ad62f0380fc2434` |

Compared with the submitted versions, one line differs in each of the six
notebooks: `EXPORT_ROOT`, the folder they save to.

Running a notebook replaces the outputs saved in it. To keep the submitted
outputs, run a copy, or restore the file afterwards with `git restore <file>`.

## Checking that these results still hold

The A1 guard (`tests/test_a1_guard.py`) recomputes this article with the current
package and compares the numbers with the saved runs. They must be exactly equal.

| Command | What it recomputes | Time | When |
|---|---|---|---|
| `python -m pytest --a1` | the first 30 test days of all 16 models, both main runs | about 2 minutes with the normal tests | before merging a change to `volatility_pipeline/` |
| `python -m pytest --a1-full` | every test day of all six runs | about 20 minutes | before a submission, and after updating packages |

Both also check, for all six runs, the settings, the data preparation (returns,
proxies, floors, roll days) and the DM, MCS, robustness and forecast-diagnostics
tables. The in-sample tables (coefficients, information criteria, residual tests) are
checked for the runs that are recomputed. To run the guard alone, add
`tests/test_a1_guard.py` to the command.

If it fails, the message names the run, the model or table, the size of the change
and whether a package version differs from the A1 runs:

- **The change was not meant to affect A1.** It is a side effect: fix it, usually by
  making the new behaviour an option that is off by default.
- **A package version differs.** Go back to `requirements-A1.txt`, or keep the new
  version knowingly and note the difference in `CHANGELOG.md`.
- **The change corrects an error in A1.** Decide first what it means for the article
  and note it in `CHANGELOG.md`. Then save new runs and put their folder names in
  `MAIN_RUNS` and `ROBUSTNESS_RUNS` at the top of `tests/test_a1_guard.py`.

The guard uses the settings `A1` in `volatility_pipeline/experiment/settings.py` and the
same functions as `run_experiment`. It checks the package, not the code inside the
notebooks.

A new A1 run (for a referee, say) does not need a notebook:

```python
from volatility_pipeline.experiment import A1, run_experiment, settings

run_experiment(settings(A1, TICKER="BZ=F", RUN_LABEL="main",
                        EXPORT_ROOT="experiments/A1_matched_evaluation/results"))
```

## The frozen specification and where it is set

| Item | Specification | Setting |
|---|---|---|
| Data | BZ=F and NG=F, daily; train 2010-01 – 2022-06, test 2022-07 – 2026-06 (1004 days) | `TICKER`, `FULL_DATA_*`, `TRAIN_END`, `TEST_START` |
| Estimation | expanding window, re-estimation every 10 days | `WINDOW_TYPE = "expanding"`, `REFIT_EVERY = 10` |
| Contract rolls | open-to-close return on calendar roll days, overnight term 0 | `ROLL_HANDLING = "adjust"` |
| Proxy | Garman–Klass + squared overnight return, floored at the 1% quantile of positive training values | `VARIANCE_PROXY = "garman_klass_overnight"`, `PROXY_FLOOR_Q = 0.01` |
| Losses | QLIKE (main), RMSE | `TEST_LOSS = "qlike"`, `REPORT_METRICS = ["QLIKE", "RMSE"]` |
| GARCH family | GARCH, GJR, EGARCH, APARCH, FIGARCH, all (1,1), Normal and t | `GARCH_SPECS` (GED lines commented out), `ASYM_ORDER = 1` |
| Realized GARCH | one variant, GK+overnight measure | `REALIZED_GARCH_SPECS = ["garman_klass_overnight"]` |
| ML | XGBoost, LSTM; 10 lagged returns and 10 lagged squared returns; target log(GK+overnight), floored, Duan correction; tuned once (50 / 20 trials) | `ML_N_LAGS = 10`, `ML_TARGET_PROXY = None`, `*_TUNE = "first"`, `XGB_N_TRIALS = 50`, `LSTM_N_TRIALS = 20` |
| Hybrids | nonlinear combiners of the 10 GARCH forecasts; no single-base hybrids | `COMBINER_MODELS = ["xgb", "lstm"]`, `HYBRID_SPECS = []` |
| Benchmark | equal-weight mean of the 10 GARCH forecasts | `GARCH_EW = True` |
| Tests | MCS T_max, stationary bootstrap, 1000 replications, α = 0.05; DM (HLN) against GARCH(1,1)-N | `MCS_ALPHA`, `N_BOOT = 1000`, `MCS_BLOCK_SIZE = "sqrt"`, `DM_BENCHMARK = "GARCH-NORMAL"` |
| Models per commodity | 10 GARCH + Realized GARCH + GARCH-EW + XGB + LSTM + 2 combiners = 16 | — |
