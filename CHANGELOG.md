# Changelog

Changes that alter results, newest first. Each entry names the pull request or
commit, what changed, and why. The last section states which experiment folders
these changes invalidate or supersede; `experiments/README.md` keeps the status
of every folder.

## January 2027 — settings manual (no result changes)

- `SETTINGS.md`: how to set up a new scenario, and every setting with its options. Its
  reference part and `explain()` are made from `volatility_pipeline/experiment/reference.py`.
- `settings()` also refuses numbers and dates that cannot work, GARCH models that do not exist,
  values that would be ignored (a network size while the search chooses it), and a test period
  that is longer than the prices.
- Clearer names: `XGB_...` is now `XGB_STANDALONE_...`, and `HYBRID_...`, which was only about
  XGB, is `XGB_HYBRID_...`. `LSTM_...` is split into `LSTM_STANDALONE_...` and
  `LSTM_HYBRID_...`. The hybrids and combiners follow the standalone models unless they are set
  themselves. `A1_main.ipynb` and the saved runs keep the old names; `RENAMED` in
  `volatility_pipeline/experiment/settings.py` links them, also for the A1 guard.
- Hyperparameters: `..._SEARCH_SPACE` sets what Optuna searches; what is not searched has a
  fixed value. `..._PARAMS` of XGB now changes only the values it names, instead of replacing
  the whole set.
- `RANDOM_SEED` now also reaches XGB and the Anderson-Darling test of the residuals. With 42
  both work as in article A1. Searches with several trials at once are refused, because they
  cannot be repeated exactly.

## December 2026 — runs from settings (no result changes)

- `volatility_pipeline/experiment/`: article A1's settings (`A1`), and `run_experiment`,
  which builds the models, forecasts, computes the tables and saves the run. The
  numbers are those of `A1_main.ipynb`, which keeps its own code.
- `A2_main.ipynb` runs setups written as differences from A1.
- `RollingEvaluator.evaluate_many`: reports progress on request; when a model fails or the
  notebook is stopped, the other models end at once instead of running on.
- `volatility_pipeline/evaluation/figures.py`: eight figures of saved runs, shown in
  `experiments/Saved_runs.ipynb`. That notebook now also finds try-outs in `results/`, and
  compares runs only on the models and test days they share.

## December 2026 — A1 frozen, folders regrouped (no result changes)

- The tag `A1-submitted` marks the code and layout at submission.
- Everything of article A1 is in `experiments/A1_matched_evaluation/`; older
  batches are in `experiments/archive/`. `Main_pipeline_xgb_lstm.ipynb` is now
  `A1_main.ipynb`; the three helper notebooks are in the A1 folder's
  `helper_notebooks/`.
- The A1 notebooks save to `experiments/A1_matched_evaluation/results`.
- Run records: `git_uncommitted_changes` now looks at `volatility_pipeline/`
  only, and the price file's path is relative to the repository.

## October 2026 — the article's frozen specification (PRs #16–#20)

- **#20 Final-run setup.** Data snapshot (`DATA_SNAPSHOT`): the Yahoo download
  is pinned in `<repo>/data` with a SHA-256 checked on every load. Results
  export (`EXPORT_RESULTS`): forecasts, per-day losses, metrics and every table,
  plus `run_config.json` with all settings, the data hash, the git commit and
  package versions, into one folder per run,
  `<EXPORT_ROOT>/<TICKER>/<YYYY-MM-DD_HHMM>_<RUN_LABEL>`, so no run overwrites
  another. The notebook defaults are now the frozen specification; every option
  it switches off is kept as a commented-out line or listed next to its setting.
- **#19 GARCH-family combiner.** `XGB-COMB` and `LSTM-COMB` receive the
  one-step forecasts of all GARCH specifications (training on in-sample
  conditional variances, forecasting on genuine one-step forecasts), with the
  equal-weight mean `GARCH-EW` as the benchmark. Single-base hybrids are
  unchanged: bit-identical forecasts with one specification.
- **#18 The article's tests.**
  - DM only against GARCH(1,1)-N.
  - The MCS block length is stated and shared by both implementations. The
    own MCS used T^(1/3) = 10 while arch used sqrt(T) = 31; both now use
    sqrt(T).
  - `N_BOOT` 2000 → 1000.
  - The PIT is decided by Anderson–Darling with a Monte Carlo p-value; KS is
    supplementary.
  - One tested chronological split for every tuning hold-out.
  - The tuned hyperparameters are recorded on the results.
- **#17 Fixed lag window.** XGBoost and the LSTM both see 10 lagged returns and
  10 lagged squared returns, never tuned. The LSTM lookback had been an Optuna
  dimension over {5, 10, 20, 40}. The committed defaults had been
  `XGB_N_LAGS = 5`, `HYBRID_N_LAGS = 5`, `LSTM_LOOKBACK = 20`.
- **#16 Contract rolls and the proxy floor. Changes every number.**
  - Roll days come from the exchange calendar (NYMEX NG: the day after
    expiry; NYMEX BZ: the first trading day of each month).
  - On a roll day the return is ln(C/O) for every model, and the overnight
    term of the proxy and of the realized measure is 0. Robustness:
    `ROLL_HANDLING = "drop"`.
  - One floor: the 1% quantile of positive training-window values.
  - On NG=F the 13.09 lead of Realized GARCH over the best plain GARCH falls
    from 0.096 to 0.015 QLIKE (DM p 0.006 → 0.088).

## September 2026 — the supervisor's September review (PRs #11–#15)

- **#15 Symmetric tuning.** XGBoost had been tuned at every re-estimation
  (about 101 searches per model), the LSTM never. Both are now tuned once, at
  the first estimation (`*_TUNE = "first"`).
- **#14 Realized GARCH** (Hansen, Huang & Shek 2012), written from scratch,
  with a selectable realized measure.
- **#13 ML training target** decoupled from the scoring proxy
  (`ML_TARGET_PROXY`).
- **#12 Overnight-inclusive proxies** (GK+overnight, RS+overnight), the proxy
  registry and a contract-roll screen.
- **#11 Residual-level diagnostics.** Normality and PIT tests run on the
  standardized residuals, where the distributional assumption lives.

## August 2026 — evaluator fixes (PR #10)

- **fb82dc1 (9 Aug) — stale forecasts.** `RollingEvaluator` did not advance any
  model's state between re-estimations. Within each 10-day block every model
  repeated the forecast made at the block origin, so the "one-step" evaluation
  was a mixture of 1- to 10-step forecasts. Every model now implements
  `update()`, and the evaluator refuses models that do not. On identical
  configurations (Brent, expanding, Garman–Klass), 15/15 GARCH models improved
  on both QLIKE and RMSE, and the post-fix Brent RMSE reproduces the first
  article's Table 3 to within 0.62%.
- **fb82dc1, c4e6b8f — ML target.** The ML models are trained on the scoring
  proxy instead of squared returns.

## July 2026

- **565221a (30 Jul, PR #9) — LSTM retransformation.** A network trained on a
  log-variance target estimates the conditional geometric mean, about 0.2 times
  the variance level. A Duan (1983) smearing factor now corrects it.
- **489578d (26 Jul, PR #8) — asymmetric EGARCH and APARCH.** Both had been
  estimated WITHOUT their leverage term (arch's default `o = 0`), despite being
  labelled asymmetric. They now use `o = 1` (`ASYM_ORDER`).

## Invalidated and superseded results

The following experiment folders are formally withdrawn. Numbers from them must
not be quoted.

| Folder | Status | Reason |
|---|---|---|
| `experiments/archive/2026-06-06` | **void** | stale forecasts (before fb82dc1); EGARCH/APARCH without leverage (before 489578d) |
| `experiments/archive/2026-07-07` | **void** | as 2026-06-06: before fb82dc1 and before 489578d |
| `experiments/archive/2026-08-01` | **void** | stale forecasts (before fb82dc1) |
| `experiments/archive/2026-08-09` | superseded | intraday-only Garman–Klass proxy; XGBoost tuned at every re-estimation while the LSTM was never tuned; contract rolls untreated |
| `experiments/archive/2026-09-13` | superseded | contract rolls untreated in returns and proxy; no proxy floor; LSTM lookback tuned; single-base hybrids; 15 specifications with GED |
