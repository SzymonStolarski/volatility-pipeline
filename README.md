# volatility-pipeline

Out-of-sample volatility forecasting for energy futures (Brent BZ=F, Henry Hub
NG=F): the GARCH family, Realized GARCH, XGBoost and LSTM, and GARCH-family
combiners, evaluated on one rolling one-step-ahead protocol with DM and MCS
inference.

- `volatility_pipeline/` — the package: data preparation (contract rolls,
  proxies, snapshots), models, evaluation and tests of predictive accuracy.
  `volatility_pipeline/experiment/` turns a set of settings into a saved run.
- `A2_main.ipynb` — for new runs: lists setups as differences from A1, runs them and
  shows the results.
- `SETTINGS.md` — the manual for a new scenario: the decisions, examples, and every setting
  with its options.
- `A1_main.ipynb` — the full pipeline step by step. Its defaults are the article's frozen
  specification (October 2026). Smaller versions for one model family are in
  `experiments/A1_matched_evaluation/helper_notebooks/`.
- `experiments/README.md` — every kept run, the archive, and where runs are saved.
- `experiments/Saved_runs.ipynb` — loads saved runs: tables, tests, comparisons and
  figures without re-running a model. The figures are in
  `volatility_pipeline/evaluation/figures.py`.
- `experiments/A1_matched_evaluation/` — article A1: notebooks, package versions and
  how to run them again.
- `experiments/A1_matched_evaluation/figures/Article_figures.ipynb` — draws the
  article's figures from the pinned data; the files go to `output/` next to it.
- `CHANGELOG.md` — every change that alters results, and which earlier results
  it invalidates.

Environment: `/opt/anaconda3/envs/volatility-pipeline-new` (Python 3.14;
`requirements.txt`). Tests, from this folder with the environment active:

```bash
python -m pytest          # normal tests, under a minute
python -m pytest --a1     # the same, plus the check that article A1's results still hold
```

Run the second one before merging a change to `volatility_pipeline/`. It needs the
local results and price files; see `experiments/A1_matched_evaluation/README.md`.
