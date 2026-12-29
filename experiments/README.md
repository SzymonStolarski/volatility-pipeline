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

Folders are relative to `A1_matched_evaluation/results/`; notebook names leave
out the common beginning `Main_pipeline_xgb_lstm_`.

| Run folder | Market | What it is | Notebook | Code | Models | Test days |
|---|---|---|---|---|---|---|
| `BZ=F/2026-10-11_1724_main` | Brent | main results | `final_brent` | 035eea5 | 16 | 1004 |
| `NG=F/2026-10-11_1738_main` | Henry Hub | main results | `final_hh` | 035eea5 | 16 | 1004 |
| `BZ=F/2026-10-17_1328_roll-drop` | Brent | robustness: contract-roll days removed | `robust_brent_rolldrop` | 4f56f53 | 16 | 956 |
| `NG=F/2026-10-17_1348_roll-drop` | Henry Hub | robustness: contract-roll days removed | `robust_hh_rolldrop` | 4f56f53 | 16 | 956 |
| `BZ=F/2026-10-17_1403_sliding750` | Brent | robustness: sliding window of 750 days | `robust_brent_sliding750` | 4f56f53 | 16 | 1004 |
| `NG=F/2026-10-17_1408_sliding750` | Henry Hub | robustness: sliding window of 750 days | `robust_hh_sliding750` | 4f56f53 | 16 | 1004 |

`results/_identical_copies/` holds two earlier exports of the Brent main run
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

## Where a run is saved

`EXPORT_ROOT` in a notebook's settings cell decides it. The path starts at the
repository root, wherever the notebook itself is:

```python
EXPORT_ROOT = "experiments/A1_matched_evaluation/results"   # all A1 notebooks
EXPORT_ROOT = "results"                                     # a throwaway run
```

Every run gets a new folder, `<EXPORT_ROOT>/<TICKER>/<YYYY-MM-DD_HHMM>_<RUN_LABEL>/`,
timed when the settings cell runs, so a re-run never overwrites an earlier one.
For a new article, create `experiments/<article>/` and set `EXPORT_ROOT` to its
`results/`. When a run is kept, add it to the table above with its purpose.
