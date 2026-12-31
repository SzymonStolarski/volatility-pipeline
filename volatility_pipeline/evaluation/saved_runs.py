"""
Read back what `export_run` wrote, so saved runs can be scored, tested, compared
and plotted without re-running a model.

  load_run          one run folder -> SavedRun: its forecasts as ForecastResult
                    objects (the same objects a notebook has after an evaluation,
                    so DM, MCS, rescore, ... work on them), its settings and tables
  list_runs         every run under a folder, one row each
  shared_results    several runs cut to the models and days they have in common
  update_run_index  the table of kept runs in experiments/README.md

Nothing here writes into a run folder, and nothing downloads prices.

What a run folder does not hold, and a loaded result therefore lacks: the dates
of the re-estimations (`refit_indices` is empty) and the per-model `meta`. The
hyperparameters are in the run's table "hyperparameters".
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.prepare import PreparedSeries, prepare_from_settings
from ..data.snapshot import load_ohlc, repo_root, resolve_repo_path, snapshot_path
from .rolling_forecast import ForecastResult

MARKET_NAMES = {"BZ=F": "Brent", "NG=F": "Henry Hub", "CL=F": "WTI", "TTF=F": "TTF"}

_RECORD = "run_config.json"
_INDEX_START = "<!-- run-index:start (written by update_run_index) -->"
_INDEX_END = "<!-- run-index:end -->"
_INDEX_COLUMNS = ("Article", "Run folder", "Market", "What it is", "Notebook", "Code",
                  "Models", "Test days")
_NO_PURPOSE = "**purpose missing**"


def _relative(path: Path) -> str:
    try:
        return path.relative_to(repo_root()).as_posix()
    except ValueError:
        return str(path)


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, float_precision="round_trip")


@dataclass(frozen=True)
class SavedRun:
    """
    One run. `results` is what the notebook calls `all_results`. `path` is its folder, or
    None for a run that was not saved.
    """
    path: Path | None
    record: dict = field(repr=False)                      # run_config.json as written
    results: dict[str, ForecastResult] = field(repr=False)
    groups: dict[str, str] = field(repr=False)            # model -> group, if exported
    held: dict[str, pd.DataFrame] | None = field(default=None, repr=False)   # tables without files

    @property
    def config(self) -> dict:
        """The notebook's settings, e.g. run.config["ROLL_HANDLING"]."""
        return self.record["config"]

    @property
    def ticker(self) -> str:
        return self.config.get("TICKER") or self.path.parent.name

    @property
    def market(self) -> str:
        return MARKET_NAMES.get(self.ticker, self.ticker)

    @property
    def label(self) -> str:
        return self.config.get("RUN_LABEL") or (self.path.name if self.path else "not saved")

    @property
    def roll_days(self) -> pd.DatetimeIndex:
        """Contract-roll days of the sample, for `exclude_dates`."""
        return pd.DatetimeIndex(self.record["extra"].get("roll_days", []))

    @property
    def tables(self) -> list[str]:
        """Names of the run's tables; read one with `table(name)`."""
        if self.held is not None:
            return sorted(self.held)
        return sorted(p.stem for p in self.path.glob("*.csv"))

    def table(self, name: str) -> pd.DataFrame:
        """A table of the run, as the run computed it (e.g. "dm_vs_benchmark")."""
        if name not in self.tables:
            raise KeyError(f"{self.label} has no table {name!r}; it has {self.tables}.")
        if self.held is not None:
            return self.held[name].copy()
        return _read_csv(self.path / f"{name}.csv")

    def in_memory(self) -> "SavedRun":
        """The same run with its tables in memory, so that its folder is not needed."""
        return replace(self, path=None, held={name: self.table(name) for name in self.tables})

    def prices(self) -> pd.DataFrame:
        """
        Daily Open, High, Low and Close from the pinned price file. It must be the one
        the run used: a missing file or another SHA-256 is an error.
        """
        c = self.config
        src = self.record["extra"]["data"]
        prices = snapshot_path(c["TICKER"], c["FULL_DATA_START"], c["FULL_DATA_END"],
                               c.get("DATA_SNAPSHOT_DIR"))
        if not prices.exists():         # load_ohlc would download a new one
            raise FileNotFoundError(f"the price file of this run is not here: {prices}")
        ohlc, info = load_ohlc(c["TICKER"], c["FULL_DATA_START"], c["FULL_DATA_END"],
                               directory=c.get("DATA_SNAPSHOT_DIR"))
        if info["sha256"] != src.get("sha256"):
            raise ValueError(
                f"{prices} is not the price file this run used: its SHA-256 starts with "
                f"{info['sha256'][:12]}, the run recorded {str(src.get('sha256'))[:12]}.")
        return ohlc

    def market_data(self, extra_proxies=()) -> PreparedSeries:
        """
        Returns and variance proxies, rebuilt from `prices()` with this run's settings:
        `.returns`, `.proxies[name]`, `.roll_days`.

        For scoring against something else than the run did, e.g.
        `rescore(run.results, run.market_data().proxies["squared"], "squared")`.
        `extra_proxies` adds names from PROXY_REGISTRY.
        """
        return prepare_from_settings(self.config, self.prices(), extra_proxies)

    def describe(self) -> str:
        """A few lines that say what the run is."""
        r, c, p = self.record, self.config, self.record["provenance"]
        window = c.get("WINDOW_TYPE", "?")
        if c.get("WINDOW_SIZE"):
            window += f" ({c['WINDOW_SIZE']} days)"
        lines = [
            f"{self.market} ({self.ticker}), {self.label}: {r['n_models']} models, "
            f"{r['n_test']} test days {r['test_period'][0]} -> {r['test_period'][1]}",
            f"  scored on {r['proxy']}  |  contract rolls: {c.get('ROLL_HANDLING', '?')}  |  "
            f"{window} window, re-estimated every {c.get('REFIT_EVERY', '?')} days",
            f"  run {p['timestamp_utc'][:16].replace('T', ' ')} UTC with code "
            f"{(p.get('git_commit') or 'unknown')[:7]}  |  "
            f"{_relative(self.path) if self.path else 'not saved'}",
        ]
        if c.get("RUN_PURPOSE"):
            lines.insert(1, f"  purpose: {c['RUN_PURPOSE']}")
        return "\n".join(lines)


def _read_record(folder: Path) -> dict:
    record = json.loads((folder / _RECORD).read_text(encoding="utf-8"))
    for key in ("config", "provenance", "extra", "models", "n_test", "proxy"):
        if key not in record:
            raise ValueError(f"{folder / _RECORD} has no {key!r}.")
    return record


def load_run(folder) -> SavedRun:
    """
    Load one run folder (a relative path starts at the repository root).

    The forecasts are read bit for bit and then checked: against the models and
    the number of days in the run record, and by recomputing the run's own
    metrics.csv. A file that was edited, cut short by a sync, or taken from
    another run is an error instead of a silently different table.
    """
    path = resolve_repo_path(folder)
    if not (path / _RECORD).is_file():
        raise FileNotFoundError(
            f"{path} is not a run folder: it has no {_RECORD}. list_runs() shows the saved runs.")
    record = _read_record(path)
    models = record["models"]

    fc = _read_csv(path / "forecasts.csv")
    if list(fc.columns) != ["actual", *models]:
        raise ValueError(f"{path / 'forecasts.csv'} does not hold the models in {_RECORD}.")
    if len(fc) != record["n_test"]:
        raise ValueError(f"{path / 'forecasts.csv'} has {len(fc)} days, {_RECORD} says "
                         f"{record['n_test']}.")
    fc.index = pd.PeriodIndex(fc.index, freq="D", name="date")

    trained_on = record["config"].get("ML_TARGET_PROXY") or record["proxy"]
    results = {
        m: ForecastResult(name=m, forecasts=fc[m], actuals=fc["actual"],
                          proxy=record["proxy"], train_target=trained_on)
        for m in models
    }

    saved = _read_csv(path / "metrics.csv")
    if set(saved.index) != set(models):
        raise ValueError(f"{path / 'metrics.csv'} does not hold the models in {_RECORD}.")
    for m, r in results.items():
        for name, value in r.metrics().items():
            if name in saved.columns and not np.isclose(value, saved.loc[m, name],
                                                        rtol=1e-9, atol=0, equal_nan=True):
                raise ValueError(
                    f"{path}: {name} of {m} is {value!r} from forecasts.csv but "
                    f"{saved.loc[m, name]!r} in metrics.csv; one of the files was changed.")
    groups = saved["group"].to_dict() if "group" in saved.columns else {}
    return SavedRun(path=path, record=record, results=results, groups=groups)


def list_runs(*roots) -> pd.DataFrame:
    """
    Every run saved under experiments/, oldest first. Pass a row's `path` to load_run.
    Other folders can be named instead: list_runs("experiments", "results") adds the
    try-outs. Their `article` is the name of that folder.

    Folders whose name starts with "_" are left out (e.g. _identical_copies), as
    is a run record that cannot be read, with a warning.
    """
    bases = [resolve_repo_path(r) for r in roots or ("experiments",)]
    rows = []
    for base, file in ((b, f) for b in bases for f in sorted(b.rglob(_RECORD))):
        folder = file.parent
        parts = folder.relative_to(base).parts
        if any(p.startswith(("_", ".")) for p in parts):
            continue
        try:
            r = _read_record(folder)
        except (ValueError, OSError) as e:
            warnings.warn(f"skipped {_relative(folder)}: {e}", stacklevel=2)
            continue
        c, p = r["config"], r["provenance"]
        cut = parts.index("results") if "results" in parts else 0
        ticker = c.get("TICKER") or folder.parent.name
        rows.append({
            "article": "/".join(parts[:cut]) or base.name,
            "folder": "/".join(parts[cut + 1:] if "results" in parts else parts),
            "market": MARKET_NAMES.get(ticker, ticker),
            "label": c.get("RUN_LABEL") or "",
            "purpose": c.get("RUN_PURPOSE") or "",
            "run_utc": p["timestamp_utc"][:16].replace("T", " "),
            "code": (p.get("git_commit") or "")[:7],
            "models": len(r["models"]),
            "test_days": r["n_test"],
            "proxy": r["proxy"],
            "rolls": c.get("ROLL_HANDLING"),
            "window": c.get("WINDOW_SIZE") or c.get("WINDOW_TYPE"),
            "path": _relative(folder),
        })
    columns = ["article", "folder", "market", "label", "purpose", "run_utc", "code", "models",
               "test_days", "proxy", "rolls", "window", "path"]
    return (pd.DataFrame(rows, columns=columns)
            .sort_values(["run_utc", "path"]).reset_index(drop=True))


def shared_results(runs) -> list[dict[str, ForecastResult]]:
    """
    The results of each run, cut to what makes the runs comparable: the models that all
    of them have, and the test days that all runs of the same market have.

    Without this, a rank among 2 models stands next to a rank among 16, and a mean loss
    over a calm year next to one over a turbulent year.
    """
    runs = list(runs)
    if not runs:
        raise ValueError("there are no runs to compare.")
    models = [m for m in runs[0].results if all(m in run.results for run in runs)]
    if not models:
        raise ValueError("these runs have no model in common.")
    days = {}
    for run in runs:
        index = run.results[models[0]].forecasts.index
        days[run.ticker] = days.get(run.ticker, index).intersection(index)
    for ticker, index in days.items():
        if not len(index):
            raise ValueError(f"the {MARKET_NAMES.get(ticker, ticker)} runs have no test day in common.")
    return [{m: replace(run.results[m], forecasts=run.results[m].forecasts[days[run.ticker]],
                        actuals=run.results[m].actuals[days[run.ticker]]) for m in models}
            for run in runs]


def run_names(runs) -> list[str]:
    """"Brent, main" for each run; runs that would share a name get their folder's name."""
    names = [f"{run.market}, {run.label}" for run in runs]
    return [f"{run.market}, {run.path.name}" if names.count(name) > 1 and run.path else name
            for name, run in zip(names, runs)]


def _cell(text) -> str:
    return str(text).replace("|", "/").replace("\n", " ").strip()


def update_run_index(readme="experiments/README.md", root="experiments") -> dict:
    """
    Bring the table of kept runs in `readme` up to date with the runs on disk.

    New runs are added at the end. "What it is" and "Notebook" belong to you:
    text already in the table is kept. For a new run, "What it is" is taken from
    the notebook setting RUN_PURPOSE, if there is one. Rows whose folder is not on
    this computer stay as they are, because results are not in git.

    Returns {"added", "purpose_missing", "not_on_this_computer"}: lists of folders.
    """
    file = resolve_repo_path(readme)
    text = file.read_text(encoding="utf-8")
    if text.count(_INDEX_START) != 1 or text.count(_INDEX_END) != 1:
        raise ValueError(f"{file} needs the lines {_INDEX_START!r} and {_INDEX_END!r} once each.")
    before, rest = text.split(_INDEX_START)
    old, after = rest.split(_INDEX_END)

    table: dict[tuple[str, str], dict] = {}
    for line in old.strip().splitlines()[2:]:             # after header and ruler
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(cells) != len(_INDEX_COLUMNS):
            raise ValueError(f"{file}: this row of the run table has {len(cells)} cells "
                             f"instead of {len(_INDEX_COLUMNS)}: {line}")
        row = dict(zip(_INDEX_COLUMNS, cells))
        table[(row["Article"].strip("`"), row["Run folder"].strip("`"))] = row

    on_disk, added = set(), []
    for run in list_runs(root).itertuples():
        key = (run.article, run.folder)
        on_disk.add(key)
        if key not in table:
            added.append(run.path)
        known = table.get(key, {})
        what = known.get("What it is", "")
        if what in ("", _NO_PURPOSE):
            what = _cell(run.purpose) or _NO_PURPOSE
        table[key] = {
            "Article": f"`{run.article}`", "Run folder": f"`{run.folder}`", "Market": run.market,
            "What it is": what, "Notebook": known.get("Notebook", ""),
            "Code": run.code, "Models": run.models, "Test days": run.test_days,
        }

    lines = ["| " + " | ".join(_INDEX_COLUMNS) + " |", "|" + "---|" * len(_INDEX_COLUMNS)]
    lines += ["| " + " | ".join(str(row[c]) for c in _INDEX_COLUMNS) + " |"
              for row in table.values()]
    new = f"{before}{_INDEX_START}\n" + "\n".join(lines) + f"\n{_INDEX_END}{after}"
    if new != text:
        file.write_text(new, encoding="utf-8")
    name = lambda key: f"{key[0]}/results/{key[1]}" if key[0] else key[1]
    return {
        "added": added,
        "purpose_missing": [name(k) for k, row in table.items() if row["What it is"] == _NO_PURPOSE],
        "not_on_this_computer": [name(k) for k in table if k not in on_disk],
    }
