"""
What a run shows while it is working.

In a notebook: one table per run that is redrawn in place, with a bar per model. When the
run is finished it folds into a single line, so many setups stay readable. In a script or
a terminal: lines of text.
"""
from __future__ import annotations

import sys
import time
from html import escape

_MUTED = "opacity:.65"
_BAR = ('<div style="width:180px;height:8px;border-radius:4px;background:rgba(128,128,128,.25)">'
        '<div style="width:{:.0f}%;height:8px;border-radius:4px;background:{}"></div></div>')
_RUNNING, _DONE = "#2a78d6", "#1b9e5a"


def duration(seconds: float) -> str:
    """9.8 s, 5:32 min, 1:05:10 h."""
    if seconds < 59.95:
        return f"{seconds:.1f} s"
    minutes, s = divmod(round(seconds), 60)
    hours, m = divmod(minutes, 60)
    return f"{hours}:{m:02d}:{s:02d} h" if hours else f"{m}:{s:02d} min"


def _in_notebook() -> bool:
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython else None
    return hasattr(shell, "kernel")


def progress_view(title: str, names: list[str], loss: str, verbose: bool):
    if not verbose:
        return Silent()
    return NotebookView(title, names, loss) if _in_notebook() else TextView(title)


class Silent:
    """Shows nothing; the other two fill in these methods."""
    on_models = None              # what evaluate_many calls with the progress of the models
    print_models = False          # whether evaluate_many prints a line per finished model

    def __init__(self):
        self.start = time.monotonic()

    def note(self, text): ...
    def step(self, name): ...
    def step_done(self, name, seconds): ...
    def finish(self, text): ...
    def stopped(self, error): ...


class TextView(Silent):
    print_models = True

    def __init__(self, title):
        super().__init__()
        print(title)

    def note(self, text):
        print(f"  {text}")

    def step_done(self, name, seconds):
        print(f"{name}: {duration(seconds)}")

    def finish(self, text):
        print(f"Finished in {duration(time.monotonic() - self.start)}, {text}")


class NotebookView(Silent):
    def __init__(self, title, names, loss, handle=None):
        super().__init__()
        from IPython.display import HTML, display
        self.html, self.title, self.loss = HTML, title, loss
        self.notes, self.steps, self.current = [], [], ""
        self.names, self.days, self.n_days, self.results, self.began = names, {}, 0, {}, {}
        self.handle = handle or display(HTML(""), display_id=True)

    def note(self, text):
        self.notes.append(text)

    def step(self, name):
        self.current = name
        self._draw()

    def step_done(self, name, seconds):
        self.steps.append(f"{name} {duration(seconds)}")

    def on_models(self, days, n_days, results):
        for name, done in days.items():
            if done >= 0:
                self.began.setdefault(name, time.monotonic())
        # A model that only feeds GARCH-EW is shown too, so that nothing runs unseen.
        self.names = list(dict.fromkeys([*self.names, *days]))
        self.days, self.n_days, self.results = days, n_days, dict(results)
        self._draw()

    def finish(self, text):
        took = duration(time.monotonic() - self.start)
        self._show(f"<details><summary><b>{escape(self.title)}</b>: finished in {took}, "
                   f"{escape(text)}</summary>{self._body()}</details>")

    def stopped(self, error):
        what = "stopped" if isinstance(error, KeyboardInterrupt) else f"failed: {error}"
        self._show(f"<b>{escape(self.title)}</b>: {escape(what)}{self._body()}")

    def _draw(self):
        self._show(f"<b>{escape(self.title)}</b>: {escape(self.current)}, "
                   f"{duration(time.monotonic() - self.start)} so far{self._body()}")

    def _show(self, html):
        self.handle.update(self.html(f'<div style="font-size:13px">{html}</div>'))

    def _body(self):
        small = "".join(f'<div style="{_MUTED}">{escape(line)}</div>'
                        for line in [*self.notes, "  ·  ".join(self.steps)] if line)
        if not self.days:
            return small
        head = "".join(f'<th style="text-align:left">{h}</th>'
                       for h in ("Model", "Progress", "", "Time", f"Mean {self.loss.upper()}"))
        return f"{small}<table><tr>{head}</tr>{''.join(map(self._row, self.names))}</table>"

    def _row(self, name):
        done, result = self.days.get(name), self.results.get(name)
        if result is not None:
            seconds = sum(result.meta["seconds"].values())
            cells = [_BAR.format(100, _DONE), "done", duration(seconds),
                     f"{result.loss_series(self.loss).mean():.4f}"]
        elif done is None:                    # GARCH-EW
            cells = ["", "mean of GARCH models", "", ""]
        elif done < 0:
            cells = [_BAR.format(0, _RUNNING), "waiting", "", ""]
        else:
            state = f"{done} of {self.n_days} days" if done else "first estimation"
            cells = [_BAR.format(100 * done / self.n_days, _RUNNING), state,
                     duration(time.monotonic() - self.began[name]), ""]
        return "<tr>" + "".join(f'<td style="text-align:left">{c}</td>'
                                for c in [escape(name), *cells]) + "</tr>"
