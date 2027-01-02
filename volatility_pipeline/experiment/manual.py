"""
The settings explained, for a notebook and as a document.

    explain         what a setting means, its options, and the value a scenario gives it
    update_manual   rewrite the reference part of SETTINGS.md

Both show the entries of reference.py; nothing about a setting is written here.
"""
from __future__ import annotations

import re
import textwrap
from typing import Mapping

from ..data import repo_root
from ..models import LSTM_HYPERPARAMETERS, XGB_HYPERPARAMETERS
from ..models.xgb_models import _DEFAULT_XGB_PARAMS
from .reference import REFERENCE, TOPICS, Setting, _is_number
from .settings import A1, FOLLOWS, RUN_SETTINGS, unknown_setting

MANUAL = "SETTINGS.md"
_START = "<!-- reference:start (written by update_manual, from volatility_pipeline/experiment/reference.py) -->"
_END = "<!-- reference:end -->"
_CHOICES = {name for name, h in LSTM_HYPERPARAMETERS.items() if h.choices}
_START_VALUES = {**A1, **RUN_SETTINGS}


def _code(value) -> str:
    """A value as you would type it: text in double quotes, lists in square brackets."""
    def item(v):
        if isinstance(v, str):
            return '"' + v.replace('"', '\\"') + '"'
        if isinstance(v, Mapping):
            return "{" + ", ".join(f"{item(k)}: " + (_code(x) if k not in _CHOICES else
                                                    f"[{', '.join(map(item, x))}]")
                                   for k, x in v.items()) + "}"
        return f"({', '.join(map(item, v))})" if isinstance(v, tuple) else repr(v)
    is_list = isinstance(value, tuple) and not (value and _is_number(value[0]))
    return f"[{', '.join(map(item, value))}]" if is_list else item(value)


def _unset(name: str, link=str, code=str) -> str:
    """What a scenario gets when it does not name this setting; `link`, `code` as in _notes."""
    value = code(_code(_START_VALUES[name]))
    if name not in FOLLOWS:
        return value
    source, rule = FOLLOWS[name]
    return (f"the value of {link(source)}" if rule(source) == source else
            f"{value}, or {code(_code(rule(None)))} when {link(source)} is {code('None')}")


def _followers(name: str) -> list[str]:
    """The settings that change together with this one, also through another one."""
    direct = [follower for follower, (source, _) in FOLLOWS.items() if source == name]
    return [f for d in direct for f in (d, *_followers(d))]


# ---------------------------------------------------------------------------
# In a notebook
# ---------------------------------------------------------------------------

def explain(name: str = "", c: Mapping | None = None) -> None:
    """
    Show what a setting means and which values it can have.

        explain()                         all settings by topic, one line each
        explain("VARIANCE_PROXY")         everything about one setting
        explain("proxy")                  the settings whose name or text has this word
        explain("VARIANCE_PROXY", c)      also its value in the scenario `c`
        explain(c=c)                      all values of `c`; * marks those that are not A1's
    """
    if name.upper() in REFERENCE:
        print(_one(name.upper(), c))
        return
    word = name.lower()
    found = {topic: [n for n, s in entries.items() if word in f"{n} {s.what} {s.more}".lower()]
             for topic, entries in TOPICS.items()}
    if not any(found.values()):
        raise unknown_setting(name)
    print(_overview(found, c))


def _overview(found: Mapping, c: Mapping | None) -> str:
    lines = []
    for topic, names in found.items():
        if names:
            lines += ["", topic]
        for name in names:
            value = _START_VALUES[name] if c is None else c[name]
            changed = "*" if c is not None and value != _START_VALUES[name] else " "
            lines.append(f"{changed} {name:<29} {textwrap.shorten(_code(value), 27, placeholder=' ...'):<27} "
                         f"{REFERENCE[name].what}")
    what = ("The values are those you get without naming the setting." if c is None else
            "* marks the values that differ from A1's.")
    return "\n".join(lines[1:] + ["", f'{what} explain("NAME") shows the options.'])


def _one(name: str, c: Mapping | None) -> str:
    s = REFERENCE[name]
    wrap = lambda text, indent="  ": textwrap.fill(
        text, 96, initial_indent=indent, subsequent_indent=indent)
    lines = [name, wrap(s.what), *([wrap(s.more)] if s.more else []), ""]
    if c is not None:
        lines += [f"  In this scenario:  {_code(c[name])}"]
    lines += [textwrap.fill(line, 110, initial_indent="  ", subsequent_indent="    ")
              for line in (f"If you leave it out:  {_unset(name)}", *_notes(name))]
    for title, options in _option_lists(s):
        lines += ["", f"  {title}:"]
        shown = {v: v if s.entries else _code(v) for v in options}
        width = max(map(len, shown.values()))
        for value, meaning in options.items():
            first = f"    {shown[value]:<{width}}  "
            lines.append(textwrap.fill(meaning, 110, initial_indent=first,
                                       subsequent_indent=" " * len(first)))
    return "\n".join(lines)


def _option_lists(s: Setting) -> list[tuple[str, Mapping]]:
    """(title, {value: meaning}) for each list of options to show."""
    if s.parts:
        return [(part.capitalize(), options) for part, options in s.parts.items()]
    if s.entries:
        return [("Hyperparameter", s.entries)]
    return [("A list of these" if s.many else "Options", s.options)] if s.options else []


def _notes(name: str, link=str, code=str, text=str) -> list[str]:
    """Everything but the options. `link` is applied to names of settings, `code` to values."""
    s, out = REFERENCE[name], []
    if _followers(name):
        out.append(f"Also changes, unless set themselves: {', '.join(map(link, _followers(name)))}")
    if s.kind:
        out.append(f"{'Or' if s.options else 'Value'}: {text(s.kind)}")
    if s.none:
        out.append(f"{code('None')}: {text(s.none)}")
    if s.parts:
        entry = tuple(next(iter(options)) for options in s.parts.values())
        out.append(f"Example: {code(_code((entry,)))}")
    if s.only_with:
        other, value = s.only_with
        out.append(f"Has an effect only with {link(other)} = {code(_code(value))}")
    if s.hyperparameter:
        out.append(f"Used when {link(s.fixes + '_TUNE')} is {code(_code('never'))}, or when "
                   f"{link(s.fixes + '_SEARCH_SPACE')} leaves out {code(s.hyperparameter)}")
    if s.related:
        out.append("See also: " + ", ".join(map(link, s.related)))
    return out


# ---------------------------------------------------------------------------
# As a document
# ---------------------------------------------------------------------------

def _anchor(title: str) -> str:
    """The link GitHub and VS Code give a heading."""
    return "#" + "".join(ch for ch in title.lower().replace(" ", "-") if ch.isalnum() or ch in "-_")


#: What is code in a description: dicts, text values, names of settings, files and functions.
_CODE = re.compile(r'''\{.*?\} | "[^"]*" | \w+(?:/\w+)+\.\w+ | \b_\w+
                       | [A-Z]+(?:_[A-Z]+)+ (?: =(?:"[^"]*"|\[\]|\w+) )? | \w+\(\w*\)''', re.X)


def _marked(text: str) -> str:
    return _CODE.sub(lambda m: f"`{m[0]}`", text)


def _reference() -> str:
    """A list of contents and a section for every setting."""
    link = lambda name: f"[`{name}`]({_anchor(name)})"
    code = lambda text: f"`{text}`"
    out = ["| Topic | Settings |", "|---|---|"]
    out += [f"| [{topic}]({_anchor(topic)}) | {', '.join(map(link, entries))} |"
            for topic, entries in TOPICS.items()]
    shown = {}                          # a long list of options is written only where it comes first
    for topic, entries in TOPICS.items():
        out += ["", f"## {topic}"]
        for name, s in entries.items():
            out += ["", f"### {name}", "", f"**{_marked(s.what)}**" + (f" {_marked(s.more)}" if s.more else ""), "",
                    f"- If you leave it out: {_unset(name, link, code)}"]
            out += [f"- {line}" for line in _notes(name, link, code, _marked)]
            tables = []
            for title, options in _option_lists(s):
                first = shown.setdefault(id(options), name)
                if first != name and len(options) > 2:
                    out.append(f"- {title}: the same as for {link(first)}")
                else:
                    tables += ["", f"| {title} | Meaning |", "|---|---|"]
                    tables += [f"| {code(v if s.entries else _code(v))} | {_marked(meaning)} |" for v, meaning in options.items()]
            out += tables
    return "\n".join(out)


#: The groups of hyperparameter settings that the blocks of the template name.
_GROUPS = {"XGB_STANDALONE": "XGB-Standalone; XGB-COMB and the XGB hybrids follow",
           "LSTM_STANDALONE": "LSTM-Standalone; LSTM-COMB and the LSTM hybrids follow"}


def _variants() -> list[tuple[str, str, dict]]:
    """Three ways to set the hyperparameters: (name, what it does, settings)."""
    def full(group, chosen):
        return {f"{group}_{name}": value for name, value in chosen.items()}

    searched = ("TUNE", "N_TRIALS", "SEARCH_SPACE")
    standard = {f"{g}_{name}": A1[f"{g}_{name}"] for g in _GROUPS for name in searched}
    own = full("XGB_STANDALONE", {
        "TUNE": "first", "N_TRIALS": 30,
        "SEARCH_SPACE": {"n_estimators": (100, 400), "max_depth": (2, 4), "learning_rate": (0.01, 0.1)},
        "PARAMS": {"min_child_weight": 10}})
    own |= full("LSTM_STANDALONE", {
        "TUNE": "first", "N_TRIALS": 30,
        "SEARCH_SPACE": {"hidden_size": (16, 32), "lr": (0.0005, 0.005)},
        "NUM_LAYERS": 1, "DROPOUT": 0.1, "BATCH_SIZE": 64})
    fixed = full("XGB_STANDALONE", {
        "TUNE": "never", "PARAMS": {h: _DEFAULT_XGB_PARAMS[h] for h in XGB_HYPERPARAMETERS}})
    fixed |= full("LSTM_STANDALONE", {
        "TUNE": "never", **{h.upper(): A1[f"LSTM_STANDALONE_{h.upper()}"] for h in LSTM_HYPERPARAMETERS}})

    return [
        ("standard_search", "Optuna searches all hyperparameters, in the standard ranges.", standard),
        ("own_search", "Optuna searches only what you list. The rest is fixed, by you or at the package's value.", own),
        ("no_search", "No Optuna: every value is yours. These are the package's, as a start.", fixed)]


def _lines(name: str, value, comment: str = "") -> list[str]:
    """One setting of the template. Lines break between the entries of a list, not inside one."""
    text = f"{name}={_code(value)},".replace(" ", "\0")
    for end in ("),", "],") if "(" in text else (",",):
        text = text.replace(end + "\0", end + " ")
    lines = textwrap.wrap(text, 92, break_on_hyphens=False, initial_indent="    ",
                          subsequent_indent=" " * (len(name) + 6))
    return [*lines[:-1], lines[-1] + (f"  # {comment}" if comment else "")]


def _template() -> str:
    """Every setting in one call, with the value a run gets without naming it."""
    variants = _variants()
    lines = ["from volatility_pipeline.experiment import A1, settings", "",
             "# 1. How the hyperparameters of XGB and LSTM are set. Keep one of the three blocks."]
    for name, what, chosen in variants:
        lines += ["", f"# {what}", f"{name} = dict("]
        for group, models in _GROUPS.items():
            lines.append(f"    # {models}")
            searched = chosen.get(f"{group}_SEARCH_SPACE", {})
            for setting in (n for n in chosen if n.startswith(group + "_")):
                comment = ""
                if setting.endswith("_TUNE") and searched:
                    comment = 'or "always"'
                elif name == "own_search" and setting.endswith("_SEARCH_SPACE"):
                    comment = "searched"
                elif name == "own_search" and not setting.endswith("_N_TRIALS"):
                    comment = "fixed"
                lines += _lines(setting, chosen[setting], comment)
        lines.append(")")

    in_variants = {setting for _, _, chosen in variants for setting in chosen}
    first, *others = [name for name, _, _ in variants]
    lines += ["", "# 2. The scenario", "c = settings(A1,"]
    for topic, entries in TOPICS.items():
        lines += ["", f"    # {topic}"]
        for name, s in entries.items():
            if name in in_variants:
                continue
            if name in FOLLOWS:
                lines.append(f"    # {name}=...,  # follows {FOLLOWS[name][0]}")
                continue
            value = {"TICKER": "BZ=F", "RUN_LABEL": "my-scenario"}.get(name, _START_VALUES[name])
            options = [] if s.many or s.parts else [_code(v) for v in s.options or () if v != value]
            lines += _lines(name, value, f"or {len(options)} others, see {name}" if len(options) > 3
                            else f"or {', '.join(options)}" if options else "")
        if topic == "Machine learning: all models":
            lines += ["", "    # Hyperparameters: one of the blocks above",
                      f"    **{first},  # or {', or '.join(f'**{n}' for n in others)}"]
    return "\n".join(["```python", *lines, ")", "```"]).replace("\0", " ")


def manual_text(old: str) -> str:
    """The manual `old` with its reference part as reference.py has it now."""
    before, rest = old.split(_START)
    after = rest.split(_END)[1]
    return (f"{before}{_START}\n\n{_reference()}\n\n## Template with every setting\n\n"
            f"Copy it, keep one of the three blocks at the top, and delete the lines you do not "
            f"change.\nTo switch to another block, change the name after `**` in the call.\n\n"
            f"{_template()}\n\n{_END}{after}")


def update_manual() -> bool:
    """
    Rewrite the reference part of SETTINGS.md after a change in reference.py or A1. The
    guide above it is written by hand and stays. Returns whether the file changed.
    """
    path = repo_root() / MANUAL
    old = path.read_text(encoding="utf-8")
    new = manual_text(old)
    path.write_text(new, encoding="utf-8")
    return new != old
