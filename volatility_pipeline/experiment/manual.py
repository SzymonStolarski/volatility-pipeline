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
from ..models import LSTM_HYPERPARAMETERS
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
            lines.append(f"{changed} {name:<21} {textwrap.shorten(_code(value), 27, placeholder=' ...'):<27} "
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
              for line in (f"If you leave it out:  {_unset(name)}", *_notes(s))]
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


def _notes(s: Setting, link=str, code=str, text=str) -> list[str]:
    """Everything but the options. `link` is applied to names of settings, `code` to values."""
    out = []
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
            out += [f"- {line}" for line in _notes(s, link, code, _marked)]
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


def _template() -> str:
    """Every setting in one call, with the value a run gets without naming it."""
    lines = ["c = settings(A1,"]
    for topic, entries in TOPICS.items():
        lines += ["", f"    # {topic}"]
        for name, s in entries.items():
            if name in FOLLOWS:
                lines.append(f"    # {name}=...,  # follows {FOLLOWS[name][0]}")
                continue
            value = {"TICKER": "BZ=F", "RUN_LABEL": "my-scenario"}.get(name, _START_VALUES[name])
            others = [] if s.many or s.parts else [_code(v) for v in s.options or () if v != value]
            comment = (f"  # or {len(others)} others, see {name}" if len(others) > 3 else
                       f"  # or {', '.join(others)}" if others else "")
            # Lines break between the entries of a list, not inside one.
            text = f"{name}={_code(value)},".replace(" ", "\0")
            for end in ("),", "],"):
                text = text.replace(end + "\0", end + " ")
            text = textwrap.wrap(text, 92, break_on_hyphens=False, initial_indent="    ",
                                 subsequent_indent=" " * (len(name) + 6))
            lines += [*text[:-1], text[-1] + comment]
    return "\n".join(["```python", *lines, ")", "```"]).replace("\0", " ")


def manual_text(old: str) -> str:
    """The manual `old` with its reference part as reference.py has it now."""
    before, rest = old.split(_START)
    after = rest.split(_END)[1]
    return (f"{before}{_START}\n\n{_reference()}\n\n## Template with every setting\n\n"
            f"Copy it, and delete the lines you do not change.\n\n{_template()}\n\n{_END}{after}")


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
