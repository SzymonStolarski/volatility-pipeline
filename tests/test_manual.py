"""
Tests for the description of the settings (experiment/reference.py, explain, SETTINGS.md).

What must hold: nothing is undescribed, the manual shows what the code does now, and its
examples work. Whether a description is right can only be judged by reading it.
"""
import re

import pytest

import volatility_pipeline.experiment as experiment
from volatility_pipeline.data import repo_root
from volatility_pipeline.experiment import A1, differences, explain, model_names, settings
from volatility_pipeline.experiment.manual import MANUAL, _anchor, _option_lists, manual_text
from volatility_pipeline.experiment.reference import REFERENCE, TOPICS, _options
from volatility_pipeline.experiment.settings import FOLLOWS, RUN_SETTINGS

UPDATE = 'python -c "from volatility_pipeline.experiment import update_manual; update_manual()"'


@pytest.fixture(scope="module")
def manual() -> str:
    return (repo_root() / MANUAL).read_text(encoding="utf-8")


def test_every_setting_is_described_once():
    assert set(REFERENCE) == set(A1) | set(RUN_SETTINGS), (
        "describe the setting in volatility_pipeline/experiment/reference.py")
    assert sum(map(len, TOPICS.values())) == len(REFERENCE)


def test_every_option_has_a_meaning():
    missing = [f"{name}: {value!r}" for name, s in REFERENCE.items()
               for _, options in _option_lists(s) for value, meaning in options.items() if not meaning]
    assert not missing, f"options without a meaning in reference.py: {missing}"
    # This is how an option added to the code gets here
    assert _options(("old", "new"), {"old": "Known."}) == {"old": "Known.", "new": ""}


def test_every_setting_says_what_it_accepts():
    for name, s in REFERENCE.items():
        assert s.options or s.parts or (s.kind and (s.valid or s.problem)), name
        assert set(s.related) | set(s.only_with[:1]) <= set(REFERENCE) - {name}, name
    assert {source for source, _ in FOLLOWS.values()} | set(FOLLOWS) <= set(REFERENCE)


def test_the_manual_is_up_to_date(manual):
    assert manual_text(manual) == manual, f"run: {UPDATE}"


def test_the_links_in_the_manual_work(manual):
    text = re.sub(r"```.*?```", "", manual, flags=re.S)
    headings = {_anchor(h) for h in re.findall(r"^#+ (.+)$", text, flags=re.M)}
    links = set(re.findall(r"\]\((#[^)]+)\)", text))
    assert links and links <= headings, links - headings


def test_the_examples_in_the_manual_work(manual, monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(experiment, "run_experiment", lambda c, **kw: ran.append(settings(c)))
    monkeypatch.setattr(experiment, "update_manual", lambda: None)
    blocks = re.findall(r"```python\n(.*?)```", manual, flags=re.S)
    namespace, scenarios = {}, []
    for block in blocks:
        namespace.pop("c", None) if "c = " in block else None
        exec(block, namespace)
        scenarios += [namespace["c"]] if "c = " in block else []
    assert len(ran) == 2 and ran[0]["RUN_LABEL"] == "try-out"
    for c in [*scenarios, *namespace["SETUPS"], namespace["main"], namespace["robust"]]:
        assert c["DM_BENCHMARK"] in model_names(c), c["RUN_LABEL"]
    # The template names every setting, with the value a run gets anyway.
    template, c = blocks[-1], scenarios[-1]
    assert all(re.search(rf"\b{name}=", template) for name in REFERENCE)
    assert differences(c) == {} and c["RUN_LABEL"] == "my-scenario"
    # Each of its three blocks can be used in the call
    exec(template, alone := {})                         # copied into an empty notebook
    assert alone["c"] == c
    made = {}
    for block in ("standard_search", "own_search", "no_search"):
        assert f"**{block}" in template
        made[block] = settings(A1, **namespace[block])
    assert made["standard_search"] == settings(A1)
    for group in ("XGB_STANDALONE", "XGB_HYBRID", "LSTM_STANDALONE", "LSTM_HYBRID"):
        assert made["own_search"][f"{group}_SEARCH_SPACE"] != A1[f"{group}_SEARCH_SPACE"]
        assert made["no_search"][f"{group}_TUNE"] == "never"
    assert list(made["no_search"]["XGB_STANDALONE_PARAMS"]) == list(A1["XGB_STANDALONE_SEARCH_SPACE"])


def test_explain_shows_one_setting(capsys):
    explain("variance_proxy")
    text = capsys.readouterr().out
    for value, meaning in REFERENCE["VARIANCE_PROXY"].options.items():
        assert f'"{value}"' in text and meaning[:30] in text
    assert "In this scenario" not in text
    explain("VARIANCE_PROXY", settings(A1, VARIANCE_PROXY="squared"))
    assert 'In this scenario:  "squared"' in capsys.readouterr().out
    explain("LSTM_STANDALONE_LOOKBACK")
    assert "the value of ML_N_LAGS" in capsys.readouterr().out
    explain("ML_N_LAGS")                                # also those that follow a follower
    text = " ".join(capsys.readouterr().out.split())
    assert "Also changes, unless set themselves: XGB_STANDALONE_N_LAGS, XGB_HYBRID_N_LAGS," in text
    explain("WINDOW_SIZE")
    assert 'only with WINDOW_TYPE = "sliding"' in capsys.readouterr().out
    explain("LSTM_STANDALONE_HIDDEN_SIZE")
    assert 'Used when LSTM_STANDALONE_TUNE is "never"' in capsys.readouterr().out
    explain("XGB_STANDALONE_SEARCH_SPACE")
    text = capsys.readouterr().out
    assert all(f"\n    {name} " in text for name in A1["XGB_STANDALONE_SEARCH_SPACE"])


def test_explain_lists_and_searches(capsys):
    explain()
    text = capsys.readouterr().out
    assert all(name in text for name in REFERENCE) and all(topic in text for topic in TOPICS)
    explain("roll")
    text = capsys.readouterr().out
    assert "ROLL_HANDLING" in text and "DM_ALPHA" not in text
    explain(c=settings(A1, ML_N_LAGS=20))
    marked = re.findall(r"^\* ([A-Z_]+) ", capsys.readouterr().out, flags=re.M)
    assert marked == ["ML_N_LAGS", "XGB_STANDALONE_N_LAGS", "XGB_HYBRID_N_LAGS",
                      "LSTM_STANDALONE_LOOKBACK", "LSTM_HYBRID_LOOKBACK"]
    with pytest.raises(ValueError, match="Did you mean VARIANCE_PROXY"):
        explain("VARIANCE_PROXI")


def test_an_error_names_the_options_and_where_to_read_more():
    with pytest.raises(ValueError, match=r"'squared'.*explain\(\"VARIANCE_PROXY\"\)"):
        settings(A1, VARIANCE_PROXY="gk")
