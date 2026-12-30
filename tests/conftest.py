"""
Options for the A1 guard (test_a1_guard.py), which a normal test run leaves out.

    python -m pytest --a1        normal tests + guard, first 30 test days
    python -m pytest --a1-full   normal tests + guard, every test day of all six runs
"""


def pytest_addoption(parser):
    group = parser.getgroup("A1 guard")
    group.addoption("--a1", action="store_true",
                    help="also check that article A1's results do not change (first 30 test days)")
    group.addoption("--a1-full", action="store_true",
                    help="the same on every test day of all six article runs (slow)")


def pytest_configure(config):
    config.addinivalue_line("markers", "a1_guard: recomputes article A1; needs --a1 or --a1-full")


def _wanted(config) -> bool:
    return config.getoption("--a1") or config.getoption("--a1-full")


def pytest_collection_modifyitems(config, items):
    if _wanted(config):
        return
    guard = [i for i in items if i.get_closest_marker("a1_guard")]
    if guard:
        items[:] = [i for i in items if not i.get_closest_marker("a1_guard")]
        config.hook.pytest_deselected(items=guard)
        config.a1_left_out = True


def pytest_terminal_summary(terminalreporter, config):
    if getattr(config, "a1_left_out", False):
        terminalreporter.write_line(
            "A1 guard not run. Before merging changes to volatility_pipeline/: "
            "python -m pytest --a1")
