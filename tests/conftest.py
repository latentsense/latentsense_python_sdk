from pathlib import Path

import pytest

LIVE_DIR = Path(__file__).parent / "live"


def pytest_addoption(parser):
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="Run tests marked live. They call the real API and spend money.",
    )


def pytest_ignore_collect(collection_path, config):
    # The live module loads .env at import time, so skipping its tests isn't
    # enough: it must not be imported at all unless live tests were asked for.
    if config.getoption("--run-live"):
        return None
    if collection_path == LIVE_DIR or LIVE_DIR in collection_path.parents:
        return True
    return None


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-live"):
        return
    skip_live = pytest.mark.skip(reason="live test; pass --run-live to run it")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
