import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Show blanks that are not filled in yet as skipped rather than failed."""
    try:
        return (yield)
    except Exception as e:
        # Blanks inside a spawned process arrive as text within another exception.
        blank = re.search(r"BLANK \d+: \w+", str(e))
        if blank and "NotImplementedError" in f"{type(e).__name__} {e}":
            pytest.skip(blank.group())
        raise
