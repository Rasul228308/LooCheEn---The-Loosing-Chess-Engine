import os
import sys

import pytest


@pytest.fixture(autouse=True)
def _set_project_root(monkeypatch):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    monkeypatch.chdir(root)
    if root not in sys.path:
        sys.path.insert(0, root)
