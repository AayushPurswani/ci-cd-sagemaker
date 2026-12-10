import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def repo_root(monkeypatch):
    # inference.py reads utils/args.yaml relative to the working directory
    monkeypatch.chdir(ROOT)
    return ROOT
