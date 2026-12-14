"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lgh_scenario import make_inst  # noqa: E402


@pytest.fixture
def mini():
    """Sechs Fahrten, zwei Fahrzeuge (erfundene Rechenwerte), von Hand gerechnet: Optimum 31, eindeutig (Fahrten 1, 4, 5 auf A, Fahrten 0, 2, 3 auf B)."""
    c = [[8, 5, 8, 4, 7, 9], [6, 6, 3, 1, 8, 5]]
    a = [[4, 4, 2, 4, 5, 1], [3, 1, 3, 1, 5, 5]]
    b = [11, 9]
    return make_inst(c, a, b, "mini")
