"""Szenario: verallgemeinerte Zuordnung (GAP) als Lieferverkehr. Alle Daten sind erfunden (SplitMix64 mit festem Zufalls-Seed).

n Fahrten sind auf m Fahrzeuge zu verteilen: c[i, j] Kosten, a[i, j] Verbrauch an Fahrzeugkapazität (beides Rechenwerte, keine Euro oder Stunden),
b[i] Kapazität des Fahrzeugs i (ganzzahlig). Jede Fahrt fährt genau ein Fahrzeug, kein Fahrzeug überschreitet seine Kapazität, die Kosten sind zu minimieren.

Zwei Familien wie die GAP-Typen C und D bei Yagiura, Ibaraki und Glover (2006, Abschnitt 2.2); nicht mit den Dateien der OR-Library verglichen:
  Typ C: Verbrauch a in U[5, 25], Kosten c in U[10, 50], beide unabhängig.
  Typ D: Verbrauch a in U[1, 100], Kosten c = 111 - a + U[-10, 10]: wer wenig verbraucht, kostet viel (Kosten gegenläufig zum Verbrauch).
Kapazität b_i = floor(kap / 100 * Summe_j a_ij / m), der Regler heißt „Kapazität in % der mittleren Last“ (größer = lockerer).

Die Modulnamen der Linie sind absichtlich eigenständig (keine Imports aus anderen Demos der Linie): dieses Modul, `lgh_rng.py`, `lgh_check.py` und die Rucksack-DP
in `lgh_algorithm.py` haben Kopier-Tests (tests/test_copies.py)."""

from dataclasses import dataclass

import numpy as np

from lgh_rng import SplitMix64

TYPEN = ("C", "D")
# Rollen der Zufalls-Seeds: Abstimmen und Messen sind getrennt (10^8 auseinander), ebenso die Kontrollen.
ROLLE = {"hand": 7_000_000_000, "abstimmen": 7_100_000_000, "messen": 7_200_000_000, "budget": 7_300_000_000, "h8": 7_400_000_000}


def seed_of(rolle: str, typ: str, n: int, m: int, kap: int, rep: int) -> int:
    """Zufalls-Seed je Rolle, Typ, Größe, Kapazität (Vielfaches von 10) und Wiederholung (< 50); verschiedene Rollen erzeugen nie dieselbe Instanz."""
    assert 0 <= rep < 50 and n < 1000 and m < 100 and kap % 10 == 0 and 70 <= kap <= 120
    return ROLLE[rolle] + (n * 100 + m) * 1000 + (500 if typ == "D" else 0) + 50 * ((kap - 70) // 10) + rep


@dataclass(frozen=True)
class Inst:
    """Eine Instanz: Kosten c, Verbrauch a (je m mal n, ganzzahlig), Kapazität b (m). Nur gelesen, nie verändert."""

    c: np.ndarray
    a: np.ndarray
    b: np.ndarray
    name: str = ""

    @property
    def m(self) -> int:
        return int(self.c.shape[0])

    @property
    def n(self) -> int:
        return int(self.c.shape[1])

    @property
    def cbar(self) -> float:
        """Mittlere Kosten über alle Fahrt-Fahrzeug-Paare (Skala der Strafen und der Störungen)."""
        return float(self.c.mean())


def make_inst(c, a, b, name: str = "") -> Inst:
    return Inst(np.asarray(c, dtype=np.int64), np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64), name)


def make_instance(typ: str, n: int, m: int, seed: int, kap: int) -> Inst:
    """Deterministisch aus (typ, n, m, seed, kap): gleiche Eingabe, gleiche Instanz (auf jeder Plattform, `below` braucht keine C-Bibliothek)."""
    if typ not in TYPEN:
        raise ValueError(typ)
    r = SplitMix64(seed)
    a = np.zeros((m, n), dtype=np.int64)
    c = np.zeros((m, n), dtype=np.int64)
    for i in range(m):
        for j in range(n):
            if typ == "C":
                a[i, j] = 5 + r.below(21)
                c[i, j] = 10 + r.below(41)
            else:
                a[i, j] = 1 + r.below(100)
                c[i, j] = 111 - int(a[i, j]) + int(r.below(21)) - 10
    b = (kap * a.sum(axis=1)) // (100 * m)
    return Inst(c, a, b, f"{typ}-{n}x{m}-K{kap}-s{seed}")
