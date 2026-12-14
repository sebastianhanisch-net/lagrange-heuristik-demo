"""Kopier-Tests: Teile, die die Demos der Linie bewusst getrennt führen (keine Imports zwischen Demos), müssen byte- bzw. quelltextgleich mit ihrer Vorlage bleiben.

* `lgh_rng.py` = `tools/templates/rng_splitmix64_exact.py` des Website-Repos (sha256 unten; ist die Vorlage erreichbar, wird sie zusätzlich verglichen).
* Quelltext-Prüfsummen der Rucksack-Routine (`lgh_algorithm.rucksack`) und der Instanz-Erzeugung (`lgh_scenario.make_instance`): die Hauptsitzung vergleicht sie mit den Nachbardemos der Linie
  (gleiche Typ-C/D-Familie und gleiche DP, siehe ZUSCHNITT §8.2). Die Prüfsumme gilt für den Quelltext der Funktion ohne Zeilenendeleerzeichen."""

import hashlib
import inspect
from pathlib import Path

import lgh_algorithm as A
import lgh_scenario as S

ROOT = Path(__file__).resolve().parent.parent
RNG_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"
RUCKSACK_SHA256 = "11b18cf284f578b60d6c124d12d6bac3e0806373f0a3a616b900eb0593a77eb9"
MAKE_INSTANCE_SHA256 = "d969132139474e28ee0803e2bb3a1f1ac06dd25fca8731df99d8efbd3fce3851"
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def _quelltext_hash(f) -> str:
    src = "\n".join(line.rstrip() for line in inspect.getsource(f).strip().splitlines())
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def test_rng_ist_byteweise_die_vorlage():
    assert hashlib.sha256((ROOT / "lgh_rng.py").read_bytes()).hexdigest() == RNG_SHA256
    if VORLAGE.exists():                                                       # in der CI liegt das Website-Repo nicht daneben
        assert (ROOT / "lgh_rng.py").read_bytes() == VORLAGE.read_bytes()


def test_rucksack_quelltext_hat_die_festgelegte_pruefsumme():
    assert _quelltext_hash(A.rucksack) == RUCKSACK_SHA256


def test_instanz_erzeugung_hat_die_festgelegte_pruefsumme_und_erzeugt_feste_werte():
    assert _quelltext_hash(S.make_instance) == MAKE_INSTANCE_SHA256
    inst = S.make_instance("C", 6, 2, 7000000000, 80)                          # Handwert: Form und Kapazitätsformel
    assert inst.c.shape == (2, 6) and list(inst.b) == [(80 * int(inst.a[i].sum())) // 200 for i in range(2)]
    assert S.make_instance("D", 4, 2, 5, 100).c.max() <= 111 and S.make_instance("C", 5, 2, 1, 100).a.min() >= 5
