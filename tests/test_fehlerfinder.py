"""Fehlerfinder: fünf eingebaute Fehler, die die Tests dieser Demo finden müssen (keine Mutationstests der ganzen Datei: je Fehlerklasse eine kleine Fehlerfassung und der Nachweis,
dass die Prüfungen sie von der richtigen Fassung unterscheiden).

1. Rucksack mit zu großer Kapazität (cap + 1).
2. Ergänzung auf das billigste Fahrzeug ohne Kapazitätsprüfung.
3. Vorzeichen des Schritts vertauscht (λ − t·g statt λ + t·g).
4. Zensierte Läufe als Zeit = Limit gezählt (statt als zensiert).
5. Zulässigkeitsprüfung, die nur die Kosten ansieht."""

import numpy as np

import lgh_algorithm as A
import lgh_evaluation as ev
from helpers import brute_rucksack
from lgh_check import check_feasible, cost_of
from lgh_scenario import make_inst, make_instance


def _rucksack_stimmt(fn) -> bool:
    rng = np.random.default_rng(5)
    for _ in range(60):
        n = int(rng.integers(1, 8))
        cost = rng.integers(-20, 10, size=n).astype(float)
        a = rng.integers(1, 10, size=n)
        cap = int(rng.integers(0, 25))
        v, items = fn(cost, a, cap)
        if abs(v - brute_rucksack(cost, a, cap)) > 1e-9 or a[items].sum() > cap:
            return False
    return True


def test_fehler_1_zu_grosse_rucksackkapazitaet_wird_gefunden():
    def fehlerhaft(cost, a, cap):
        return A.rucksack(cost, a, cap + 1)

    assert _rucksack_stimmt(A.rucksack) and not _rucksack_stimmt(fehlerhaft)


def test_fehler_2_ergaenzung_ohne_kapazitaetspruefung_wird_gefunden():
    inst = make_instance("C", 20, 4, 3, 80)

    def fehlerhaft(inst):
        return np.argmin(inst.c, axis=0)                      # jede Fahrt auf ihr billigstes Fahrzeug, Kapazität ignoriert

    asg, ok = A.greedy(inst)
    assert ok and check_feasible(inst, asg)
    schlecht = fehlerhaft(inst)
    assert not check_feasible(inst, schlecht)                 # der unabhängige Prüfer lehnt die fehlerhafte Fassung ab
    assert cost_of(inst, schlecht) < cost_of(inst, asg)       # sie sähe „billiger“ aus: ohne Prüfer würde sie gewinnen


def test_fehler_3_vertauschtes_vorzeichen_des_schritts_wird_gefunden():
    inst = make_instance("C", 20, 4, 3, 80)

    def aufstieg(vorzeichen, schritte=40):
        lam = np.min(inst.c, axis=0).astype(float)
        ub = cost_of(inst, A.greedy(inst)[0])
        best, theta = -np.inf, 2.0
        for _ in range(schritte):
            L, X = A.dual_eval(inst, lam)
            best = max(best, L)
            g = 1.0 - X.sum(axis=0)
            gg = float(g @ g)
            if gg == 0:
                break
            lam = lam + vorzeichen * theta * max(ub - L, 1e-6) / gg * g
            theta *= 0.97
        return best

    L0 = A.dual_eval(inst, np.min(inst.c, axis=0).astype(float))[0]
    richtig, falsch = aufstieg(+1.0), aufstieg(-1.0)
    assert richtig > L0 + 5.0                                 # der Aufstieg verbessert die Schranke deutlich
    assert falsch <= L0 + 1e-9 or falsch < richtig - 5.0      # mit vertauschtem Vorzeichen bleibt er bei L0 oder liegt weit darunter
    assert A.subgradient(inst, max_iter=40)["bestL"] > L0 + 5.0   # und die Demo selbst steigt


def test_fehler_4_zensierte_laeufe_als_limit_gezaehlt_werden_gefunden():
    zeiten = [1.0, 2.0, None, None, None]                     # drei von fünf Läufen erreichen das Optimum nicht innerhalb des Limits

    def fehlerhaft(zeiten, limit):
        t = sorted(limit if x is None else x for x in zeiten)
        return t[len(t) // 2]

    med, erreicht, zens = ev.zaehle_zeit_bis_optimum(zeiten, 30.0)
    assert med is None and (erreicht, zens) == (2, 3)         # kein Median der Gesamtheit erfunden
    assert fehlerhaft(zeiten, 30.0) == 30.0                   # die fehlerhafte Fassung nennt „30 s“, als wäre das gemessen
    assert ev.median_der_erreichenden(zeiten) == 1.5          # die ehrliche Zahl steht daneben (mit dem Anteil 2 von 5)


def test_fehler_5_pruefer_der_nur_kosten_ansieht_wird_gefunden():
    inst = make_inst([[1, 1], [1, 1]], [[5, 5], [5, 5]], [5, 5])
    zu_voll = [0, 0]                                          # beide Fahrten auf Fahrzeug 0: Verbrauch 10 > 5, Kosten 2
    unvollstaendig = [0, -1]                                  # Fahrt 1 nicht zugeordnet
    assert not check_feasible(inst, zu_voll) and not check_feasible(inst, unvollstaendig)
    assert check_feasible(inst, [0, 1])

    def nur_kosten(inst, asg):
        return cost_of(inst, asg) >= 0

    assert nur_kosten(inst, zu_voll)                          # die fehlerhafte Fassung ließe die Überladung durch
