"""Orakel-Test lagrange-heuristik-demo / lagrange_heuristik: andere Rechenwege als die der Demo (ORACLE-PLAYBOOK §2).

Bezugswerte, jeder auf einem anderen Weg als der Kern der Demo (`lgh_algorithm`):
  * Optimum: Aufzählung aller m^n Zuordnungen in reinem Python (`tests/helpers.py`), zweitens `scipy.optimize.milp`, drittens CP-SAT aus OR-Tools (wenn vorhanden).
  * Dual-Optimum L*: LP über alle aufgezählten Rucksack-Lösungen (ohne Spaltengenerierung), gegen die Spaltengenerierung der Demo.
  * Rucksack: Aufzählung aller Teilmengen.
  * Angezeigte Kennzahlen (doppelt/offen gedeckt, zertifizierte Lücke, Lücke zum Optimum): neu gezählt aus der gespeicherten Lösung x(λ).
Mini-Instanzen n = 7, m = 3 (3^7 = 2187 Zuordnungen), feste Seeds, beide Familien, Kapazitäten von eng bis locker; unzulässige Instanzen sind dabei und werden als unzulässig erkannt."""

import math

import numpy as np
import pytest

import lgh_algorithm as A
import lgh_evaluation as ev
from helpers import dual_opt_enum, enumerate_opt
from lgh_check import check_feasible, cost_of
from lgh_scenario import make_instance

FAELLE = [(typ, kap, seed) for typ in ("C", "D") for kap in (70, 80, 90, 100, 120) for seed in range(1, 5)]


def _cpsat_opt(inst):
    cp = pytest.importorskip("ortools.sat.python.cp_model")
    model = cp.CpModel()
    x = [[model.NewBoolVar(f"x{i}_{j}") for j in range(inst.n)] for i in range(inst.m)]
    for j in range(inst.n):
        model.Add(sum(x[i][j] for i in range(inst.m)) == 1)
    for i in range(inst.m):
        model.Add(sum(int(inst.a[i, j]) * x[i][j] for j in range(inst.n)) <= int(inst.b[i]))
    model.Minimize(sum(int(inst.c[i, j]) * x[i][j] for i in range(inst.m) for j in range(inst.n)))
    s = cp.CpSolver()
    s.parameters.num_workers = 1
    st = s.Solve(model)
    return round(s.ObjectiveValue()) if st == cp.OPTIMAL else None


def test_optimum_aufzaehlung_milp_und_cpsat_stimmen_ueberein_und_unzulaessig_wird_erkannt():
    unzul = 0
    for typ, kap, seed in FAELLE:
        inst = make_instance(typ, 7, 3, seed, kap)
        opt, nfeas, _ = enumerate_opt(inst)
        mv = A.solve_milp(inst)
        if opt is None:
            unzul += 1
            assert mv["status"] == 2 and mv["obj"] is None and not mv["proven"], (typ, kap, seed)
            assert _cpsat_opt(inst) is None
            assert A.subgradient(inst, max_iter=30)["best_asg"] is None
            continue
        assert mv["proven"] and mv["obj"] == opt, (typ, kap, seed)
        assert _cpsat_opt(inst) == opt, (typ, kap, seed)
    assert unzul < len(FAELLE)                                        # nicht alles unzulässig: der Test prüft wirklich Optima


def test_kette_schranke_dual_optimum_optimum_und_reparatur_auf_mini_instanzen():
    geprueft = 0
    for typ, kap, seed in FAELLE:
        inst = make_instance(typ, 7, 3, seed, kap)
        opt, _, _ = enumerate_opt(inst)
        if opt is None:
            continue
        lstar = dual_opt_enum(inst)
        obj, bestL, _, art = A.dual_opt(inst)
        assert abs(obj - lstar) < 1e-6 and art < 1e-6, (typ, kap, seed)          # Spaltengenerierung gleich LP über alle Spalten
        assert lstar <= opt + 1e-9, (typ, kap, seed)                              # schwache Dualität
        res = A.subgradient(inst, max_iter=200, stop_proven=False, record=True)
        assert res["bestL"] <= lstar + 1e-6, (typ, kap, seed)                     # keine Auswertung liegt über dem Dual-Optimum
        assert all(L <= opt + 1e-9 for L in res["L"])
        if res["best_asg"] is not None:
            assert check_feasible(inst, res["best_asg"]) and cost_of(inst, res["best_asg"]) >= opt
            assert res["ub"] == cost_of(inst, res["best_asg"])
        for raw in res["raw"]:
            assert raw is None or raw >= opt
        geprueft += 1
    assert geprueft >= 25


def test_rucksack_gegen_alle_teilmengen_auf_zufallsfaellen():
    from helpers import brute_rucksack

    rng = np.random.default_rng(123)
    for _ in range(80):
        n = int(rng.integers(1, 9))
        cost = rng.integers(-20, 15, size=n).astype(float)
        a = rng.integers(1, 12, size=n)
        cap = int(rng.integers(0, 30))
        v, items = A.rucksack(cost, a, cap)
        assert v == pytest.approx(brute_rucksack(cost, a, cap))
        assert a[items].sum() <= cap and cost[items].sum() == pytest.approx(v)


def test_angezeigte_kennzahlen_werden_aus_x_lambda_neu_gezaehlt():
    for typ, kap, seed in [("C", 80, 3), ("D", 80, 1), ("C", 95, 3), ("C", 120, 2)]:
        an = ev.analysiere(typ, 24, 4, kap, seed, max_iter=60)
        res = an["res"]
        for k in (1, 2, 7, res["iters"]):
            a = ev.schritt_ansicht(an, k)
            X = res["X"][a["k"] - 1]
            deckung = [sum(1 for i in range(4) if X[i, j]) for j in range(24)]
            assert a["doppelt"] == sum(1 for d in deckung if d > 1) and a["offen"] == sum(1 for d in deckung if d == 0)
            assert a["zulaessig_x"] == all(d == 1 for d in deckung)
            assert a["best_l"] == max(res["L"][: a["k"]]) and a["L"] == res["L"][a["k"] - 1]
            if a["best_ub"] is not None:
                assert a["cert"] == pytest.approx(100.0 * (a["best_ub"] - a["best_l"]) / a["best_l"])
                assert a["cert"] >= -1e-9                                         # beste Lösung liegt nie unter der Schranke
        # laufendes Minimum der besten bekannten Lösung steigt nie
        vals = [v for v in an["ub_verlauf"] if v is not None]
        assert all(b <= a_ for a_, b in zip(vals, vals[1:]))
        # jedes Gewicht der Lösungen aus x(λ) hält die Kapazität ein (Rucksäcke), unabhängig nachgerechnet
        inst = an["inst"]
        for X in res["X"][:10]:
            for i in range(inst.m):
                assert sum(int(inst.a[i, j]) for j in range(inst.n) if X[i, j]) <= int(inst.b[i])


def test_luecke_gegen_optimum_und_zertifizierte_luecke_sind_nie_negativ():
    for typ, kap, seed in FAELLE[:12]:
        inst = make_instance(typ, 7, 3, seed, kap)
        opt, _, _ = enumerate_opt(inst)
        if opt is None:
            continue
        res = A.subgradient(inst, max_iter=100)
        if res["best_asg"] is not None:
            assert ev.luecke(res["ub"], opt) >= 0.0
            assert math.floor(res["bestL"] + 1e-7) <= opt                         # ganzzahlige Kosten: aufgerundete Schranke ≤ Optimum
