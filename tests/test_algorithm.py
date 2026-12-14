"""Kern gegen Handrechnung (Mini-Instanz: sechs Fahrten, zwei Fahrzeuge) und gegen Aufzählung auf kleinen Zufallsinstanzen (DEMO-PLAYBOOK §1b und §12).

Jede Einheit hat hier ihren Test: Rucksack-DP gegen Teilmengen-Aufzählung, L(λ) gegen aufgezählte Rucksackwerte, Ergänzung und Reparatur zulässig (getrennter Prüfer), Nachbesserung:
Delta gleich voller Neubewertung, lokales Optimum, Subgradienten-Verfahren gegen die von Hand gerechneten Schritte. Die Zweig-Tests zeigen, dass jede Variante auf mindestens
einer Instanz abweicht (keine Nullspalte)."""

import math

import numpy as np
import pytest
from helpers import brute_rucksack, dual_opt_enum, enumerate_opt

import lgh_algorithm as A
from lgh_check import check_feasible, cost_of, is_local_opt
from lgh_rng import SplitMix64
from lgh_scenario import Inst, make_inst, make_instance, seed_of


# ------------------------------------------------------------------ Handbeispiel (alle Zahlen von Hand gerechnet)
def test_aufzaehlung_bestaetigt_das_optimum_31_und_milp_stimmt(mini):
    opt, nfeas, arg = enumerate_opt(mini)
    assert opt == 31 and nfeas == 16
    assert arg == [(1, 0, 1, 1, 0, 0)]                       # eindeutig: Fahrten 0, 2, 3 auf Fahrzeug B, Fahrten 1, 4, 5 auf A
    mv = A.solve_milp(mini)
    assert mv["proven"] and mv["obj"] == 31 and check_feasible(mini, mv["asg"])


def test_greedy_mit_einer_stufe_kostet_34_mit_leiter_32(mini):
    g1, ok1 = A.greedy(mini, 0.0, mit_leiter=False)
    gl, okl = A.greedy(mini, 0.0)
    assert ok1 and okl and check_feasible(mini, g1) and check_feasible(mini, gl)
    assert cost_of(mini, g1) == 34 and cost_of(mini, gl) == 32


def test_preise_start_und_erster_schritt(mini):
    lam0 = np.min(mini.c, axis=0).astype(float)
    assert list(lam0) == [6, 5, 3, 1, 7, 5] and lam0.sum() == 27
    L0, X0 = A.dual_eval(mini, lam0)
    assert L0 == pytest.approx(27.0) and not X0.any()        # alle reduzierten Kosten ≥ 0: x(λ0) leer, Schritt 0 der Reparatur ist der Greedy
    g = 1.0 - X0.sum(axis=0)
    assert list(g) == [1] * 6 and float(g @ g) == 6
    t0 = 2.0 * (32 - 27) / 6.0                                # Ziel UB = 32 (Greedy mit Leiter), θ0 = 2
    assert t0 == pytest.approx(5 / 3)
    lam1 = lam0 + t0 * g
    L1, X1 = A.dual_eval(mini, lam1)
    assert L1 == pytest.approx(28.0)                          # 27 + 10 − 10/3 − 17/3
    assert list(np.nonzero(X1[0])[0]) == [1, 4] and list(np.nonzero(X1[1])[0]) == [0, 1, 2, 3]
    assert list(1.0 - X1.sum(axis=0)) == [0, -1, 0, 0, 0, 1]  # Fahrt 1 doppelt gedeckt, Fahrt 5 offen
    asg1, ok1 = A.repair(mini, X1)
    assert ok1 and tuple(asg1) == (1, 0, 1, 1, 0, 0) and cost_of(mini, asg1) == 31   # = Optimum, schon in der 2. Auswertung


def test_zweiter_schritt_ist_nicht_monoton_und_die_reparatur_wird_schlechter(mini):
    res = A.subgradient(mini, theta0=2.0, halve_after=10, max_iter=4, stop_proven=False)
    assert res["raw"] == [34, 31, 32, 31]
    assert [round(v, 3) for v in res["L"]] == [27.0, 28.0, 26.667, 28.222]
    assert res["L"][2] < res["L"][1]                          # L fällt von 28 auf 26,667: einzelne Iterate werden nicht stetig besser
    assert res["bestL"] == pytest.approx(28.2222222, abs=1e-6)


def test_laufendes_minimum_faellt_nie():
    from lgh_evaluation import gap_run_min

    assert gap_run_min([34, 31, 32, 31]) == [34, 31, 31, 31]
    assert gap_run_min([None, 5, 7, None, 4]) == [None, 5, 5, 5, 4]
    assert gap_run_min([]) == []


def test_dual_optimum_ist_30_5_und_die_kette_gilt(mini):
    assert dual_opt_enum(mini) == pytest.approx(30.5)         # LP über alle aufgezählten Rucksack-Lösungen
    obj, bl, it, art = A.dual_opt(mini)                       # Spaltengenerierung
    assert obj == pytest.approx(30.5, abs=1e-7) and art < 1e-9
    full = A.subgradient(mini, theta0=2.0, halve_after=10, max_iter=500)
    assert full["ub"] == 31 and full["bestL"] <= 30.5 + 1e-9  # L(λ) ≤ L* = 30,5 ≤ Optimum 31
    assert full["proven"] and full["iters"] == 28 and full["bestL"] == pytest.approx(274 / 9, abs=1e-6)   # UB = 31 ≤ aufgerundetes bestes L (30,444 → 31)


def test_zertifizierte_luecke_nach_schritt_1_ist_gross_obwohl_die_wahre_luecke_0_ist():
    assert 100.0 * (31 - 28.0) / 28.0 == pytest.approx(10.714285714)   # (UB − L)/L; das Optimum 31 ist längst erreicht


# ------------------------------------------------------------------ Einheiten
def test_rucksack_dp_gleich_aufzaehlung_auf_60_zufallsfaellen():
    r = SplitMix64(4242)
    for _ in range(60):
        n = 4 + r.below(7)
        cost = np.array([float(r.below(41)) - 20.0 for _ in range(n)])
        a_row = np.array([1 + r.below(9) for _ in range(n)])
        cap = 5 + r.below(25)
        val, items = A.rucksack(cost, a_row, cap)
        assert val == pytest.approx(brute_rucksack(cost, a_row, cap))
        assert a_row[items].sum() <= cap and cost[items].sum() == pytest.approx(val)


def test_rucksack_gleichstand_der_erste_gegenstand_zaehlt():
    v, it = A.rucksack(np.array([-3.0, -3.0]), np.array([2, 2]), 2)
    assert list(it) == [0] and v == -3.0


def test_dual_eval_ist_summe_lambda_plus_aufgezaehlte_rucksackwerte():
    inst = make_instance("C", 12, 3, 99, 80)
    r = SplitMix64(1)
    lam = np.array([float(r.below(40)) for _ in range(12)])
    L, _ = A.dual_eval(inst, lam)
    Lb = float(lam.sum()) + sum(brute_rucksack(inst.c[i] - lam, inst.a[i], int(inst.b[i])) for i in range(3))
    assert L == pytest.approx(Lb)


def test_start_from_x_doppelte_fahrt_behaelt_das_billigste_fahrzeug():
    inst = make_inst([[5, 2, 3, 4], [6, 7, 1, 2], [4, 3, 3, 3]], [[1, 1, 1, 1]] * 3, [4, 4, 4])
    X = np.zeros((3, 4), dtype=bool)
    X[0, 0] = X[2, 0] = True
    X[1, 1] = True
    assert list(A.start_from_x(inst, X)) == [2, 1, -1, -1]    # Fahrt 0: Fahrzeug 2 (Kosten 4 statt 5); Fahrten 2 und 3 offen


def test_complete_haelt_vorgegebene_fahrten_und_ist_zulaessig():
    asg0 = np.full(12, -1, dtype=np.int64)
    asg0[0], asg0[5] = 1, 2
    inst = make_instance("C", 12, 3, 99, 100)
    asg, ok = A.complete(inst, asg0, 0.0)
    assert ok and check_feasible(inst, asg) and asg[0] == 1 and asg[5] == 2
    inst80 = make_instance("C", 12, 3, 99, 80)
    asg, ok = A.complete(inst80, asg0, 0.0)
    assert ok and check_feasible(inst80, asg) and asg[0] == 0   # die Verdrängung (eject) hat die vorgegebene Fahrt 0 verschoben: Ausnahme von „bleiben“, benannt


def test_eject_schafft_platz_wenn_eine_fahrt_nirgends_passt():
    # Fahrzeug 0 hat Platz 2, Fahrzeug 1 Platz 3: Fahrt 2 (Verbrauch 3 auf 0, 3 auf 1) passt nur nach dem Verschieben von Fahrt 0 (Verbrauch 2 auf 0, 1 auf 1)
    inst = make_inst([[1, 1, 1], [9, 9, 9]], [[2, 2, 3], [1, 1, 3]], [4, 3])
    asg = np.array([0, 1, -1], dtype=np.int64)
    load = np.array([2, 1], dtype=np.int64)
    assert A.eject(inst, asg, load, 2)
    assert check_feasible(inst, asg) and load[0] <= 4 and load[1] <= 3


def test_nachbesserung_delta_gleich_neubewertung_und_lokales_optimum():
    inst = make_instance("C", 14, 3, 5150, 85)
    g, ok = A.greedy(inst, 0.0)
    assert ok
    for j in range(14):
        for i2 in range(3):
            t = list(g)
            t[j] = i2
            assert A.move_delta(inst, g, j, i2) == cost_of(inst, t) - cost_of(inst, g)
    ls = A.local_search(inst, g)
    assert check_feasible(inst, ls) and cost_of(inst, ls) <= cost_of(inst, g) and is_local_opt(inst, ls)


def test_repair_weights_ist_zulaessig_und_nimmt_ueberlaufende_fahrten_heraus(mini):
    W = np.array([[0.9, 0.9, 0.9, 0.9, 0.9, 0.9], [0.1] * 6])   # alles auf Fahrzeug 0: Last 4+4+2+4+5+1 = 20 > 11
    asg, ok = A.repair_weights(mini, W)
    assert ok and check_feasible(mini, asg)


# ------------------------------------------------------------------ Zweig-Tests: jede Variante weicht irgendwo ab (keine Nullspalte)
def test_jede_variante_weicht_auf_mindestens_einer_von_zehn_instanzen_ab():
    diff = {"leiter": 0, "nachbesserung": 0, "nachbesserung_in_schleife": 0, "reparatur_gegen_greedy": 0}
    for rep in range(10):
        ins = make_instance("D", 20, 5, seed_of("hand", "D", 20, 5, 80, rep), 80)
        g_s, ok_s = A.greedy(ins, 0.0, mit_leiter=False)
        g_l, ok_l = A.greedy(ins, 0.0)
        if (not ok_s and ok_l) or (ok_s and ok_l and cost_of(ins, g_s) != cost_of(ins, g_l)):
            diff["leiter"] += 1
        if ok_l and cost_of(ins, A.local_search(ins, g_l)) < cost_of(ins, g_l):
            diff["nachbesserung"] += 1
        a0 = A.subgradient(ins, max_iter=60, ls_tol=None)
        a1 = A.subgradient(ins, max_iter=60, ls_tol=0.01)
        if a1["ub"] < a0["ub"]:
            diff["nachbesserung_in_schleife"] += 1
        if a0["ub"] < (cost_of(ins, g_l) if ok_l else 10**9):
            diff["reparatur_gegen_greedy"] += 1
    assert all(v > 0 for v in diff.values()), diff


def test_greedy_gestoert_weicht_vom_greedy_ab_und_ist_zulaessig():
    ins = make_instance("C", 40, 5, seed_of("messen", "C", 40, 5, 80, 0), 80)
    g, ok = A.greedy(ins, 0.0)
    best, best_raw = A.greedy_gestoert(ins, SplitMix64(5), starts=40, sigma=0.20)
    assert ok and best is not None and check_feasible(ins, best)
    assert cost_of(ins, best) <= best_raw                      # Nachbesserung macht nie schlechter
    assert best_raw != cost_of(ins, g)                          # die gestörten Starts finden etwas anderes als die sechs Stufen


# ------------------------------------------------------------------ Eigenschaften über viele Mini-Instanzen
def test_eigenschaften_auf_mini_instanzen_n7_m3():
    zulaessig = 0
    for typ in ("C", "D"):
        for kap in (70, 80, 90):
            for rep in range(2):
                inst = make_instance(typ, 7, 3, seed_of("hand", typ, 7, 3, kap, rep), kap)
                opt, nfeas, arg = enumerate_opt(inst)
                mv = A.solve_milp(inst)
                if opt is None:
                    assert mv["status"] == 2 and mv["obj"] is None
                    continue
                zulaessig += 1
                assert mv["proven"] and mv["obj"] == opt
                ds = dual_opt_enum(inst)
                obj, _, _, art = A.dual_opt(inst)
                assert ds == pytest.approx(obj, abs=1e-6) and art < 1e-9 and ds <= opt + 1e-9
                r = SplitMix64(seed_of("hand", typ, 7, 3, kap, rep) + 77)
                for _ in range(6):
                    lam = np.array([float(r.below(60)) for _ in range(7)])
                    L, X = A.dual_eval(inst, lam)
                    assert L <= ds + 1e-9                         # schwache Dualität
                    asg, okr = A.repair(inst, X, 0.0)
                    if okr:
                        assert check_feasible(inst, asg) and cost_of(inst, asg) >= opt
                res = A.subgradient(inst, max_iter=60)
                assert res["bestL"] <= ds + 1e-9
                assert res["best_asg"] is None or (check_feasible(inst, res["best_asg"]) and res["ub"] >= opt)
    assert zulaessig >= 5


def test_ein_unzulaessiger_start_wird_als_unzulaessig_gemeldet():
    # Fahrt 0 braucht 5, kein Fahrzeug hat so viel Platz: keine Zuordnung, die Ergänzung meldet ok = False statt eine Lösung zu erfinden
    inst = make_inst([[1, 1], [1, 1]], [[5, 1], [5, 1]], [4, 4])
    asg, ok = A.greedy(inst, 0.0)
    assert not ok and (asg == -1).all()
    assert A.solve_milp(inst)["status"] == 2


def test_inst_ist_unveraenderlich_und_gibt_groessen():
    inst = make_instance("C", 6, 2, 1, 80)
    assert isinstance(inst, Inst) and inst.n == 6 and inst.m == 2 and math.isfinite(inst.cbar)
    with pytest.raises(Exception):
        inst.c = None  # frozen dataclass
