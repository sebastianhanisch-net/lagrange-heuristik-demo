"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): n = 1, m = 1, n = 2, Gleichstände, leere Rucksäcke, alle Fahrten doppelt gedeckt, alle offen, unzulässige
Instanz, lockere Kapazität (Greedy gleich Optimum), g = 0 (x(λ) schon zulässig)."""

import numpy as np
import pytest

import lgh_algorithm as A
from lgh_check import check_feasible, cost_of
from lgh_scenario import make_inst, make_instance


def test_eine_fahrt_ein_fahrzeug():
    inst = make_inst([[7]], [[3]], [5])
    asg, ok = A.greedy(inst)
    assert ok and list(asg) == [0] and cost_of(inst, asg) == 7
    res = A.subgradient(inst)
    assert res["ub"] == 7 and res["proven"]
    assert A.solve_milp(inst)["obj"] == 7
    assert list(A.local_search(inst, asg)) == [0]             # keine Züge, keine Verbesserung, keine Ausnahme


def test_ein_fahrzeug_mehrere_fahrten():
    inst = make_inst([[4, 5, 6]], [[1, 1, 1]], [3])
    asg, ok = A.greedy(inst)
    assert ok and list(asg) == [0, 0, 0] and cost_of(inst, asg) == 15
    assert A.subgradient(inst)["ub"] == 15
    assert A.local_search(inst, asg).tolist() == [0, 0, 0]    # m = 1: nichts zu verschieben oder zu tauschen


def test_zwei_fahrten_zwei_fahrzeuge_je_eine_fahrt_pro_fahrzeug():
    # Jedes Fahrzeug fasst genau eine Fahrt; Fahrt 0 wäre auf Fahrzeug 0 am billigsten (1), Fahrt 1 dort auch (1), aber nur eine passt: Optimum 3 (Fahrt 1 auf Fahrzeug 0, Fahrt 0 auf Fahrzeug 1)
    inst = make_inst([[1, 1], [2, 9]], [[2, 2], [2, 2]], [2, 2])
    opt = A.solve_milp(inst)
    assert opt["proven"] and opt["obj"] == 3 and list(opt["asg"]) == [1, 0]
    asg, ok = A.greedy(inst)
    assert ok and check_feasible(inst, asg) and cost_of(inst, asg) == 3
    assert A.subgradient(inst)["ub"] == 3


def test_alle_fahrten_doppelt_gedeckt_und_alle_offen():
    inst = make_instance("C", 10, 3, 3, 120)
    X_all = np.ones((3, 10), dtype=bool)
    asg = A.start_from_x(inst, X_all)
    assert all(asg >= 0) and list(asg) == list(inst.c.argmin(axis=0))      # jede Fahrt behält ihr billigstes Fahrzeug
    X_none = np.zeros((3, 10), dtype=bool)
    assert list(A.start_from_x(inst, X_none)) == [-1] * 10
    res, ok = A.repair(inst, X_none)
    g, okg = A.greedy(inst)
    assert ok and okg and cost_of(inst, res) >= 0 and check_feasible(inst, res)


def test_rucksack_leer_und_kapazitaet_null():
    v, it = A.rucksack(np.array([1.0, 2.0]), np.array([1, 1]), 5)
    assert v == 0.0 and it.size == 0                           # kein Gegenstand mit negativen Kosten
    v, it = A.rucksack(np.array([-5.0, -4.0]), np.array([3, 4]), 0)
    assert v == 0.0 and it.size == 0                           # Kapazität 0: nichts passt
    v, it = A.rucksack(np.array([-5.0, -4.0]), np.array([3, 4]), 3)
    assert v == -5.0 and list(it) == [0]


def test_unzulaessige_instanz_wird_nie_als_loesung_gemeldet():
    inst = make_inst([[1, 1], [1, 1]], [[5, 5], [5, 5]], [4, 4])
    assert A.solve_milp(inst)["status"] == 2 and A.solve_milp(inst)["obj"] is None
    res = A.subgradient(inst)
    assert res["best_asg"] is None and not np.isfinite(res["ub"]) and not res["proven"]


def test_lockere_kapazitaet_greedy_gleich_optimum_und_g_null():
    base = make_instance("C", 20, 4, 11, 120)
    inst = make_inst(base.c, base.a, base.a.sum(axis=1))          # jedes Fahrzeug fasst alle Fahrten: jede Fahrt fährt ihr billigstes Fahrzeug
    g, ok = A.greedy(inst, 0.0, mit_leiter=False)
    mv = A.solve_milp(inst)
    assert ok and mv["proven"] and cost_of(inst, g) == mv["obj"] == int(inst.c.min(axis=0).sum())
    res = A.subgradient(inst, max_iter=50)
    assert res["proven"] and res["ub"] == mv["obj"]
    # die erzeugte Familie bei 120 %: Optimum nie unter der Summe der billigsten Zuordnungen, Greedy zulässig
    assert A.solve_milp(base)["obj"] >= int(base.c.min(axis=0).sum())


def test_x_lambda_zulaessig_beendet_den_aufstieg_mit_beweis():
    # Fahrt 0 und 1 wollen je ein anderes Fahrzeug, Platz genug: schon x(λ1) deckt jede Fahrt einmal
    inst = make_inst([[1, 9], [9, 1]], [[1, 1], [1, 1]], [2, 2])
    res = A.subgradient(inst, stop_proven=False, max_iter=10)
    assert res["iters"] <= 3 and res["proven"] and res["ub"] == 2


def test_gleichstaende_im_rucksack_und_bei_der_reparatur_sind_fest():
    inst = make_inst([[2, 2], [2, 2]], [[1, 1], [1, 1]], [1, 1])
    a1, _ = A.greedy(inst)
    a2, _ = A.greedy(inst)
    assert list(a1) == list(a2) and check_feasible(inst, a1)  # gleiche Eingabe, gleiche Antwort
    X = np.array([[True, True], [True, True]])
    assert list(A.start_from_x(inst, X)) == [0, 0]            # Gleichstand der Kosten: kleinster Fahrzeugindex


def test_check_feasible_lehnt_falsche_laenge_und_ungueltige_fahrzeuge_ab():
    inst = make_inst([[1, 1], [1, 1]], [[1, 1], [1, 1]], [5, 5])
    assert check_feasible(inst, [0, 1]) and not check_feasible(inst, [0]) and not check_feasible(inst, [0, 2]) and not check_feasible(inst, [-1, 0])
    assert not check_feasible(make_inst([[1, 1]], [[3, 3]], [5]), [0, 0])      # Last 6 > 5


@pytest.mark.parametrize("typ", ["C", "D"])
def test_instanzen_sind_reproduzierbar_und_die_kapazitaet_folgt_der_formel(typ):
    a = make_instance(typ, 12, 3, 5, 85)
    b = make_instance(typ, 12, 3, 5, 85)
    assert (a.c == b.c).all() and (a.a == b.a).all() and (a.b == b.b).all()
    assert list(a.b) == [(85 * int(a.a[i].sum())) // 300 for i in range(3)]   # floor(kap/100 · Summe/m)
    assert a.a.min() >= (5 if typ == "C" else 1) and a.a.max() <= (25 if typ == "C" else 100)
    with pytest.raises(ValueError):
        make_instance("E", 3, 2, 1, 80)
