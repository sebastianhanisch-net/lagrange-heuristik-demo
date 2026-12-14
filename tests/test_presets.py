"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; eingefrorene Optima der Preset-Instanzen (zweite Prüfung mit CP-SAT)."""

import json
from pathlib import Path

import pytest

import lgh_algorithm as A
import lgh_constants as C
import lgh_evaluation as ev
import lgh_presets as P
from lgh_scenario import make_instance

DATA = Path(__file__).resolve().parent.parent / "data"


def _key(p):
    return f"{p['typ']}-{p['n']}-{p['m']}-{p['kap']}-{p['seed']}"


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for preset in C.PRESETS.values():
        assert preset["typ"] in C.TYPEN
        assert C.N_MIN <= preset["n"] <= C.N_MAX and C.M_MIN <= preset["m"] <= C.M_MAX and C.K_MIN <= preset["k"] <= C.K_MAX and 0 <= preset["seed"] <= C.SEED_MAX
        assert C.KAP_MIN <= preset["kap"] <= C.KAP_MAX and (preset["kap"] - C.KAP_MIN) % C.KAP_STEP == 0     # der Regler kennt nur ganze Schritte


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**next(iter(C.PRESETS.values()))) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_begrenze_klemmt_zahlen_und_ersetzt_ungueltige_auswahl():
    spec = P.SETTING_SPECS["n_slider"]
    assert P.begrenze(spec, 1) == C.N_MIN and P.begrenze(spec, 10**6) == C.N_MAX and P.begrenze(spec, 20) == 20
    typ = P.SETTING_SPECS["typ_radio"]
    assert P.begrenze(typ, "D") == "D" and P.begrenze(typ, "X") == C.DEFAULT_TYP


def test_jedes_preset_hat_ein_eingefrorenes_bewiesenes_optimum():
    d = json.loads((DATA / "presets_opt.json").read_text(encoding="utf-8"))
    for name, p in C.PRESETS.items():
        o = d["optima"][_key(p)]
        assert o["proven"] == 1 and o["status"] == 0 and isinstance(o["opt"], int), name


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_eingefrorenes_optimum_stimmt_mit_cpsat_und_milp_ueberein(name):
    cp = pytest.importorskip("ortools.sat.python.cp_model")
    p = C.PRESETS[name]
    d = json.loads((DATA / "presets_opt.json").read_text(encoding="utf-8"))
    frozen = d["optima"][_key(p)]["opt"]
    inst = make_instance(p["typ"], p["n"], p["m"], p["seed"], p["kap"])
    model = cp.CpModel()
    x = [[model.NewBoolVar(f"x{i}_{j}") for j in range(inst.n)] for i in range(inst.m)]
    for j in range(inst.n):
        model.Add(sum(x[i][j] for i in range(inst.m)) == 1)
    for i in range(inst.m):
        model.Add(sum(int(inst.a[i, j]) * x[i][j] for j in range(inst.n)) <= int(inst.b[i]))
    model.Minimize(sum(int(inst.c[i, j]) * x[i][j] for i in range(inst.m) for j in range(inst.n)))
    solver = cp.CpSolver()
    solver.parameters.max_time_in_seconds = 60
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    assert status == cp.OPTIMAL
    assert round(solver.ObjectiveValue()) == frozen
    assert A.solve_milp(inst)["obj"] == frozen


def test_presets_zeigen_die_beschriebenen_faelle():
    """Die Beschreibung des Presets ist eine Aussage über seine Instanz: jede wird hier nachgerechnet (Greedy, Reparatur, Schranke gegen das eingefrorene Optimum)."""
    d = json.loads((DATA / "presets_opt.json").read_text(encoding="utf-8"))
    ergebnis = {}
    for name, p in C.PRESETS.items():
        an = ev.analysiere(p["typ"], p["n"], p["m"], p["kap"], p["seed"])
        opt = d["optima"][_key(p)]["opt"]
        raw = [v for v in an["res"]["raw"] if v is not None]
        ergebnis[name] = dict(opt=opt, greedy=an["g_cost"], raw_min=min(raw), iters=an["res"]["iters"], proven=an["res"]["proven"], best_l=an["res"]["bestL"])
    n1, n2, n3, n4 = list(C.PRESETS)
    assert ergebnis[n1]["greedy"] > ergebnis[n1]["opt"] and ergebnis[n1]["raw_min"] == ergebnis[n1]["opt"] and not ergebnis[n1]["proven"] and ergebnis[n1]["best_l"] < ergebnis[n1]["opt"] - 1
    assert ergebnis[n2]["greedy"] > 1.2 * ergebnis[n2]["opt"] and ergebnis[n2]["raw_min"] > ergebnis[n2]["opt"] and ergebnis[n2]["iters"] == C.K_MAX
    assert ergebnis[n3]["proven"] and ergebnis[n3]["iters"] == C.PRESETS[n3]["k"] and abs(ergebnis[n3]["best_l"] - ergebnis[n3]["opt"]) < 1e-6
    assert ergebnis[n4]["greedy"] == ergebnis[n4]["opt"] == ergebnis[n4]["raw_min"]
