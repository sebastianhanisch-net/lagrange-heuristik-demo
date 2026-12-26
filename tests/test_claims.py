"""Jede Zahl der README und der App (DEMO-PLAYBOOK §4, Auftrag): hier nachgerechnet aus den eingefrorenen Tabellen (`data/*.json`) über dieselben Auswertungsfunktionen wie in der App.

Aufbau: `CLAIMS` ordnet jeder Zahl der README einen Text zu; der Test prüft (1) dass der Text wörtlich in der README steht und (2) dass die Auswertung ihn ergibt. So kann
weder die README von den Messungen noch die Messung von der README abweichen, ohne dass ein Test rot wird.
Eingefrorene Tabellen: Sekunden werden nie auf Gleichheit geprüft (nur Struktur, Reihenfolge, Zählungen); Kosten und Schrittzahlen rechnet `tools/lgh_make_tables.py --check` neu und
ein Teil davon (die billigen Zeilen) auch hier (Band: Linux-CI kann das letzte Bit der Fließkommaschranke anders runden, Kosten und Schrittzahlen sind ganzzahlig und fest)."""

import json
import math
import re
from pathlib import Path

import pytest

import lgh_constants as C
import lgh_evaluation as ev
import lgh_tables as T

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
de = ev.de


def pm(m, se, k=2):
    return f"{de(m, k)} ± {de(se, k)}"


@pytest.fixture(scope="module")
def h5():
    return T.load("h5"), ev.h5_auswertung(T.load("h5"))


@pytest.fixture(scope="module")
def h8():
    return T.load("h8")


@pytest.fixture(scope="module")
def tune():
    return T.load("tune"), ev.tune_auswertung(T.load("tune"))


def in_readme(text):
    assert text in README, text


# ---------------------------------------------------------------- Raster (Experiment „Gleiche Ergänzung“)
def test_raster_struktur_und_bewiesene_instanzen(h5):
    d, s = h5
    assert [tuple(z) for z in d["zellen"]] == [("C", 20, 5, 80), ("C", 40, 5, 80), ("C", 40, 5, 90), ("C", 60, 10, 80), ("C", 100, 10, 80), ("D", 20, 5, 80), ("D", 40, 5, 80), ("D", 40, 5, 90)]
    assert s["n_alle"] == 48 and s["n_bewiesen"] == 45
    assert len({z["name"] for z in d["zeilen"]}) == 48
    unbewiesen = sorted(z["name"] for z in d["zeilen"] if not z["proven"])
    assert unbewiesen == ["D-40x5-K80-s7204005553", "D-40x5-K80-s7204005554", "D-40x5-K90-s7204005600"]
    for z in d["zeilen"]:
        assert (z["opt"] is not None) == bool(z["proven"])
    for t in ("48 Instanzen", "45", "drei Instanzen", "Typ D 40×5"):
        in_readme(t)


def test_greedy_stufen(h5):
    _, s = h5
    assert (s["einstufig_scheitert"], s["leiter_scheitert"]) == (32, 0)
    in_readme("32 von 48")


def test_mittel_und_se_der_verfahren(h5):
    _, s = h5
    erwartet = {"G0": "5,07 ± 1,03", "G200": "1,97 ± 0,30", "R0": "0,19 ± 0,04", "G1": "2,68 ± 0,31", "G200L": "1,45 ± 0,24", "R1": "0,14 ± 0,03", "H": "2,46 ± 1,29"}
    for k, text in erwartet.items():
        assert pm(s["stat"][k]["mean"], s["stat"][k]["se"]) == text, k
        in_readme(text)
    assert s["sigma_raw"] == "5" and s["sigma_ls"] == "5"


def test_optimal_median_maximum_von_r1_und_r0(h5):
    _, s = h5
    assert (s["stat"]["R1"]["optimal"], s["stat"]["R0"]["optimal"], s["stat"]["G1"]["optimal"], s["stat"]["G0"]["optimal"]) == (27, 25, 0, 0)
    assert de(s["stat"]["R1"]["median"]) == "0,00" and de(s["stat"]["R1"]["max"]) == "0,83" and de(s["stat"]["R1"]["p90"]) == "0,48"
    assert de(s["stat"]["R0"]["max"]) == "1,25" and de(s["stat"]["G0"]["max"]) == "35,84" and de(s["stat"]["G1"]["max"]) == "7,56"
    for t in ("27 von 45", "25 von 45", "0,83 %", "0,48 %", "1,25 %", "35,84 %", "7,56 %"):
        in_readme(t)


def test_gepaarte_zaehlungen(h5):
    _, s = h5
    p = s["paare"]
    z = lambda k: (p[k]["zaehlung"]["A besser"], p[k]["zaehlung"]["gleich"], p[k]["zaehlung"]["B besser"])
    assert z("R0-G0") == (45, 0, 0) and z("R0-G200") == (36, 8, 1) and z("R1-G1") == (44, 1, 0) and z("R1-G200L") == (35, 9, 1) and z("R1-H") == (23, 15, 7)
    assert pm(p["R0-G0"]["mean"], p["R0-G0"]["se"]) == "-4,88 ± 1,02" and pm(p["R1-G1"]["mean"], p["R1-G1"]["se"]) == "-2,54 ± 0,30"
    assert pm(p["R1-G200L"]["mean"], p["R1-G200L"]["se"]) == "-1,30 ± 0,23" and pm(p["R0-G200"]["mean"], p["R0-G200"]["se"]) == "-1,78 ± 0,30"
    assert pm(p["R1-H"]["mean"], p["R1-H"]["se"]) == "-2,32 ± 1,29"
    for t in ("-4,88 ± 1,02", "-2,54 ± 0,30", "-1,30 ± 0,23", "-1,78 ± 0,30", "-2,32 ± 1,29", "44 von 45", "35 von 45", "36 von 45", "78 %"):
        in_readme(t)
    assert round(100 * 35 / 45) == 78


def test_vorab_festgelegtes_kriterium_ist_verfehlt_und_die_app_sagt_es(h5):
    _, s = h5
    kind, text = ev.verdict_startloesung(s)
    assert kind == "warning"
    assert "(1) R0 besser als G0 in mindestens 80 % der Instanzen: erfüllt" in text and "(2) R1 − G1 um mehr als zwei Standardfehler unter 0: erfüllt" in text and "(3) Kontrolle zur Zahl der Versuche" in text and "**nicht erfüllt**" in text
    in_readme("verfehlt")


def test_haerte_der_schranke(h5):
    _, s = h5
    assert s["n_beweis_schranke"] == 8
    cs = s["cert_bew_stat"]
    assert (de(cs["mean"]), de(cs["median"]), de(cs["max"])) == ("0,40", "0,34", "1,07")
    for t in ("8 von 48", "0,40 %", "0,34 %", "1,07 %"):
        in_readme(t)


def test_gleiche_zeit_milp(h5):
    _, s = h5
    assert (de(s["stat"]["H"]["median"]), de(s["stat"]["H"]["max"]), s["stat"]["H"]["optimal"]) == ("0,24", "51,75", 15)
    assert s["h_ohne_loesung"] == 0
    assert de(s["zeit_opt_median"]) == "0,98" and s["zeit_opt_schneller_als_r1"] == 7
    for t in ("0,24 %", "51,75 %", "gleich in 15", "7 von 45"):
        in_readme(t)


def test_zeit_von_r1_im_raster_ist_nur_ein_bereich(h5):
    """Sekunden werden nie auf Gleichheit geprüft: Struktur (alle positiv, Bereich ordentlich) und die Aussage ‚unter einer Sekunde im Median‘."""
    d, s = h5
    zeiten = sorted(z["R1_time"] for z in d["zeilen"])
    assert all(t > 0 for t in zeiten) and zeiten[len(zeiten) // 2] < 1.0
    assert s["zeit_r1_median"] < 1.0


def test_g200_kontrolle_stufen_und_staerken(h5):
    _, s = h5
    assert {k: de(v) for k, v in s["g200_mittel"].items()} == {"G200_5": "1,97", "G200_20": "4,68", "G200L_5": "1,45", "G200L_20": "3,00"}
    for t in ("4,68 %", "3,00 %"):
        in_readme(t)


def test_jede_preset_instanz_steht_nicht_im_raster(h5):
    """Abstimmung, Raster und Presets benutzen verschiedene Zufalls-Seeds (Rollen 10^8 auseinander)."""
    d, _ = h5
    seeds_raster = {int(z["name"].rsplit("-s", 1)[1]) for z in d["zeilen"]}
    assert all(s >= 7_200_000_000 for s in seeds_raster)
    assert all(p["seed"] < 1_000_000 for p in C.PRESETS.values())


# ---------------------------------------------------------------- Experiment „Wie lange warten?“
def test_h8_struktur(h8):
    assert h8["wiederholungen"] == 4 and h8["schritte"] == 400 and list(h8["taus"]) == [0.99, 0.999] and list(h8["ks"]) == [10, 40, 100]
    assert h8["ausgelassen"] == []
    ee = {(z["typ"], z["n"], z["m"], z["rep"]) for z in h8["zeilen"]}
    assert len(ee) == 24
    assert len(h8["zeilen"]) == 24 * 2 * 3                                                # 24 Instanzen, 2 Schwellen, 3 Probenzahlen


def test_h8_zahlen_tau_0999_k40(h8):
    a = ev.h8_auswertung(h8, 0.999, 40)
    sp = a["spalten"]
    assert a["n"] == 24 and de(a["k_tau"], 0) == "102"
    assert pm(sp["iter"]["mean"], sp["iter"]["se"]) == "2,08 ± 0,36" and sp["iter"]["n"] == 22 and sp["iter"]["ohne_loesung"] == 2
    assert pm(sp["run_first"]["mean"], sp["run_first"]["se"]) == "1,55 ± 0,30"
    assert pm(sp["run_window"]["mean"], sp["run_window"]["se"]) == "0,54 ± 0,10"
    assert pm(sp["pert_1"]["mean"], sp["pert_1"]["se"]) == "0,93 ± 0,14"
    assert pm(sp["mix"]["mean"], sp["mix"]["se"]) == "2,72 ± 0,56"
    p = a["paare"]["run_window-run_first"]
    assert pm(p["mean"], p["se"]) == "-1,01 ± 0,25"
    assert (p["besser"], p["gleich"], p["schlechter"]) == (17, 5, 2)
    q = a["paare"]["run_window-pert_1"]
    assert (q["besser"], q["gleich"], q["schlechter"]) == (16, 6, 2) and de(q["mean"]) == "-0,39"
    assert a["fenster_gleich_anfang"] == 1
    for t in ("2,08 ± 0,36", "1,55 ± 0,30", "0,54 ± 0,10", "0,93 ± 0,14", "2,72 ± 0,56", "-1,01 ± 0,25", "17 von 24", "16 von 24"):
        in_readme(t)


def test_h8_zahlen_tau_099_k40_fenster_gleich_anfang(h8):
    a = ev.h8_auswertung(h8, 0.99, 40)
    sp = a["spalten"]
    assert de(a["k_tau"], 0) == "47" and a["fenster_gleich_anfang"] == 11
    assert pm(sp["iter"]["mean"], sp["iter"]["se"]) == "4,34 ± 0,66" and sp["iter"]["n"] == 18 and sp["iter"]["ohne_loesung"] == 6
    assert pm(sp["run_window"]["mean"], sp["run_window"]["se"]) == "0,99 ± 0,16"
    p = a["paare"]["run_window-run_first"]
    assert (p["besser"], p["gleich"], p["schlechter"]) == (9, 15, 0)
    assert a["paare"]["run_window-pert_1"]["besser"] == 11 and a["paare"]["run_window-pert_1"]["schlechter"] == 9
    for t in ("4,34 ± 0,66", "0,99 ± 0,16", "11 von 24", "ohne Lösung"):
        in_readme(t)


def test_h8_fenster_k100_fast_immer_gleich_anfang(h8):
    assert ev.h8_auswertung(h8, 0.99, 100)["fenster_gleich_anfang"] == 23 and ev.h8_auswertung(h8, 0.999, 100)["fenster_gleich_anfang"] == 13
    in_readme("23 von 24")


def test_h8_die_gestoerten_laeufe_haengen_nicht_von_tau_ab(h8):
    """Spalte (d) steht je K gleich für beide Schwellen (sie startet beim besten λ, nicht bei k_τ)."""
    for K in (10, 40, 100):
        a1, a2 = ev.h8_auswertung(h8, 0.99, K), ev.h8_auswertung(h8, 0.999, K)
        for key in ("pert_1", "pert_4", "pert_16", "run_first"):
            assert a1["spalten"][key]["mean"] == pytest.approx(a2["spalten"][key]["mean"])


# ---------------------------------------------------------------- Empfindlichkeit
def test_empfindlichkeit_zahlen(tune):
    d, t = tune
    assert t["n_instanzen"] == 12 and t["n_bewiesen"] == 12
    werte = {(k["theta0"], k["halve"]): (de(k["mean"], 3), de(k["se"], 3)) for k in t["kombis"]}
    assert werte[(2.0, 10)] == ("0,146", "0,060") and werte[(1.0, 5)] == ("0,141", "0,051") and werte[(2.0, 20)] == ("0,294", "0,102")
    assert de(t["abstand"], 3) == "0,152" and de(t["se_summe"], 3) == "0,153"
    assert ev.verdict_empfindlichkeit(t)[0] == "success"
    for text in ("0,141 ± 0,051", "0,146 ± 0,060", "0,294 ± 0,102", "0,152", "0,153"):
        in_readme(text)
    assert [tuple(c) for c in d["zellen"]] == [("C", 40, 5, 80), ("C", 60, 10, 90), ("D", 30, 5, 80), ("D", 40, 5, 90)]


def test_abstimmung_und_messung_haben_getrennte_zufalls_seeds(tune, h5):
    d, _ = tune
    seeds_tune = {int(n.rsplit("-s", 1)[1]) for n in d["instanzen"]}
    seeds_h5 = {int(z["name"].rsplit("-s", 1)[1]) for z in h5[0]["zeilen"]}
    assert seeds_tune.isdisjoint(seeds_h5) and all(7_100_000_000 <= s < 7_200_000_000 for s in seeds_tune)


# ---------------------------------------------------------------- Neu-Rechnen als Band (nur die billigen Zeilen; die ganze Prüfung steht in tools/lgh_make_tables.py --check)
def test_billige_rasterzeilen_neu_gerechnet_gleiche_kosten_und_schrittzahlen(h5):
    d, _ = h5
    for z in d["zeilen"]:
        if z["n"] != 20:
            continue
        neu = T.h5_zeile(z["typ"], z["n"], z["m"], z["kap"], z["rep"], mit_zeit=False)
        for key in ("G0_einstufig_ok", "G0", "G1", "G200L_5", "R0", "R1", "R1_iters"):
            assert neu[key] == z[key], (z["name"], key)
        assert neu["bestL"] == pytest.approx(z["bestL"], abs=1e-5)


def test_make_tables_check_ist_ein_werkzeug_mit_gesamtzeile():
    quelle = (ROOT / "tools" / "lgh_make_tables.py").read_text(encoding="utf-8")
    assert "GESAMT:" in quelle and "--check" in quelle


def test_eingefrorene_tabellen_sind_gueltiges_json_mit_datum_und_maschine():
    for name in ("h5", "h8", "tune", "budget", "presets_opt"):
        d = json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8"))
        assert d["gemessen_am"] == "2026-12-14"
        if name != "presets_opt":
            assert "Richtwerte" in d["maschine"] or "nicht reproduzierbar" in d["maschine"]
    assert not list((ROOT / "data").glob("_partial_*"))                      # Zwischenstände sind zusammengefügt und gelöscht


def test_keine_zahl_der_readme_steht_ohne_test_tabelle():
    """Jede Zeile der Zahl→Test-Tabelle der README nennt eine Testfunktion, die es gibt."""
    namen = set(re.findall(r"^def (test_\w+)", Path(__file__).read_text(encoding="utf-8"), flags=re.M))
    verweise = set(re.findall(r"`(test_\w+)`", README))
    assert verweise, "die README braucht die Zahl→Test-Tabelle"
    assert verweise <= namen, sorted(verweise - namen)
    assert math.isfinite(len(verweise))


# ---------------------------------------------------------------- Budget gegen `milp` (eingefroren: Struktur, Zählungen, Bänder; Sekunden nie auf Gleichheit)
BUDGET_ZELLEN = [("C", 40, 5, 80, 6), ("C", 100, 10, 80, 5), ("D", 40, 5, 80, 5), ("D", 60, 10, 80, 4), ("D", 100, 10, 80, 4)]


@pytest.fixture(scope="module")
def budget():
    return T.load("budget")


def test_budget_struktur(budget):
    assert budget["budgets"] == [0.2, 0.5, 1.0, 2.0, 5.0]
    assert [tuple(z[:5]) for z in budget["zellen"]] == BUDGET_ZELLEN
    assert len(budget["zeilen"]) == 24
    for z in budget["zeilen"]:
        assert [e["B"] for e in z["zeilen"]] == budget["budgets"]
        assert all(e["R1"] is not None for e in z["zeilen"])                              # R1 hat in jeder Instanz und bei jedem Budget eine Lösung
        for e in z["zeilen"]:
            assert e["H"] is None or e["H"] >= z["ref"]                                   # nichts liegt unter dem Bezug
            assert e["R1"] >= z["ref"]
    assert sum(z["ref_proven"] for z in budget["zeilen"]) == 16 and sum(1 for z in budget["zeilen"] if not z["ref_proven"]) == 8


def test_budget_zaehlungen_summieren_sich_zur_instanzzahl_und_milp_ohne_loesung_ist_null(budget):
    for typ, n, m, kap, anzahl in BUDGET_ZELLEN:
        a = ev.budget_auswertung(budget, (typ, n, m, kap))
        assert a["n"] == anzahl
        for je in a["je_b"]:
            z = je["zaehlung"]
            assert z["A besser"] + z["gleich"] + z["B besser"] + z["keine Lösung A"] + z["keine Lösung B"] + z["keine Lösung"] == anzahl
            assert je["highs"]["ohne_loesung"] == 0 and je["lag"]["ohne_loesung"] == 0


def test_budget_zellen(budget):
    """Jede Budget-Zeile der README, aus den Zählungen der eingefrorenen Tabelle gebaut, steht wörtlich in der README; dazu feste Stichproben als Literal."""
    for typ, n, m, kap, anzahl in BUDGET_ZELLEN:
        a = ev.budget_auswertung(budget, (typ, n, m, kap))
        teile = []
        for je in a["je_b"]:
            c = je["zaehlung"]
            teile.append(f"B = {de(je['B'], 1)} s: R1 {de(je['lag']['mean'])} % / `milp` {de(je['highs']['mean'])} % (R1 besser {c['A besser']}, gleich {c['gleich']}, `milp` besser {c['B besser']})")
        in_readme("; ".join(teile))
        ges = a["zeit_erreicht"] + a["zeit_zensiert"]
        if a["zeit_erreicht"]:
            in_readme(f"`milp` beweist das Optimum in {a['zeit_erreicht']} von {ges} Läufen, Median der erreichenden {de(a['zeit_median_erreichende'])} s, Bereich {de(a['zeit_bereich'][0])} bis {de(a['zeit_bereich'][1])} s")
        else:
            in_readme(f"`milp` beweist das Optimum in 0 von {ges} Läufen innerhalb von {de(a['limit'], 0)} s (zensiert)")
    c100 = {je["B"]: je for je in ev.budget_auswertung(budget, ("C", 100, 10, 80))["je_b"]}
    assert de(c100[0.2]["highs"]["mean"]) == "38,53" and c100[0.2]["zaehlung"]["A besser"] == 5 and c100[1.0]["zaehlung"]["B besser"] == 3
    d100 = {je["B"]: je for je in ev.budget_auswertung(budget, ("D", 100, 10, 80))["je_b"]}
    assert d100[1.0]["zaehlung"]["B besser"] == 4 and d100[2.0]["zaehlung"]["A besser"] == 3
    d40 = {je["B"]: je for je in ev.budget_auswertung(budget, ("D", 40, 5, 80))["je_b"]}
    assert d40[0.5]["zaehlung"]["A besser"] == 4 and d40[0.5]["zaehlung"]["B besser"] == 0
    # R1 endet vor dem Budget: Schrittzahl bei B = 5 s zwischen 44 und 444 (die Wanduhr dazu steht nur als Richtwert in der README)
    its = [e["R1_iters"] for z in budget["zeilen"] for e in z["zeilen"] if e["B"] == 5.0]
    assert (min(its), max(its)) == (44, 444)
    wall = [e["R1_wall"] for z in budget["zeilen"] for e in z["zeilen"] if e["B"] == 5.0]
    assert 0 < min(wall) < 1.0 and max(wall) < 5.0
    in_readme("nach 44 bis 444 Auswertungen")
    # Endegrund: nur der 44er-Lauf erreicht das bewiesene Optimum vor dem θ-Abbruch, die übrigen 23 Läufe enden nach 248 bis 444 Auswertungen
    kurz = [(z, e) for z in budget["zeilen"] for e in z["zeilen"] if e["B"] == 5.0 and e["R1_iters"] == 44]
    assert len(kurz) == 1 and kurz[0][0]["ref_proven"] and kurz[0][1]["R1"] == kurz[0][0]["ref"]
    lang = [i for i in its if i != 44]
    assert len(its) == 24 and len(lang) == 23 and (min(lang), max(lang)) == (248, 444)
    in_readme("23 der 24 Läufe enden wegen θ (248 bis 444 Auswertungen)")


def test_budget_zeit_bis_optimum_zensierte_nie_als_limit(budget):
    for z in budget["zeilen"]:
        if not z["ref_proven"]:
            assert all(t is None for t in z["t_opt"]), z["name"]            # nicht bewiesen heißt zensiert, kein Wert
        else:
            assert all(t is not None and t < z["limit"] for t in z["t_opt"])
