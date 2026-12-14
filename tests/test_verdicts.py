"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Kennzahlen, nicht Seeds. Damit prüft der Test die Grenzen (80 % der Instanzen, zwei Standardfehler, Mittel gegen Mittel)
und jede genannte Zahl direkt, sowie jeden Zweig (Gerät mit und ohne Optimum, ohne Lösung, nicht bewiesen, zensiert)."""

import math

import numpy as np

import lgh_evaluation as ev


# ---------------------------------------------------------------- Zählregeln
def test_luecke_none_ist_nie_null():
    assert ev.luecke(None, 100) is None
    assert ev.luecke(102, 100) == 2.0 and ev.luecke(100, 100) == 0.0


def test_zaehle_paar_alle_faelle():
    assert ev.zaehle_paar(3, 4) == "A besser" and ev.zaehle_paar(4, 3) == "B besser" and ev.zaehle_paar(3, 3) == "gleich"
    assert ev.zaehle_paar(None, 3) == "keine Lösung A" and ev.zaehle_paar(3, None) == "keine Lösung B" and ev.zaehle_paar(None, None) == "keine Lösung"
    z = ev.zaehlung(["A besser", "A besser", "gleich", "keine Lösung B"])
    assert z["A besser"] == 2 and z["gleich"] == 1 and z["keine Lösung B"] == 1 and z["B besser"] == 0 and z["keine Lösung A"] == 0 and z["keine Lösung"] == 0


def test_zeit_bis_optimum_zensiert_nie_als_limit():
    med, erreicht, zens = ev.zaehle_zeit_bis_optimum([1.0, 2.0, 3.0, None], 30.0)
    assert (erreicht, zens) == (3, 1) and med == 2.5                       # 4 Läufe, 3 erreicht: Median der Gesamtheit liegt zwischen 2. und 3. Wert
    med, erreicht, zens = ev.zaehle_zeit_bis_optimum([1.0, None, None, None], 30.0)
    assert med is None and (erreicht, zens) == (1, 3)                      # weniger als die Hälfte: Median läge über dem Limit, wird nicht erfunden
    assert ev.median_der_erreichenden([1.0, 5.0, None, None, None]) == 3.0
    assert ev.median_der_erreichenden([None, None]) is None
    med, erreicht, zens = ev.zaehle_zeit_bis_optimum([2.0, 4.0, 6.0], 30.0)
    assert med == 4.0 and zens == 0


def test_first_hit_und_laufendes_minimum():
    raw = [None, 10, 8, None, 9, 7]
    assert ev.first_hit(raw, 8) == 2 and ev.first_hit(raw, 7) == 5 and ev.first_hit(raw, 6) is None
    assert ev.gap_run_min(raw) == [None, 10, 8, 8, 8, 7]


def test_mittel_se_randfaelle():
    m, se, n = ev.mittel_se([1.0, None, 3.0])
    assert m == 2.0 and n == 2 and math.isclose(se, 1.0)                    # Standardfehler = s/√n = 1,414/1,414
    assert ev.mittel_se([5.0]) == (5.0, 0.0, 1)
    m, se, n = ev.mittel_se([None])
    assert n == 0 and math.isnan(m) and math.isnan(se)


def test_de_dezimalkomma_und_nichtendlich():
    assert ev.de(3.14159) == "3,14" and ev.de(2.0, 0) == "2" and ev.de(None) == "–" and ev.de(float("nan")) == "–" and ev.de(0.5, 1) == "0,5"


# ---------------------------------------------------------------- Verdikt des Aufstiegs
def _a(**kw):
    a = dict(k=5, L=100.0, best_l=100.5, doppelt=2, offen=1, zulaessig_x=False, repair=105, best_ub=104, cert=3.5, iters=40)
    a.update(kw)
    return a


def test_aufstieg_x_zulaessig():
    kind, text = ev.verdict_aufstieg(_a(zulaessig_x=True, L=77.5), None)
    assert kind == "info" and "5. Auswertung" in text and "77,50" in text and "schon zulässig" in text


def test_aufstieg_ohne_loesung_ist_warnung_und_behauptet_nie_unzulaessig():
    kind, text = ev.verdict_aufstieg(_a(best_ub=None, repair=None, cert=None), None)
    assert kind == "warning" and "offen" in text and "unzulässig" in text and "Status" in text


def test_aufstieg_ohne_optimum_nennt_nur_die_zertifizierte_luecke():
    kind, text = ev.verdict_aufstieg(_a(), None)
    assert kind == "info" and "104" in text and "3,50 %" in text and "100,50" in text and "noch nicht bekannt" in text


def test_aufstieg_mit_optimum_gleich_und_darueber():
    kind, text = ev.verdict_aufstieg(_a(best_ub=104, cert=3.5), 104)
    assert kind == "success" and "ist optimal" in text and "höchstens 3,50 %" in text
    kind, text = ev.verdict_aufstieg(_a(best_ub=104, cert=3.5), 100)
    assert kind == "info" and "4,00 %" in text and "belegt davon nur 3,50 %" in text      # (104 − 100)/100


# ---------------------------------------------------------------- Experiment: gleiche Ergänzung, andere Startlösung
def _stat(mean, se=0.1, median=0.0):
    return dict(mean=mean, se=se, n=45, median=median, max=1.0, optimal=3, ohne_loesung=0, p90=0.5)


def _paar(mean, se, besser, gleich, schlechter, n=45):
    return dict(mean=mean, se=se, n=n, zaehlung=dict(**{"A besser": besser, "gleich": gleich, "B besser": schlechter}, **{"keine Lösung A": 0, "keine Lösung B": 0, "keine Lösung": 0}))


def _s(r0g0=(-4.0, 1.0, 45, 0, 0), r1g1=(-2.5, 0.3, 44, 1, 0), r1g200=(-1.3, 0.2, 36, 8, 1)):
    return dict(n_alle=48, n_bewiesen=45, einstufig_scheitert=32, leiter_scheitert=0, sigma_raw=5, sigma_ls=5,
                stat=dict(G0=_stat(5.07), G1=_stat(2.68), R0=_stat(0.19), R1=_stat(0.14), G200L=_stat(1.45), G200=_stat(1.97), H=_stat(2.46)),
                paare={"R0-G0": _paar(r0g0[0], r0g0[1], *r0g0[2:]), "R1-G1": _paar(r1g1[0], r1g1[1], *r1g1[2:]), "R1-G200L": _paar(r1g200[0], r1g200[1], *r1g200[2:])})


def test_startloesung_alle_kriterien_erfuellt_ist_success_und_nennt_jede_zahl():
    kind, text = ev.verdict_startloesung(_s())
    assert kind == "success"
    for teil in ("45 von 45" if False else "(45 von 45)", "-4,00 ± 1,00", "-2,50 ± 0,30", "besser 44, gleich 1, schlechter 0", "5,07 %", "2,68 %", "0,14 %", "0,19 %", "1,45 %",
                 "36 von 45", "80 %", "32 von 48", "mit Leiter in 0", "Typ C und D"):
        assert teil in text, teil


def test_startloesung_schwelle_80_prozent_ist_einschliesslich():
    assert ev.verdict_startloesung(_s(r1g200=(-1.3, 0.2, 36, 8, 1)))[0] == "success"       # 36 von 45 = 80 %
    kind, text = ev.verdict_startloesung(_s(r1g200=(-1.3, 0.2, 35, 9, 1)))                  # 35 von 45 = 77,8 %
    assert kind == "warning" and "(3) Kontrolle" in text and "nicht erfüllt" in text and "78 %" in text


def test_startloesung_zwei_standardfehler_grenze():
    assert ev.verdict_startloesung(_s(r1g1=(-0.5, 0.2, 40, 4, 1)))[0] == "success"          # −0,5 + 0,4 < 0
    assert ev.verdict_startloesung(_s(r1g1=(-0.5, 0.25, 40, 4, 1)))[0] == "warning"         # −0,5 + 0,5 = 0 ist nicht kleiner als 0
    kind, text = ev.verdict_startloesung(_s(r1g1=(-0.5, 0.3, 40, 4, 1)))
    assert kind == "warning" and "(2) R1 − G1 um mehr als zwei Standardfehler unter 0: **nicht erfüllt**" in text


def test_startloesung_kriterium_eins_80_prozent_von_45():
    assert ev.verdict_startloesung(_s(r0g0=(-4.0, 1.0, 36, 9, 0)))[0] == "success"          # genau 80 %
    kind, text = ev.verdict_startloesung(_s(r0g0=(-4.0, 1.0, 35, 10, 0)))
    assert kind == "warning" and "(1) R0 besser als G0 in mindestens 80 % der Instanzen: **nicht erfüllt**" in text


def test_startloesung_mittel_kriterium_der_kontrolle():
    s = _s()
    s["stat"]["R1"] = _stat(1.5)                                                              # R1 schlechter als G200L im Mittel
    kind, _ = ev.verdict_startloesung(s)
    assert kind == "warning"


# ---------------------------------------------------------------- gleiche Zeit, Warten, Budget, Nicht-Löser, Empfindlichkeit
def test_gleiche_zeit_nennt_mittel_median_und_zaehlung():
    s = _s()
    s.update(h_ohne_loesung=0, zeit_opt_median=0.98, zeit_r1_median=0.18, zeit_opt_schneller_als_r1=7, zeit_bereich_r1=(0.011, 0.71))
    s["paare"]["R1-H"] = _paar(-2.3, 1.3, 23, 15, 7)
    s["stat"]["H"] = dict(mean=2.46, se=1.29, n=45, median=0.24, max=51.75, optimal=15, ohne_loesung=0, p90=2.9)
    kind, text = ev.verdict_gleiche_zeit(s)
    assert kind == "info"
    for teil in ("2,46 %", "0,24 %", "51,75 %", "23", "15", "7 von 45", "0,98 s", "0,18 s", "0,01 bis 0,71 s", "-2,30 ± 1,30"):
        assert teil in text, teil


def _h8():
    sp = {k: dict(name=k, mean=v, se=0.1, n=24, ohne_loesung=0) for k, v in (("iter", 1.0), ("run_first", 0.5), ("run_window", 0.4), ("pert_1", 0.3), ("pert_4", 0.6), ("pert_16", 0.9), ("mix", 2.0))}
    sp["iter"]["ohne_loesung"] = 2
    return dict(n=24, k_tau=80.4, spalten=sp, paare={}, fenster_gleich_anfang=3)


def test_warten_nennt_jede_spalte_ohne_loesung_und_fensterfall():
    kind, text = ev.verdict_warten(_h8(), 0.99, 40)
    assert kind == "info"
    for teil in ("0,990", "im Mittel 80 Auswertungen", "24 Instanzen", "1,00 % (n = 24)", "0,40 %", "0,30 %", "2,00 %", "40 Reparaturen", "in 2 Instanzen keine zulässige", "In 3 von 24 Instanzen"):
        assert teil in text, teil
    h = _h8()
    h["fenster_gleich_anfang"] = 0
    h["spalten"]["iter"]["ohne_loesung"] = 0
    text = ev.verdict_warten(h, 0.999, 10)[1]
    assert "Achtung" not in text and "keine zulässige" not in text
    assert ev.verdict_warten(dict(n=0, spalten={}, k_tau=math.nan, fenster_gleich_anfang=0), 0.99, 10)[0] == "warning"


def _bud(h_ohne=0, bew=5):
    je = [dict(B=b, lag=dict(mean=0.5, se=0.1, n=5, ohne_loesung=0), highs=dict(mean=2.0, se=0.5, n=5 - h_ohne, ohne_loesung=h_ohne), zaehlung=dict(**{"A besser": 3, "gleich": 1, "B besser": 1}, **{"keine Lösung A": 0, "keine Lösung B": h_ohne, "keine Lösung": 0}))
          for b in (0.2, 1.0)]
    return dict(n=5, bewiesen=bew, je_b=je, limit=30.0, zeit_median_gesamt=None, zeit_erreicht=3, zeit_zensiert=2, zeit_median_erreichende=1.5, zeit_bereich=(0.4, 12.0))


def test_budget_zaehlung_vorn_und_ohne_loesung():
    zelle = ("C", 40, 5, 80)
    kind, text = ev.verdict_budget(zelle, _bud(), 1.0)
    assert kind == "info" and "Typ C, 40 Fahrten, 5 Fahrzeuge, Kapazität 80 %" in text and "Budget 1,0 s" in text and "R1 besser in 3, gleich in 1" in text
    assert "die Lagrange-Heuristik liegt vorn" in text and "bewiesenes Optimum)" in text and "noch keine Lösung" not in text
    kind, text = ev.verdict_budget(zelle, _bud(h_ohne=2, bew=3), 0.2)
    assert "beste bekannte Lösung, das Optimum" in ev.verdict_budget(zelle, _bud(bew=0), 1.0)[1]
    assert "`milp` hat in 2 Instanzen noch keine Lösung (nicht als Sieg gezählt)" in text and "sonst beste bekannte Lösung" in text
    b = _bud()
    for je in b["je_b"]:
        je["zaehlung"]["A besser"], je["zaehlung"]["B besser"] = 1, 3
    assert "`milp` liegt vorn" in ev.verdict_budget(zelle, b, 1.0)[1]
    for je in b["je_b"]:
        je["zaehlung"]["A besser"], je["zaehlung"]["B besser"] = 2, 2
    assert "gleichauf" in ev.verdict_budget(zelle, b, 1.0)[1]


def test_zeit_opt_zensierte_nie_als_limit():
    kind, text = ev.verdict_zeit_opt(_bud())
    assert kind == "info" and "3 von 5 Läufen" in text and "1,50 s" in text and "0,40 bis 12,00 s" in text and "2 Läufe sind zensiert" in text and "30 s" in text
    b = _bud()
    b["zeit_median_erreichende"], b["zeit_erreicht"], b["zeit_zensiert"], b["zeit_bereich"] = None, 0, 5, (math.nan, math.nan)
    text = ev.verdict_zeit_opt(b)[1]
    assert "nicht bestimmt" in text and "0 von 5 Läufen" in text and "Bereich" not in text and "5 Läufe sind zensiert" in text


def test_nicht_loeser_art_und_zahlen():
    s = _s()
    s.update(n_beweis_schranke=8, cert_bew_stat=dict(mean=0.40, median=0.34, max=1.07))
    s["stat"]["R1"] = dict(mean=0.14, se=0.03, n=45, median=0.0, max=0.83, optimal=27, ohne_loesung=0, p90=0.48)
    kind, text = ev.verdict_nicht_loeser(s)
    assert kind == "warning"
    for teil in ("27 von 45", "Median 0,00 %", "0,48 %", "0,83 %", "nur in 8 von 48", "0,40 %", "0,34 %", "1,07 %"):
        assert teil in text, teil
    s["stat"]["R1"]["max"] = 0.0
    assert ev.verdict_nicht_loeser(s)[0] == "success"


def _tune(abstand_klein=True):
    kombis = [dict(theta0=1.0, halve=5, mean=0.20, se=0.05, n=12), dict(theta0=2.0, halve=10, mean=0.18 if abstand_klein else 0.50, se=0.05, n=12)]
    return ev.tune_auswertung(dict(kombis=[dict(theta0=k["theta0"], halve=k["halve"], werte=[k["mean"]] * 12 if False else _verteilt(k["mean"], k["se"])) for k in kombis],
                                   bewiesen=[1] * 11 + [0], instanzen=list(range(12))))


def _verteilt(mean, se, n=12):
    """12 Werte mit gegebenem Mittel und Standardfehler (symmetrisch um das Mittel)."""
    sd = se * math.sqrt(n)
    x = np.linspace(-1.0, 1.0, n)
    x = x / np.std(x, ddof=1) * sd
    return [float(mean + v) for v in x]


def test_empfindlichkeit_beide_zweige():
    t = _tune(True)
    assert t["n_bewiesen"] == 11 and t["n_instanzen"] == 12
    kind, text = ev.verdict_empfindlichkeit(t)
    assert kind == "success" and "ist kleiner als die Summe" in text and "11 Instanzen" in text
    kind, text = ev.verdict_empfindlichkeit(_tune(False))
    assert kind == "warning" and "ist größer als die Summe" in text and "nicht gleichgültig" in text


# ---------------------------------------------------------------- Vergleich auf der Instanz, Duell
def test_vergleich_instanz_zweige():
    k = dict(G0_einstufig=None, G0=110, G1=105, R0=103, R1=101)
    kind, text = ev.verdict_vergleich_instanz(k, 100)
    assert kind == "info" and "Greedy mit Leiter: 110 (10,00 % über dem Optimum)" in text and "Reparatur mit Nachbesserung (R1): 101 (1,00 %" in text and "(Optimum 100)" in text
    _, text = ev.verdict_vergleich_instanz(k, None)
    assert "Greedy mit Leiter: 110;" in text and "Optimum" not in text
    k2 = dict(G0_einstufig=None, G0=110, G1=101, R0=103, R1=101)
    _, text = ev.verdict_vergleich_instanz(k2, 100)
    assert "gleichen sich" in text and "keinen Unterschied" in text
    k3 = dict(G0_einstufig=None, G0=None, G1=None, R0=103, R1=101)
    assert "Greedy mit Leiter: keine Lösung" in ev.verdict_vergleich_instanz(k3, 100)[1]
    assert ev.verdict_vergleich_instanz(dict(G0_einstufig=None, G0=None, G1=None, R0=None, R1=None), 100)[0] == "warning"


def test_duell_zweige():
    kind, text = ev.verdict_duell(1.0, 101, 103, 100, "Optimum")
    assert kind == "info" and "B = 1,0 s" in text and "Lagrange R1 101 (1,00 % über Optimum 100)" in text and "`milp` 103 (3,00 % über Optimum 100)" in text and "Eine Instanz" in text
    _, text = ev.verdict_duell(0.2, 101, None, 100, "beste bekannte Lösung")
    assert "`milp` noch keine Lösung (zählt nicht als Sieg der anderen)" in text and "über beste bekannte Lösung 100" in text
    assert ev.verdict_duell(0.2, None, None, 100, "Optimum")[0] == "warning"
