"""Kennzahlen, Zählregeln und Verdikte (reine Funktionen: `verdict_*` geben (Art, Text) zurück, die App ruft `st.<Art>(Text)`).

**Zähleinheiten (nie vermischt, in jeder Tabelle genannt):** Auswertungen von L(λ) (je Auswertung m Rucksack-DPs), Reparaturen, Sekunden (Wanduhr, nur als Richtwert),
Instanzen. Lücke = (Kosten − Bezug)/Bezug in Prozent, Bezug = bewiesenes Optimum, sonst die beste bekannte Lösung (steht jeweils dabei).
**Zählregeln:** „keine Lösung“ zählt nie als Lücke 0 und nie als Maximum, sondern in einer eigenen Spalte; „nicht bewiesen innerhalb des Limits“ ist zensiert, nie Zeit = Limit;
„besser“ heißt kleinere Kosten, Gleichstand wird getrennt gezählt."""

import math
from dataclasses import dataclass

import numpy as np

import lgh_algorithm as A
import lgh_constants as C
from lgh_check import cost_of
from lgh_scenario import make_instance


# ---------------------------------------------------------------- Zählregeln
def luecke(cost, ref):
    """Lücke in Prozent gegen den Bezug (bewiesenes Optimum oder beste bekannte Lösung); None bei fehlender Lösung (wird nie als 0 oder Maximum gezählt)."""
    return None if cost is None else 100.0 * (cost - ref) / ref


def zaehle_paar(cost_a, cost_b):
    """Gepaarter Vergleich A gegen B auf einer Instanz: 'A besser', 'gleich', 'B besser', oder 'keine Lösung A' / 'keine Lösung B' / 'keine Lösung' (nie als Sieg gezählt)."""
    if cost_a is None and cost_b is None:
        return "keine Lösung"
    if cost_a is None:
        return "keine Lösung A"
    if cost_b is None:
        return "keine Lösung B"
    return "A besser" if cost_a < cost_b else ("B besser" if cost_b < cost_a else "gleich")


def zaehle_zeit_bis_optimum(zeiten, limit):
    """Zeit bis zum bewiesenen Optimum: None (nicht bewiesen innerhalb des Limits) zählt als zensiert ('nie erreicht'), nie als Zeit = Limit. Rückgabe
    (Median der Gesamtheit oder None, Zahl erreicht, Zahl zensiert). Der Median der Gesamtheit ist nur bestimmt, wenn mehr als die Hälfte erreicht ist (sonst liegt er über dem Limit);
    daneben steht immer der Anteil der erreichenden und der Median der erreichenden (`median_der_erreichenden`)."""
    ok_ = sorted(t for t in zeiten if t is not None)
    cens = len(zeiten) - len(ok_)
    med = None
    if len(ok_) * 2 > len(zeiten):
        k = (len(zeiten) - 1) // 2
        med = ok_[k] if len(zeiten) % 2 else 0.5 * (ok_[k] + ok_[k + 1])
    return med, len(ok_), cens


def median_der_erreichenden(zeiten):
    """Median der Zeiten, die das Optimum erreichen (zensierte zählen nicht mit); None, wenn keine erreicht. Immer zusammen mit dem Anteil der erreichenden nennen."""
    ok_ = [t for t in zeiten if t is not None]
    return float(np.median(ok_)) if ok_ else None


def first_hit(raw, wert):
    """Erster Schritt (nullbasiert), dessen rohe Reparatur höchstens `wert` kostet; None, wenn nie."""
    for k, v in enumerate(raw):
        if v is not None and v <= wert:
            return k
    return None


def gap_run_min(raw):
    """Laufendes Minimum der Reparaturkosten (None = keine zulässige Reparatur an diesem Schritt) bis Schritt k, für alle k. Eine Folge, die nie steigt."""
    out, cur = [], None
    for v in raw:
        if v is not None and (cur is None or v < cur):
            cur = v
        out.append(cur)
    return out


def mittel_se(werte):
    """(Mittel, Standardfehler, n) über die vorhandenen Werte; None-Werte zählen nicht mit (n steht dabei). Standardfehler 0 bei n = 1; keine Werte: (nan, nan, 0)."""
    v = [float(x) for x in werte if x is not None]
    if not v:
        return math.nan, math.nan, 0
    se = float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0
    return float(np.mean(v)), se, len(v)


def zaehlung(paare):
    """Zählt gepaarte Ergebnisse (Zeichenketten aus `zaehle_paar`) in ein dict mit allen Schlüsseln (auch mit 0)."""
    z = {"A besser": 0, "gleich": 0, "B besser": 0, "keine Lösung A": 0, "keine Lösung B": 0, "keine Lösung": 0}
    for p in paare:
        z[p] += 1
    return z


# ---------------------------------------------------------------- Live-Rechnung des Aufstiegs (Experiment 1)
@dataclass(frozen=True)
class Settings:
    typ: str = "C"
    n: int = 24
    m: int = 4
    kap: int = 80
    seed: int = C.DEFAULT_SEED
    k: int = 30


def analysiere(typ, n, m, kap, seed, max_iter=C.K_MAX):
    """Der Aufstieg der Lagrange-Heuristik ohne Nachbesserung (R0) bis max_iter Auswertungen (oder θ < 1e-4, oder x(λ) zulässig), mit allen Multiplikatoren und Lösungen,
    dazu der Greedy mit Leiter (Start der besten bekannten Lösung) und das laufende Minimum der besten bekannten Lösung je Auswertung (None, solange keine zulässige Lösung bekannt ist)."""
    inst = make_instance(typ, n, m, seed, kap)
    g, okg = A.greedy(inst)
    g_cost = cost_of(inst, g) if okg else None
    res = A.subgradient(inst, theta0=C.THETA0, halve_after=C.HALVE, max_iter=max_iter, ls_tol=None, stop_proven=False, record=True)
    verlauf, cur = [], g_cost
    for v in res["raw"]:
        if v is not None and (cur is None or v < cur):
            cur = v
        verlauf.append(cur)
    return dict(inst=inst, res=res, g_cost=g_cost, ub_verlauf=verlauf)


def schritt_ansicht(an, k):
    """Kennzahlen der k-ten Auswertung (k ab 1; auf die vorhandene Zahl begrenzt): L_k, doppelt und offen gedeckte Fahrten, Kosten der Reparatur, beste bekannte Lösung bis dahin,
    beste Schranke bis dahin, zertifizierte Lücke (beste Lösung − bestes L)/bestes L in Prozent. Ohne zulässige Lösung: None."""
    res = an["res"]
    k = max(1, min(int(k), res["iters"]))
    cnt = res["X"][k - 1].sum(axis=0)
    best_ub = an["ub_verlauf"][k - 1]
    best_l = max(res["L"][:k])
    cert = None if best_ub is None else 100.0 * (best_ub - best_l) / best_l
    return dict(k=k, L=res["L"][k - 1], best_l=best_l, doppelt=int((cnt > 1).sum()), offen=int((cnt == 0).sum()), zulaessig_x=bool((cnt == 1).all()),
                repair=res["raw"][k - 1], best_ub=best_ub, cert=cert, iters=res["iters"])


def verdict_aufstieg(a, opt):
    """Verdikt des Experiments „Vom Preis zur Lösung“ als (Art, Text): nennt die beste bekannte Lösung und die Schranke im Verhältnis zum Optimum (falls bekannt) und sagt, was die Schranke
    belegt. `a` aus `schritt_ansicht`, `opt` das bewiesene Optimum oder None."""
    if a["zulaessig_x"]:
        return "info", (f"In der {a['k']}. Auswertung deckt x(λ) jede Fahrt genau einmal: die Lösung der Relaxation ist schon zulässig, es gibt nichts zu reparieren, "
                        f"und ihre Kosten sind gleich L = {de(a['L'])} (damit ist sie optimal).")
    if a["best_ub"] is None:
        return "warning", (f"Bis zur {a['k']}. Auswertung gelang keine zulässige Reparatur und der Greedy fand keine Lösung: Ob es überhaupt eine zulässige Zuordnung gibt, ist damit offen "
                           "(nur der Löser mit Status „unzulässig“ beweist das).")
    teil = f"Beste bekannte Lösung bis zur {a['k']}. Auswertung: {a['best_ub']}; zertifizierte Lücke zur besten Schranke {de(a['best_l'])}: **{de(a['cert'])} %**."
    if opt is None:
        return "info", teil + " Das Optimum ist für diese Instanz noch nicht bekannt (Knopf unten): ohne Optimum sieht man nur die zertifizierte Lücke."
    wahr = 100.0 * (a["best_ub"] - opt) / opt
    if wahr <= 1e-9:
        return "success", teil + f" Das Optimum ist {opt}: die Lösung **ist optimal**; die Schranke belegt davon nur, dass sie höchstens {de(a['cert'])} % daneben liegen könnte."
    return "info", teil + f" Das Optimum ist {opt}: die Lösung liegt **{de(wahr)} %** darüber; die Schranke belegt davon nur {de(a['cert'])} %."


# ---------------------------------------------------------------- Auswertung der eingefrorenen Tabellen
def _stat(werte, n_alle):
    """Kennzahlen einer Liste von Lücken (None = keine Lösung): Mittel, Standardfehler, n mit Wert, Median, Maximum, Zahl genau optimaler, Zahl ohne Lösung."""
    v = [x for x in werte if x is not None]
    mean, se, n = mittel_se(v)
    return dict(mean=mean, se=se, n=n, median=float(np.median(v)) if v else math.nan, max=max(v) if v else math.nan,
                optimal=sum(1 for x in v if abs(x) < 1e-9), ohne_loesung=n_alle - len(v), p90=float(np.percentile(v, 90)) if v else math.nan)


def _paar(a_werte, b_werte):
    """Gepaarte Differenz A − B in Prozentpunkten (negativ = A besser) über die Instanzen, auf denen beide eine Lösung haben, und die Zählung besser/gleich/schlechter."""
    d, z = [], []
    for x, y in zip(a_werte, b_werte):
        z.append(zaehle_paar(x, y))
        if x is not None and y is not None:
            d.append(x - y)
    mean, se, n = mittel_se(d)
    return dict(mean=mean, se=se, n=n, zaehlung=zaehlung(z))


def h5_auswertung(d):
    """Experiment 2, 4 (gleiche Zeit) und 5: alle Kennzahlen aus der eingefrorenen Tabelle `h5`. Lücken nur auf den Instanzen mit bewiesenem Optimum (n steht dabei)."""
    rows = d["zeilen"]
    bew = [r for r in rows if r["proven"]]

    def gl(key):
        return [luecke(r[key], r["opt"]) for r in bew]

    def staerkster(prefix):
        kandidaten = {s: mittel_se(gl(f"{prefix}_{s}"))[0] for s in ("5", "20")}
        s = min(kandidaten, key=lambda k: (math.inf if math.isnan(kandidaten[k]) else kandidaten[k]))
        return s, f"{prefix}_{s}"

    s_raw, key_raw = staerkster("G200")
    s_ls, key_ls = staerkster("G200L")
    lueck = {"G0": gl("G0"), "G200": gl(key_raw), "R0": gl("R0"), "G1": gl("G1"), "G200L": gl(key_ls), "R1": gl("R1"), "H": gl("H")}
    stat = {k: _stat(v, len(bew)) for k, v in lueck.items()}
    paare = {"R0-G0": _paar(lueck["R0"], lueck["G0"]), "R0-G200": _paar(lueck["R0"], lueck["G200"]), "R1-G1": _paar(lueck["R1"], lueck["G1"]),
             "R1-G200L": _paar(lueck["R1"], lueck["G200L"]), "R1-H": _paar(lueck["R1"], lueck["H"])}
    beweis = [r for r in rows if r["R1"] is not None and r["R1"] <= math.ceil(r["bestL"] - 1e-7)]
    cert = [100.0 * (r["R1"] - r["bestL"]) / r["bestL"] for r in rows if r["R1"] is not None]
    cert_bew = [100.0 * (r["R1"] - r["bestL"]) / r["bestL"] for r in bew if r["R1"] is not None]
    alle_g200 = {k: mittel_se(gl(k))[0] for k in ("G200_5", "G200_20", "G200L_5", "G200L_20")}
    return dict(
        n_alle=len(rows), n_bewiesen=len(bew), einstufig_scheitert=sum(1 for r in rows if not r["G0_einstufig_ok"]), leiter_scheitert=sum(1 for r in rows if r["G0"] is None),
        lueck=lueck, stat=stat, paare=paare, sigma_raw=s_raw, sigma_ls=s_ls, g200_mittel=alle_g200,
        r1_besser_g200l_anteil=paare["R1-G200L"]["zaehlung"]["A besser"] / max(1, paare["R1-G200L"]["n"]),
        n_beweis_schranke=len(beweis), cert=cert, cert_stat=_stat(cert, len(cert)), cert_bew_stat=_stat(cert_bew, len(cert_bew)),
        h_ohne_loesung=sum(1 for r in bew if r["H"] is None), h_im_budget_bewiesen=sum(1 for r in bew if r["H_status"] == 0),
        zeit_opt_median=float(np.median([r["truth_wall"] for r in bew])) if bew else math.nan, zeit_r1_median=float(np.median([r["R1_time"] for r in rows])),
        zeit_opt_schneller_als_r1=sum(1 for r in bew if r["truth_wall"] < r["R1_time"]),
        zeit_bereich_r1=(min(r["R1_time"] for r in rows), max(r["R1_time"] for r in rows)),
    )


def h8_auswertung(d, tau, K):
    """Experiment 3: Mittel ± Standardfehler der Lücken (a) bis (e) für (τ, K), mit n je Spalte, Zahl ohne Lösung bei (a), mittlerem k_τ und gepaarten Vergleichen."""
    rows = [r for r in d["zeilen"] if r["tau"] == tau and r["K"] == K]
    spalten = (("iter", "(a) ein Iterat bei k_τ"), ("run_first", "(b) Minimum der ersten K"), ("run_window", "(c) Minimum der K Iterate bis k_τ"),
               ("pert_1", "(d) gestört σ 1 %"), ("pert_4", "(d) gestört σ 4 %"), ("pert_16", "(d) gestört σ 16 %"), ("mix", "(e) eine Reparatur des Mittels"))
    out = {}
    for key, name in spalten:
        werte = [r[key] for r in rows]
        mean, se, n = mittel_se(werte)
        out[key] = dict(name=name, mean=mean, se=se, n=n, ohne_loesung=len(rows) - n)
    paare = {}
    for a, b in (("run_window", "run_first"), ("run_window", "pert_1")):
        dd = [r[a] - r[b] for r in rows if r[a] is not None and r[b] is not None]
        mean, se, n = mittel_se(dd)
        paare[f"{a}-{b}"] = dict(mean=mean, se=se, n=n, besser=sum(1 for x in dd if x < -1e-9), gleich=sum(1 for x in dd if abs(x) <= 1e-9), schlechter=sum(1 for x in dd if x > 1e-9))
    return dict(n=len(rows), k_tau=float(np.mean([r["k_tau"] for r in rows])) if rows else math.nan, spalten=out, paare=paare,
                fenster_gleich_anfang=sum(r["fenster_gleich_anfang"] for r in rows))


def budget_auswertung(d, zelle):
    """Experiment 4: je Budget die mittleren Lücken von R1 und `milp` (Bezug: bewiesenes Optimum, sonst beste bekannte Lösung), die gepaarte Zählung und die Zeit bis zum Optimum
    (Anteil der erreichenden, Median der erreichenden, zensierte). `zelle` = (typ, n, m, kap)."""
    zs = [z for z in d["zeilen"] if (z["typ"], z["n"], z["m"], z["kap"]) == tuple(zelle)]
    if not zs:
        return None
    je_b = []
    for B in d["budgets"]:
        lag, hig, paare = [], [], []
        for z in zs:
            r = next(x for x in z["zeilen"] if x["B"] == B)
            lag.append(luecke(r["R1"], z["ref"]))
            hig.append(luecke(r["H"], z["ref"]))
            paare.append(zaehle_paar(r["R1"], r["H"]))
        z_ = zaehlung(paare)
        je_b.append(dict(B=B, lag=_stat(lag, len(zs)), highs=_stat(hig, len(zs)), zaehlung=z_))
    zeiten = [t for z in zs for t in z["t_opt"]]
    limit = zs[0]["limit"]
    med, erreicht, zensiert = zaehle_zeit_bis_optimum(zeiten, limit)
    return dict(n=len(zs), bewiesen=sum(z["ref_proven"] for z in zs), je_b=je_b, limit=limit, zeit_median_gesamt=med, zeit_erreicht=erreicht, zeit_zensiert=zensiert,
                zeit_median_erreichende=median_der_erreichenden(zeiten), zeit_bereich=(min([t for t in zeiten if t is not None], default=math.nan), max([t for t in zeiten if t is not None], default=math.nan)))


def tune_auswertung(d):
    """Experiment 6: Mittel und Standardfehler der Lücke von R1 je Kombination; Abstand bester gegen schlechtester Mittelwert."""
    out = []
    for k in d["kombis"]:
        mean, se, n = mittel_se(k["werte"])
        out.append(dict(theta0=k["theta0"], halve=k["halve"], mean=mean, se=se, n=n))
    best = min(out, key=lambda x: x["mean"])
    worst = max(out, key=lambda x: x["mean"])
    return dict(kombis=out, best=best, worst=worst, abstand=worst["mean"] - best["mean"], se_summe=max(best["se"] + worst["se"], 0.0),
                n_bewiesen=sum(d["bewiesen"]), n_instanzen=len(d["instanzen"]))


# ---------------------------------------------------------------- Formatierung (Dezimalkomma wie auf der Website)
def de(x, stellen=2):
    """Zahl mit Dezimalkomma; nicht-endliche Werte als „–“."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:.{stellen}f}".replace(".", ",")


def zelle_text(typ, n, m, kap):
    return f"Typ {typ}, {n} Fahrten, {m} Fahrzeuge, Kapazität {kap} %"


# ---------------------------------------------------------------- Verdikte der eingefrorenen Experimente (reine Funktionen)
KRITERIUM_ANTEIL = 0.8


def verdict_startloesung(s):
    """Experiment 2: gleiche Ergänzung, andere Startlösung. Die drei Kriterien stehen im Kopf von lgh_tables.py und wurden vor dem Lauf festgelegt:
    (1) R0 besser als G0 in mindestens 80 % der bewiesenen Instanzen, (2) Mittel R1 − G1 um mehr als zwei Standardfehler unter 0, (3) Kontrolle zur Kandidatenzahl: R1 besser als der Greedy
    mit 200 gestörten Starts (mit Nachbesserung) in mindestens 80 % der Instanzen und im Mittel. Sind alle erfüllt: „success“, sonst „warning“ mit der Nennung des verfehlten Kriteriums."""
    n = s["n_bewiesen"]
    p0, p1, p2 = s["paare"]["R0-G0"], s["paare"]["R1-G1"], s["paare"]["R1-G200L"]
    z0, z1, z2 = p0["zaehlung"], p1["zaehlung"], p2["zaehlung"]
    st_ = s["stat"]
    k1 = z0["A besser"] >= KRITERIUM_ANTEIL * n
    k2 = p1["mean"] + 2 * p1["se"] < 0
    k3 = z2["A besser"] >= KRITERIUM_ANTEIL * p2["n"] and st_["R1"]["mean"] < st_["G200L"]["mean"]

    def ja(x):
        return "erfüllt" if x else "**nicht erfüllt**"

    kopf = (f"Vorab festgelegte Kriterien: (1) R0 besser als G0 in mindestens 80 % der Instanzen: {ja(k1)} ({z0['A besser']} von {n}). "
            f"(2) R1 − G1 um mehr als zwei Standardfehler unter 0: {ja(k2)} ({de(p1['mean'])} ± {de(p1['se'])} Prozentpunkte). "
            f"(3) Kontrolle zur Zahl der Versuche, R1 besser als ein Greedy mit 200 gestörten Starts in mindestens 80 % der Instanzen und im Mittel: {ja(k3)} "
            f"({z2['A besser']} von {p2['n']}, also {de(100.0 * z2['A besser'] / max(1, p2['n']), 0)} %). ")
    teil1 = (f"Ohne Nachbesserung liegt die Reparatur aus den Preisen (R0) im Mittel {de(st_['R0']['mean'])} % über dem Optimum, der Regret-Greedy mit Leiter (G0) {de(st_['G0']['mean'])} % "
             f"({n} Instanzen mit bewiesenem Optimum, gleiche Ergänzungsroutine): R0 − G0 = {de(p0['mean'])} ± {de(p0['se'])} Prozentpunkte; R0 besser in {z0['A besser']}, "
             f"gleich in {z0['gleich']}, schlechter in {z0['B besser']} Instanzen. ")
    teil2 = (f"Mit Nachbesserung: R1 {de(st_['R1']['mean'])} % gegen G1 {de(st_['G1']['mean'])} % (besser {z1['A besser']}, gleich {z1['gleich']}, schlechter {z1['B besser']}); R1 startet mit dem Greedy als Anfangslösung, dieser Vergleich ist deshalb kein unabhängiger Test. ")
    teil3 = (f"Ein Greedy mit 200 gestörten Starts (Rauschen {s['sigma_ls']} % der mittleren Kosten, ebenfalls nachgebessert) liegt bei {de(st_['G200L']['mean'])} % und damit "
             f"unter G1, aber über R1: R1 besser in {z2['A besser']}, gleich in {z2['gleich']}, schlechter in {z2['B besser']} Instanzen; ein Teil des Vorsprungs gegen G1 ist also die Zahl der Versuche, "
             "nicht allein die Startlösung (gegen diesen gestörten Greedy; andere Störungen sind nicht gemessen). ")
    teil4 = (f"Der Greedy mit nur einer Stufe (κ = 0) findet in {s['einstufig_scheitert']} von {s['n_alle']} Instanzen keine zulässige Lösung, mit Leiter in {s['leiter_scheitert']}. "
             "Gilt für dieses Raster (Typ C und D, 20 bis 100 Fahrten, 5 bis 10 Fahrzeuge, Kapazität 80 und 90 %), diese Python-Umsetzung und diesen Greedy.")
    return ("success" if (k1 and k2 and k3) else "warning"), kopf + teil1 + teil2 + teil3 + teil4


def verdict_gleiche_zeit(s):
    """Gleiche Zeit im Raster (Experiment 4): R1 gegen `milp` mit der Zeit von R1 (mindestens 0,1 s), gepaart. Wanduhr: Richtwert, eingefroren."""
    p = s["paare"]["R1-H"]
    z = p["zaehlung"]
    h = s["stat"]["H"]
    lo, hi = s["zeit_bereich_r1"]
    return "info", (f"Im Raster mit der Zeit von R1 als Budget (mindestens 0,1 s, R1 selbst {de(lo, 2)} bis {de(hi, 2)} s) liegt `milp` ohne Warmstart im Mittel {de(h['mean'])} % über dem Optimum "
                    f"(Median {de(h['median'])} %, Maximum {de(h['max'])} %), R1 {de(s['stat']['R1']['mean'])} %: R1 − `milp` = {de(p['mean'])} ± {de(p['se'])} Prozentpunkte; R1 besser in {z['A besser']}, "
                    f"gleich in {z['gleich']}, `milp` besser in {z['B besser']} von {p['n']} Instanzen, `milp` ohne Lösung in {s['h_ohne_loesung']}. Der Mittelwert wird von wenigen Ausreißern bestimmt; "
                    f"der Median ist die ehrlichere Zahl. `milp` beweist das Optimum im Median nach {de(s['zeit_opt_median'])} s, R1 braucht im Median {de(s['zeit_r1_median'])} s; "
                    f"`milp` ist bis zum Optimum schneller als R1 in {s['zeit_opt_schneller_als_r1']} von {s['n_bewiesen']} Instanzen. Wanduhr dieses Rechners, Richtwerte.")


def verdict_warten(a, tau, K):
    """Experiment 3 (Kontrolle zu H8): was bringt das Warten? Nennt das einzelne Iterat, die besten von K und die gestörten Multiplikatoren in derselben Zähleinheit (Lücke in %, K Reparaturen)."""
    sp = a["spalten"]
    if a["n"] == 0:
        return "warning", "Für diese Wahl gibt es keine Instanz in der Tabelle."
    c, b, d1, e, it = sp["run_window"], sp["run_first"], sp["pert_1"], sp["mix"], sp["iter"]
    text = (f"Bei τ = {de(tau, 3)} (nach im Mittel {de(a['k_tau'], 0)} Auswertungen, {a['n']} Instanzen) liegt ein einzelnes Iterat bei {de(it['mean'])} % (n = {it['n']}), das Minimum aus {K} Reparaturen der "
            f"Iterate bis dahin bei {de(c['mean'])} %, das Minimum aus {K} Reparaturen gestörter Multiplikatoren (σ = 1 % der mittleren Kosten um das beste λ) bei {de(d1['mean'])} %; "
            f"eine einzige Reparatur des Mittels der Lösungen x(λ) über das Fenster bei {de(e['mean'])} %. ")
    if it["ohne_loesung"]:
        text += f"Beim einzelnen Iterat gelang in {it['ohne_loesung']} Instanzen keine zulässige Reparatur (nicht mitgezählt). "
    if a["fenster_gleich_anfang"] > 0:
        text += (f"Achtung: In {a['fenster_gleich_anfang']} von {a['n']} Instanzen ist das Fenster bis τ gleich den ersten {K} Auswertungen, dort sagt der Vergleich (c) gegen (b) nichts über die Nähe zu L* "
                 "(gemessen wird dann zweimal dasselbe). ")
    text += "Gilt für diese 24 erfundenen Instanzen (Typ C und D, 20 bis 60 Fahrten, Kapazität 80 %); λ* der Störung ist erst im Rückblick bekannt."
    return "info", text


def verdict_budget(zelle, a, B):
    """Experiment 4 (Verfahrenswahl): Zählung je Zelle und Budget, nie eine Schlagzeile. `a` aus `budget_auswertung`, `zelle` = (typ, n, m, kap)."""
    je = next(x for x in a["je_b"] if x["B"] == B)
    z = je["zaehlung"]
    bezug = ("bewiesenes Optimum" if a["bewiesen"] == a["n"] else ("beste bekannte Lösung, das Optimum ist in dieser Zelle nicht bewiesen" if a["bewiesen"] == 0
                                                                else "bewiesenes Optimum, sonst beste bekannte Lösung"))
    vorn = "die Lagrange-Heuristik liegt vorn" if z["A besser"] > z["B besser"] else ("`milp` liegt vorn" if z["B besser"] > z["A besser"] else "gleichauf")
    text = (f"{zelle_text(*zelle)}, Budget {de(B, 1)} s, {a['n']} Instanzen: Lagrange-Heuristik R1 im Mittel {de(je['lag']['mean'])} %, `milp` {de(je['highs']['mean'])} % "
            f"(Bezug: {bezug}); R1 besser in {z['A besser']}, gleich in {z['gleich']}, "
            f"`milp` besser in {z['B besser']} Instanzen: {vorn}")
    if je["highs"]["ohne_loesung"]:
        text += f"; `milp` hat in {je['highs']['ohne_loesung']} Instanzen noch keine Lösung (nicht als Sieg gezählt)"
    text += ". Zählungen, keine Signifikanz; gilt für diese Zelle, diesen Python-Eigenbau gegen C++, `milp` ohne Warmstart, Wanduhr dieses Rechners (Richtwerte)."
    return "info", text


def verdict_zeit_opt(a):
    """Zeit bis zum bewiesenen Optimum (`milp`): Anteil der erreichenden und Median der erreichenden nebeneinander, zensierte nie als Limit gezählt."""
    ges = a["zeit_erreicht"] + a["zeit_zensiert"]
    med = "nicht bestimmt" if a["zeit_median_erreichende"] is None else f"{de(a['zeit_median_erreichende'])} s"
    bereich = "" if a["zeit_erreicht"] == 0 else f", Bereich {de(a['zeit_bereich'][0])} bis {de(a['zeit_bereich'][1])} s"
    text = (f"`milp` beweist das Optimum in {a['zeit_erreicht']} von {ges} Läufen innerhalb von {de(a['limit'], 0)} s (Median der erreichenden {med}{bereich}); "
            f"{a['zeit_zensiert']} Läufe sind zensiert und zählen nie als Zeit = Limit.")
    return "info", text


def verdict_nicht_loeser(s):
    """Experiment 5: die Reparatur ist nicht der Löser: Verteilung der Lücke von R1 und was die Schranke beweist."""
    r = s["stat"]["R1"]
    n = s["n_bewiesen"]
    cs = s["cert_bew_stat"]
    text = (f"R1 ist in {r['optimal']} von {n} Instanzen mit bewiesenem Optimum optimal; Median {de(r['median'])} %, 90. Perzentil {de(r['p90'])} %, Maximum {de(r['max'])} %. "
            f"Die Schranke beweist die Optimalität von R1 nur in {s['n_beweis_schranke']} von {s['n_alle']} Instanzen (R1 ≤ aufgerundetes bestes L); die zertifizierte Lücke (R1 − bestes L)/bestes L "
            f"liegt im Mittel bei {de(cs['mean'])} % (Median {de(cs['median'])} %, Maximum {de(cs['max'])} %), also über der wahren Lücke. "
            "Gilt für dieses Raster und diese Reparatur.")
    return ("warning" if r["max"] > 0 else "success"), text


def verdict_empfindlichkeit(t):
    """Experiment 6: Empfindlichkeit gegen θ0 und die Halbierung (Abstimmung auf getrennten Zufalls-Seeds, Rolle „abstimmen“)."""
    b, w = t["best"], t["worst"]
    if t["abstand"] < t["se_summe"]:
        text = (f"Auf {t['n_bewiesen']} Instanzen (Abstimmungs-Seeds, getrennt von den Mess-Seeds) liegen die sechs Kombinationen im Mittel zwischen {de(b['mean'], 3)} % (θ0 = {de(b['theta0'], 0)}, "
                f"Halbierung nach {b['halve']}) und {de(w['mean'], 3)} % (θ0 = {de(w['theta0'], 0)}, nach {w['halve']}): der Abstand {de(t['abstand'], 3)} Prozentpunkte ist kleiner als die Summe ihrer "
                f"Standardfehler ({de(t['se_summe'], 3)}). Der Unterschied lässt sich also bei dieser Zahl von Instanzen nicht vom Zufall trennen (das schließt einen kleinen echten Unterschied nicht aus; die Summe der Standardfehler ist keine Signifikanzaussage). Für andere Größen und Kapazitäten nicht untersucht.")
        return "success", text
    text = (f"Auf {t['n_bewiesen']} Instanzen liegt die beste Kombination (θ0 = {de(b['theta0'], 0)}, Halbierung nach {b['halve']}) bei {de(b['mean'], 3)} %, die schlechteste (θ0 = {de(w['theta0'], 0)}, "
            f"nach {w['halve']}) bei {de(w['mean'], 3)} %: der Abstand {de(t['abstand'], 3)} Prozentpunkte ist größer als die Summe der Standardfehler ({de(t['se_summe'], 3)}). "
            "Die Wahl von θ0 und der Halbierung ist hier nicht gleichgültig.")
    return "warning", text


def verdict_vergleich_instanz(kosten, opt):
    """Live-Vergleich der Verfahren auf der Instanz der Seitenleiste. `kosten`: {Name: Kosten oder None}, `opt`: Optimum oder None. Nennt, wer vorn liegt, und den Fall ohne Unterschied."""
    namen = {"G0": "Greedy mit Leiter", "G1": "Greedy mit Nachbesserung", "R0": "Reparatur aus den Preisen (R0)", "R1": "Reparatur mit Nachbesserung (R1)"}
    if kosten["G0"] is None and kosten["R0"] is None:
        return "warning", "Weder der Greedy mit Leiter noch die Reparatur fand eine zulässige Lösung: ob es eine gibt, ist offen."
    teile = []
    for k, name in namen.items():
        v = kosten[k]
        if v is None:
            teile.append(f"{name}: keine Lösung")
        elif opt is None:
            teile.append(f"{name}: {v}")
        else:
            teile.append(f"{name}: {v} ({de(100.0 * (v - opt) / opt)} % über dem Optimum)")
    ref = "" if opt is None else f" (Optimum {opt})"
    if kosten["G1"] is not None and kosten["R1"] is not None and kosten["R1"] == kosten["G1"]:
        return "info", "Auf dieser Instanz gleichen sich Greedy und Reparatur mit Nachbesserung: " + "; ".join(teile) + ref + ". Hier macht die Startlösung aus den Preisen keinen Unterschied."
    return "info", "; ".join(teile) + ref + "."


def verdict_duell(B, lag, highs, ref, ref_art):
    """Live-Duell: Lagrange R1 und `milp` mit demselben Zeitbudget B auf der Instanz der Seitenleiste. `ref_art`: „Optimum“ oder „beste bekannte Lösung“."""
    if lag is None and highs is None:
        return "warning", f"Weder R1 noch `milp` fand bei B = {de(B, 1)} s eine Lösung."
    def teil(name, v):
        return f"{name} {v} ({de(100.0 * (v - ref) / ref)} % über {ref_art} {ref})" if v is not None else f"{name} noch keine Lösung (zählt nicht als Sieg der anderen)"
    return "info", (f"Bei B = {de(B, 1)} s auf dieser einen Instanz: {teil('Lagrange R1', lag)}; {teil('`milp`', highs)}. Eine Instanz ist eine Zählung von eins: gilt für diese Instanz, diesen "
                    "Rechner und diese Wanduhr; in der Cloud können die Verhältnisse anders liegen (Python-Eigenbau gegen C++).")
