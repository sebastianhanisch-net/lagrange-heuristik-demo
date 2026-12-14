"""Messläufe und eingefrorene Tabellen. Die teuren Raster liegen als JSON in `data/`; der Erzeuger `tools/lgh_make_tables.py` schreibt sie, `--check` rechnet den
deterministischen Teil neu und vergleicht (Kosten, Schrittzahlen: als Band bzw. Gleichheit ganzer Zahlen; **Sekunden nie**: Wanduhr ist ein Richtwert dieses Rechners).

Entscheidungskriterien, **vor** den Läufen festgelegt (und so in die Befunde der README übernommen):
  H5 (Experiment 2): „Die Startlösung aus den Preisen macht den Unterschied“ gilt, wenn die gepaarte Differenz R0 − G0 (reine Reparatur gegen Greedy mit Leiter, gleiche Ergänzung) in der
     großen Mehrheit der bewiesenen Instanzen negativ ist UND das Mittel von R1 − G1 klar unter 0 liegt (Standardfehler). Kontrolle zur Kandidatenzahl: ein Greedy mit 200 gestörten Starts
     (σ = 5 % und 20 % der mittleren Kosten, jeweils mit Nachbesserung wie R1) bleibt im Mittel über R1 und in mindestens 80 % der bewiesenen Instanzen schlechter als R1; sonst wird die Botschaft
     eingeschränkt. Als Gegner zählt die bessere der beiden Stärken (der stärkste Gegner, nie der Strohmann).
  Gegenkante: gleiche Zeit gegen `milp` (Experiment 4) wird als Zählung je Zelle und Budget gemeldet, nie als Schlagzeile.
  H8 (Experiment 3): das einzelne Iterat nahe L* ist wesentlich schlechter als das Minimum aus K Reparaturen (Faktor ≥ 2 im Mittel); ein Großteil des Wartegewinns kommt vom Sammeln, wenn die
     Reparaturen gestörter Multiplikatoren (σ = 1 %) bei K ≥ 40 höchstens 0,5 Prozentpunkte hinter dem Fenster nahe L* liegen.
  Abstimmung (Experiment 6): sechs Kombinationen (θ0 ∈ {1, 2}, Halbierung nach {5, 10, 20}) auf Instanzen der Rolle „abstimmen“ (getrennt von „messen“); sie unterscheiden sich nicht, wenn der
     Abstand des besten zum schlechtesten Mittel kleiner als die größere der beiden Standardfehler-Summen ist.
Zähleinheiten: Auswertungen von L(λ) (Schrittzahl), Instanzen, Sekunden (nur Budget-Experiment und Zeit bis Optimum, Richtwerte)."""

import json
import math
import time
from pathlib import Path

import numpy as np

import lgh_algorithm as A
from lgh_check import check_feasible, cost_of
from lgh_rng import SplitMix64
from lgh_scenario import make_instance, seed_of

DATA = Path(__file__).resolve().parent / "data"
THETA0, HALVE = 2.0, 10

H5_CELLS = [("C", 20, 5, 80), ("C", 40, 5, 80), ("C", 40, 5, 90), ("C", 60, 10, 80), ("C", 100, 10, 80), ("D", 20, 5, 80), ("D", 40, 5, 80), ("D", 40, 5, 90)]
H5_REPS = 6
H5_LIMIT = 30.0
TUNE_CELLS = [("C", 40, 5, 80), ("C", 60, 10, 90), ("D", 30, 5, 80), ("D", 40, 5, 90)]
TUNE_REPS = 3
TUNE_GRID = [(1.0, 5), (1.0, 10), (1.0, 20), (2.0, 5), (2.0, 10), (2.0, 20)]
H8_CELLS = [("C", 20, 5), ("C", 40, 5), ("C", 60, 10), ("D", 20, 5), ("D", 30, 5), ("D", 40, 5)]
H8_REPS = 4
H8_STEPS = 400
H8_TAUS = (0.99, 0.999)
H8_KS = (10, 40, 100)
H8_SIG = (0.01, 0.04, 0.16)
# (Typ, n, m, Kapazität, Instanzen, Wiederholungen der Zeit bis Optimum, Limit in s)
BUDGET_CELLS = [("C", 40, 5, 80, 6, 3, 30.0), ("C", 100, 10, 80, 5, 3, 30.0), ("D", 40, 5, 80, 5, 2, 20.0), ("D", 60, 10, 80, 4, 1, 20.0), ("D", 100, 10, 80, 4, 1, 20.0)]
BUDGETS = (0.2, 0.5, 1.0, 2.0, 5.0)
SIGMAS_G200 = (0.05, 0.20)


def load(name):
    """Liest eine eingefrorene Tabelle aus data/<name>.json."""
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def save(name, obj):
    DATA.mkdir(exist_ok=True)
    (DATA / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def r1_lauf(inst, theta0=THETA0, halve=HALVE, max_iter=200, t_budget=None):
    """R1: Reparatur mit Nachbesserung in der Schleife (Kosten ≤ UB · 1,01) und am Ende. Rückgabe dict(cost, iters, bestL, proven, time, asg)."""
    t = time.perf_counter()
    r = A.subgradient(inst, theta0=theta0, halve_after=halve, max_iter=max_iter, t_budget=t_budget, ls_tol=0.01)
    best = A.local_search(inst, r["best_asg"]) if r["best_asg"] is not None else None
    wall = time.perf_counter() - t
    return dict(cost=None if best is None else cost_of(inst, best), iters=r["iters"], bestL=r["bestL"], proven=r["proven"], time=wall, asg=best)


def r0_lauf(inst, theta0=THETA0, halve=HALVE, max_iter=200):
    """R0: nur Reparaturen (bester roher Reparaturwert, ohne den Greedy-Start). Rückgabe dict(cost, plus, iters)."""
    r = A.subgradient(inst, theta0=theta0, halve_after=halve, max_iter=max_iter, ls_tol=None)
    raw = [v for v in r["raw"] if v is not None]
    return dict(cost=min(raw) if raw else None, plus=None if not math.isfinite(r["ub"]) else r["ub"], iters=r["iters"])


def h5_zeile(typ, n, m, kap, rep, mit_zeit=True):
    """Eine Instanz des Rasters zu Experiment 2 und 5 (Rolle „messen“). Deterministisch: G0 bis R1, Schrittzahlen, Schranke. Wanduhr (nur mit_zeit): Optimum, R1, `milp` bei gleicher Zeit."""
    inst = make_instance(typ, n, m, seed_of("messen", typ, n, m, kap, rep), kap)
    g, okg = A.greedy(inst, 0.0)
    _, ok1 = A.greedy(inst, 0.0, mit_leiter=False)
    row = dict(name=inst.name, typ=typ, n=n, m=m, kap=kap, rep=rep, G0_einstufig_ok=int(ok1), G0=cost_of(inst, g) if okg else None,
               G1=cost_of(inst, A.local_search(inst, g)) if okg else None)
    for s in SIGMAS_G200:
        best, raw = A.greedy_gestoert(inst, SplitMix64(seed_of("messen", typ, n, m, kap, rep) + 11_000_000), starts=200, sigma=s)
        tag = f"{int(round(s * 100))}"
        row[f"G200_{tag}"] = raw
        row[f"G200L_{tag}"] = None if best is None else cost_of(inst, best)
    r0 = r0_lauf(inst)
    r1 = r1_lauf(inst)
    row.update(R0=r0["cost"], R0_plus=r0["plus"], R0_iters=r0["iters"], R1=r1["cost"], R1_iters=r1["iters"], bestL=round(r1["bestL"], 6), R1_proven_run=int(r1["proven"]))
    if mit_zeit:
        tr = A.solve_milp(inst, time_limit=H5_LIMIT)
        row.update(opt=tr["obj"] if tr["proven"] else None, proven=int(tr["proven"]), truth_wall=round(tr["wall"], 3))
        t_gleich = max(0.1, r1["time"])
        h = A.solve_milp(inst, time_limit=t_gleich)
        row.update(R1_time=round(r1["time"], 3), T=round(t_gleich, 3), H=h["obj"], H_status=h["status"])
    return row


def tune_zeilen():
    """Abstimmung auf getrennten Zufalls-Seeds (Rolle „abstimmen“): Lücke von R1 je Kombination (θ0, Halbierung) auf den bewiesenen Instanzen."""
    insts = [make_instance(typ, n, m, seed_of("abstimmen", typ, n, m, kap, rep), kap) for typ, n, m, kap in TUNE_CELLS for rep in range(TUNE_REPS)]
    truth = [A.solve_milp(i, time_limit=H5_LIMIT) for i in insts]
    out = dict(instanzen=[i.name for i in insts], bewiesen=[int(t["proven"]) for t in truth], opt=[t["obj"] if t["proven"] else None for t in truth], kombis=[])
    for theta0, halve in TUNE_GRID:
        luecken = []
        for inst, t in zip(insts, truth):
            if t["proven"]:
                r = r1_lauf(inst, theta0, halve)
                luecken.append(100.0 * (r["cost"] - t["obj"]) / t["obj"])
        out["kombis"].append(dict(theta0=theta0, halve=halve, werte=[round(x, 6) for x in luecken]))
    return out


def h8_zeilen(typ, n, m, rep):
    """Kontrolle zu H8 für eine Instanz (Rolle „h8“, Kapazität 80 %): Zeilen je (τ, K) mit den Lücken (a) bis (e) in Prozent gegen das bewiesene Optimum. Leere Liste, wenn das Optimum
    oder das Dual-Optimum nicht bewiesen werden kann."""
    seed = seed_of("h8", typ, n, m, 80, rep)
    inst = make_instance(typ, n, m, seed, 80)
    tr = A.solve_milp(inst, time_limit=H5_LIMIT)
    if not tr["proven"]:
        return []
    opt = tr["obj"]
    _, lstar, _, art = A.dual_opt(inst)
    if art > 1e-9:
        return []
    res = A.subgradient(inst, theta0=THETA0, halve_after=HALVE, max_iter=H8_STEPS, stop_proven=False, record=True)
    L = np.array(res["L"])
    raw = res["raw"]
    lam_best = res["lam"][int(np.argmax(L))]
    rng = SplitMix64(seed + 900_000_000)
    pert = {}
    for sg in H8_SIG:
        costs = []
        for _ in range(max(H8_KS)):
            lam = lam_best + sg * inst.cbar * np.array([rng.normal() for _ in range(n)])
            _, X = A.dual_eval(inst, lam)
            asg, ok = A.repair(inst, X, 0.0)
            costs.append(cost_of(inst, asg) if ok else None)
        pert[sg] = costs

    def gap(c):
        return None if c is None else round(100.0 * (c - opt) / opt, 6)

    rows = []
    for tau in H8_TAUS:
        ks = np.nonzero(L >= tau * lstar - 1e-9)[0]
        if not ks.size:
            continue
        k = int(ks[0])
        for KK in H8_KS:
            e = max(k, KK - 1)
            if e >= len(raw):
                continue
            win = [v for v in raw[e - KK + 1:e + 1] if v is not None]
            first = [v for v in raw[:KK] if v is not None]
            W = np.mean([res["X"][t] for t in range(e - KK + 1, e + 1)], axis=0)
            masm, okm = A.repair_weights(inst, W)
            row = dict(name=inst.name, typ=typ, n=n, m=m, rep=rep, opt=opt, lstar=round(lstar, 6), tau=tau, k_tau=k, K=KK, iter=gap(raw[k]),
                       run_first=gap(min(first) if first else None), run_window=gap(min(win) if win else None), mix=gap(cost_of(inst, masm) if okm else None),
                       fenster_gleich_anfang=int(e - KK + 1 == 0))
            for sg, key in zip(H8_SIG, ("pert_1", "pert_4", "pert_16")):
                v = [x for x in pert[sg][:KK] if x is not None]
                row[key] = gap(min(v) if v else None)
            rows.append(row)
    return rows


def budget_zeilen(typ, n, m, kap, rep, treps, tlim):
    """Zeitprotokoll für eine Instanz (Rolle „budget“): R1 mit Zeitbudget B (danach Nachbesserung) gegen `milp` mit time_limit = B, dazu die Zeit bis zum bewiesenen Optimum
    (`treps` Wiederholungen; nicht bewiesen = None = zensiert). Wanduhr in Sekunden, Richtwerte dieses Rechners."""
    inst = make_instance(typ, n, m, seed_of("budget", typ, n, m, kap, rep), kap)
    times, truth = [], None
    for _ in range(treps):
        tr = A.solve_milp(inst, time_limit=tlim)
        times.append(round(tr["wall"], 3) if tr["proven"] else None)
        if truth is None or (tr["proven"] and not truth["proven"]) or (tr["obj"] is not None and truth["obj"] is not None and tr["obj"] < truth["obj"]):
            truth = tr
    g, okg = A.greedy(inst, 0.0)
    rows = []
    for B in BUDGETS:
        r1 = r1_lauf(inst, max_iter=100000, t_budget=B)
        h = A.solve_milp(inst, time_limit=B)
        rows.append(dict(B=B, R1=r1["cost"], R1_wall=round(r1["time"], 3), R1_iters=r1["iters"], H=h["obj"], H_status=h["status"], H_wall=round(h["wall"], 3)))
    known = [x for x in ([truth["obj"]] + [r["R1"] for r in rows] + [r["H"] for r in rows]) if x is not None]
    ref = truth["obj"] if truth["proven"] else min(known)
    return dict(name=inst.name, typ=typ, n=n, m=m, kap=kap, rep=rep, ref=ref, ref_proven=int(truth["proven"]), t_opt=times, limit=tlim, greedy=cost_of(inst, g) if okg else None, zeilen=rows)


def preset_optimum(typ, n, m, kap, seed):
    """Optimum einer Instanz der Seitenleiste: `milp` (mip_rel_gap = 0, Limit 60 s). Rückgabe dict(opt oder None, proven, status)."""
    inst = make_instance(typ, n, m, seed, kap)
    t = A.solve_milp(inst, time_limit=60.0)
    return dict(opt=t["obj"] if t["proven"] else None, proven=int(t["proven"]), status=t["status"])


def instanz_ist_zulaessig(inst, asg):
    return asg is not None and check_feasible(inst, asg)
