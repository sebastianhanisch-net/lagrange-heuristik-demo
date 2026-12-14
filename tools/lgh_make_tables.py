"""Erzeuger der eingefrorenen Tabellen (data/*.json) und ihre Prüfung.

Aufruf (aus dem Ordner der Demo, immer mit OMP_NUM_THREADS=1, höchstens ein Rechenprozess zugleich):
  python tools/lgh_make_tables.py tune           Abstimmung (Rolle „abstimmen“) -> data/tune.json
  python tools/lgh_make_tables.py h5             Raster 8 Zellen x 6 Instanzen (Rolle „messen“) -> data/h5.json   (rund 10 bis 20 Minuten)
  python tools/lgh_make_tables.py h8             Kontrolle zu H8, 24 Instanzen -> data/h8.json
  python tools/lgh_make_tables.py budget         Zeitprotokoll Verfahrenswahl -> data/budget.json (Wanduhr, nur mit ruhigem Rechner sinnvoll)
  python tools/lgh_make_tables.py presets        Optima der Preset-Instanzen -> data/presets_opt.json
  python tools/lgh_make_tables.py --check        rechnet den deterministischen Teil NEU und vergleicht (Kosten, Schrittzahlen); Sekunden werden nie verglichen
Zwischenstände liegen als data/_partial_<name>.jsonl (fortsetzbar); nach dem Zusammenfügen werden sie gelöscht."""

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import lgh_constants as C  # noqa: E402
import lgh_tables as T  # noqa: E402
from lgh_scenario import seed_of  # noqa: E402

DATUM = "2026-12-14"
MASCHINE = ("Windows, Python 3.14, scipy/HiGHS ein Faden; belasteter Rechner (mehrere Läufe nebenher): Sekunden sind Richtwerte, nicht reproduzierbar. "
            "Deterministisch sind Kosten und Schrittzahlen.")


def _partial(name):
    return T.DATA / f"_partial_{name}.jsonl"


def _gelesen(name):
    p = _partial(name)
    if not p.exists():
        return []
    return [json.loads(z) for z in p.read_text(encoding="utf-8").splitlines() if z.strip()]


def _anhaengen(name, obj):
    T.DATA.mkdir(exist_ok=True)
    with open(_partial(name), "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


MASCHINE_BUDGET = ("Windows, Python 3.14, scipy/HiGHS ein Faden; die Läufe waren die einzigen Rechenprozesse dieser Demo, aber auf dem Rechner liefen andere Programme: "
                   "Sekunden sind Richtwerte, nicht reproduzierbar.")


def _fertig(name, kopf, zeilen):
    T.save(name, dict(gemessen_am=DATUM, maschine=MASCHINE_BUDGET if name == "budget" else MASCHINE, **kopf, zeilen=zeilen))
    if _partial(name).exists():
        _partial(name).unlink()


def make_tune():
    t0 = time.time()
    out = T.tune_zeilen()
    T.save("tune", dict(gemessen_am=DATUM, maschine=MASCHINE, zellen=[list(z) for z in T.TUNE_CELLS], wiederholungen=T.TUNE_REPS, **out))
    print(f"tune fertig in {time.time() - t0:.0f} s", flush=True)


def make_h5():
    done = {z["zelle"] for z in _gelesen("h5")}
    for typ, n, m, kap in T.H5_CELLS:
        t0 = time.time()
        for rep in range(T.H5_REPS):
            zelle = f"{typ}-{n}x{m}-K{kap}-r{rep}"
            if zelle in done:
                continue
            z = T.h5_zeile(typ, n, m, kap, rep)
            z["zelle"] = zelle
            _anhaengen("h5", z)
        print(f"Zelle {typ} {n}x{m} K{kap} fertig in {time.time() - t0:.0f} s", flush=True)
    rows = _gelesen("h5")
    _fertig("h5", dict(zellen=[list(z) for z in T.H5_CELLS], wiederholungen=T.H5_REPS, limit_s=T.H5_LIMIT, sigmas_g200=list(T.SIGMAS_G200), theta0=T.THETA0, halve=T.HALVE), rows)


def make_h8():
    done = {(z["typ"], z["n"], z["m"], z["rep"]) for z in _gelesen("h8")}
    for typ, n, m in T.H8_CELLS:
        t0 = time.time()
        for rep in range(T.H8_REPS):
            if (typ, n, m, rep) in done:
                continue
            rows = T.h8_zeilen(typ, n, m, rep)
            _anhaengen("h8", dict(typ=typ, n=n, m=m, rep=rep, ok=int(bool(rows)), zeilen=rows))
        print(f"Zelle {typ} {n}x{m} fertig in {time.time() - t0:.0f} s", flush=True)
    stuecke = _gelesen("h8")
    rows = [r for s in stuecke for r in s["zeilen"]]
    ausgelassen = [f"{s['typ']}-{s['n']}x{s['m']}-r{s['rep']}" for s in stuecke if not s["ok"]]
    _fertig("h8", dict(zellen=[list(z) for z in T.H8_CELLS], wiederholungen=T.H8_REPS, schritte=T.H8_STEPS, taus=list(T.H8_TAUS), ks=list(T.H8_KS), sigmas=list(T.H8_SIG),
                       ausgelassen=ausgelassen), rows)


def make_budget():
    done = {z["name"] for z in _gelesen("budget")}
    for typ, n, m, kap, nrep, treps, tlim in T.BUDGET_CELLS:
        t0 = time.time()
        for rep in range(nrep):
            if f"{typ}-{n}x{m}-K{kap}-s{seed_of('budget', typ, n, m, kap, rep)}" in done:
                continue
            z = T.budget_zeilen(typ, n, m, kap, rep, treps, tlim)
            _anhaengen("budget", z)
            print(f"  {z['name']}: Optimum {'bewiesen' if z['ref_proven'] else 'nicht bewiesen'}, Zeiten {z['t_opt']}", flush=True)
        print(f"Zelle {typ} {n}x{m} K{kap} fertig in {time.time() - t0:.0f} s", flush=True)
    _fertig("budget", dict(zellen=[list(z) for z in T.BUDGET_CELLS], budgets=list(T.BUDGETS)), _gelesen("budget"))


def make_presets():
    out = {}
    for name, p in C.PRESETS.items():
        key = f"{p['typ']}-{p['n']}-{p['m']}-{p['kap']}-{p['seed']}"
        if key not in out:
            out[key] = T.preset_optimum(p["typ"], p["n"], p["m"], p["kap"], p["seed"])
    T.save("presets_opt", dict(gemessen_am=DATUM, schluessel="typ-n-m-kap-seed", optima=out))
    print("Optima:", {k: v["opt"] for k, v in out.items()})


def check():
    """Rechnet die deterministischen Spalten neu und vergleicht mit den eingefrorenen Werten (ganze Zahlen exakt, Schranke mit Toleranz). Gibt `GESAMT: n Prüfungen, m Fehler` aus."""
    prufungen, fehler = 0, 0

    def vergleiche(name, a, b, tol=0.0):
        nonlocal prufungen, fehler
        prufungen += 1
        gleich = (a == b) if (a is None or b is None or tol == 0.0) else abs(a - b) <= tol
        if not gleich:
            fehler += 1
            print(f"ABWEICHUNG {name}: eingefroren {a}, neu {b}", flush=True)

    h5 = T.load("h5")
    for z in h5["zeilen"]:
        typ, n, m, kap, rep = z["typ"], z["n"], z["m"], z["kap"], z["rep"]
        neu = T.h5_zeile(typ, n, m, kap, rep, mit_zeit=False)
        for key in ("G0_einstufig_ok", "G0", "G1", "G200_5", "G200L_5", "G200_20", "G200L_20", "R0", "R0_plus", "R0_iters", "R1", "R1_iters", "R1_proven_run"):
            vergleiche(f"h5 {z['name']} {key}", z[key], neu[key])
        vergleiche(f"h5 {z['name']} bestL", z["bestL"], neu["bestL"], tol=1e-5)
    h8 = T.load("h8")
    gesehen = set()
    uebersprungen = []
    for z in h8["zeilen"]:
        key = (z["typ"], z["n"], z["m"], z["rep"])
        if key in gesehen:
            continue
        gesehen.add(key)
        neu = {(r["tau"], r["K"]): r for r in T.h8_zeilen(*key)}
        for r in (r for r in h8["zeilen"] if (r["typ"], r["n"], r["m"], r["rep"]) == key):
            if (r["tau"], r["K"]) not in neu:
                uebersprungen.append(r["name"])          # Optimum im Limit nicht neu bewiesen (Wanduhr, Last): kein Vergleich möglich, wird gemeldet
                continue
            n2 = neu[(r["tau"], r["K"])]
            for f in ("k_tau", "iter", "run_first", "run_window", "pert_1", "pert_4", "pert_16", "mix"):
                vergleiche(f"h8 {r['name']} tau {r['tau']} K {r['K']} {f}", r[f], n2[f], tol=1e-5)
    if uebersprungen:
        print(f"ÜBERSPRUNGEN (Optimum im Limit nicht neu bewiesen): {sorted(set(uebersprungen))}")
    print(f"GESAMT: {prufungen} Prüfungen, {fehler} Fehler")
    return fehler


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "--check":
        sys.exit(1 if check() else 0)
    {"tune": make_tune, "h5": make_h5, "h8": make_h8, "budget": make_budget, "presets": make_presets}[mode]()
    _ = math
