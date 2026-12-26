"""Kern: aus Lagrange-Preisen eine zulässige Lösung machen (verallgemeinerte Zuordnung, GAP). numpy und scipy (HiGHS) für Referenzlöser und Dual-Optimum.

Eine Einheit ist eine Regel: Rucksack je Fahrzeug (`rucksack`), Wert des Duals (`dual_eval`), Wunschzahl (`fscore`), Verdrängung (`eject`), Ergänzung (`complete`),
Greedy (`greedy`), Startlösung aus x(λ) (`start_from_x`), Reparatur (`repair`), Nachbesserung (`local_search`, `move_delta`), Subgradienten-Verfahren (`subgradient`),
Dual-Optimum per Spaltengenerierung (`dual_opt`), Referenzlöser (`solve_milp`). Die Prüfer stehen getrennt in `lgh_check.py`.

**Relaxiert** wird die Zuordnung (Multiplikator λ_j je Fahrt, frei im Vorzeichen); es bleiben m Rucksäcke ohne Integralitätseigenschaft (eigene DP). L(λ) = Σ_j λ_j + Σ_i min_{x_i} (c_i − λ) x_i.
Subgradient g_j = 1 − (Zahl der Fahrzeuge, die j in x(λ) wählen). Schritt t = θ (UB − L) / ‖g‖² mit UB = beste bekannte zulässige Lösung: **UB ist eine Ersatzgröße** (Polyak braucht
den Dualwert L*), die Praxisregel nach Held, Wolfe und Crowder (zitiert nach Barahona und Anbil).

Gleichstandsregeln sind fest (erster Index), damit die Pfade auf jeder Plattform dieselben sind: im Rucksack nimmt die DP einen Gegenstand nur bei echter Verbesserung; bei Gleichstand der
Wunschzahlen gilt das kleinste Fahrzeug, beim Regret die kleinste Fahrt."""

import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, csc_matrix

from lgh_check import check_feasible, cost_of

BIG = 10**9
LEITER = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)


# ---------------------------------------------------------------- Einheit 1: Rucksack je Fahrzeug (Dynamische Programmierung)
def rucksack(cost, a_row, cap):
    """min Σ cost_j x_j  s.t.  Σ a_j x_j ≤ cap, x binär. Nur Gegenstände mit cost < 0 kommen in Frage.
    Gleichstandsregel fest: ein Gegenstand wird nur bei echter Verbesserung genommen (Gegenstände in Indexreihenfolge). Rückgabe (Wert ≤ 0, Indexfeld)."""
    idx = np.nonzero((cost < 0) & (a_row <= cap))[0]
    if idx.size == 0:
        return 0.0, idx
    dp = np.zeros(cap + 1)
    take = np.zeros((idx.size, cap + 1), dtype=bool)
    for t in range(idx.size):
        j = idx[t]
        w = int(a_row[j])
        cand = dp[: cap + 1 - w] - cost[j]
        better = cand > dp[w:]
        take[t, w:] = better
        dp[w:] = np.where(better, cand, dp[w:])
    chosen = []
    cc = cap
    for t in range(idx.size - 1, -1, -1):
        if take[t, cc]:
            chosen.append(idx[t])
            cc -= int(a_row[idx[t]])
    return -float(dp[cap]), np.array(sorted(chosen), dtype=np.int64)


def dual_eval(inst, lam):
    """L(λ) = Σ λ_j + Σ_i min über den Rucksack i von (c_i − λ) x_i. Rückgabe (L, X als m×n bool)."""
    L = float(lam.sum())
    X = np.zeros((inst.m, inst.n), dtype=bool)
    for i in range(inst.m):
        val, items = rucksack(inst.c[i] - lam, inst.a[i], int(inst.b[i]))
        L += val
        X[i, items] = True
    return L, X


# ---------------------------------------------------------------- Einheit 2: Ergänzung (Regret-Greedy), Greedy, Reparatur
def fscore(inst, kappa):
    """Wunschzahl f_ij = c_ij + κ · mittlere Kosten · a_ij / b_i (κ = 0: reine Kosten, größeres κ: mehr Rücksicht auf die Kapazität)."""
    return inst.c + kappa * inst.cbar * inst.a / inst.b[:, None]


def eject(inst, asg, load, j):
    """Fahrt j passt auf kein Fahrzeug: verdränge eine Fahrt k von Fahrzeug i, setze j dorthin, k auf ein anderes Fahrzeug mit Platz
    (kleinster Kostenzuwachs, Gleichstand: erster in der Reihenfolge i, k, i2). Rückgabe True bei Erfolg."""
    best = None
    for i in range(inst.m):
        need = load[i] + inst.a[i, j] - inst.b[i]
        for k in np.nonzero(asg == i)[0]:
            if inst.a[i, k] < need:
                continue
            for i2 in range(inst.m):
                if i2 != i and load[i2] + inst.a[i2, k] <= inst.b[i2]:
                    delta = inst.c[i, j] + inst.c[i2, k] - inst.c[i, k]
                    if best is None or delta < best[0]:
                        best = (delta, i, int(k), i2)
    if best is None:
        return False
    _, i, k, i2 = best
    load[i] += inst.a[i, j] - inst.a[i, k]
    load[i2] += inst.a[i2, k]
    asg[j] = i
    asg[k] = i2
    return True


def complete(inst, asg, kappa=0.0, noise=None):
    """Ergänzt eine Teilzuordnung (asg = −1: offen) per Regret-Greedy: die Fahrt mit dem größten Abstand zwischen bester und zweitbester zulässiger Wunschzahl zuerst
    (Gleichstand: kleinster Index), auf das Fahrzeug mit der kleinsten Wunschzahl (Gleichstand: kleinster Index). Passt eine Fahrt nirgends, hilft `eject`.
    Dieselbe Routine ergänzt den Greedy (leere Teilzuordnung) und die Reparatur: der Unterschied liegt allein in der Startlösung.
    `noise` (m×n, optional) wird zu den Wunschzahlen addiert (nur für den Greedy mit gestörten Starts). Rückgabe (asg, ok)."""
    asg = asg.copy()
    load = np.zeros(inst.m, dtype=np.int64)
    done = np.nonzero(asg >= 0)[0]
    if done.size:
        np.add.at(load, asg[done], inst.a[asg[done], done])
    F = fscore(inst, kappa)
    if noise is not None:
        F = F + noise
    U = np.nonzero(asg < 0)[0]
    while U.size:
        resid = inst.b - load
        feas = inst.a[:, U] <= resid[:, None]
        nofit = np.nonzero(~feas.any(axis=0))[0]
        if nofit.size:
            j = int(U[nofit[0]])
            if not eject(inst, asg, load, j):
                return asg, False
            U = np.delete(U, nofit[0])
            continue
        Fm = np.where(feas, F[:, U], 1e6)  # unzulässig = 1e6: wer nur EIN zulässiges Fahrzeug hat, hat einen Regret um 1e6 und kommt zuerst
        if inst.m >= 2:
            part = np.partition(Fm, 1, axis=0)
            regret = part[1] - part[0]
        else:
            regret = np.zeros(U.size)
        p = int(np.argmax(regret))
        j = int(U[p])
        i = int(np.argmin(Fm[:, p]))
        asg[j] = i
        load[i] += inst.a[i, j]
        U = np.delete(U, p)
    return asg, True


def leiter(kappa):
    """Erstes κ, dann die größeren Stufen der Leiter."""
    return [kappa] + [k for k in LEITER if k > kappa]


def greedy(inst, kappa=0.0, mit_leiter=True):
    """Regret-Greedy aus der leeren Zuordnung. Mit Leiter: alle Stufen, das billigste zulässige Ergebnis zählt (Mehrfachstart, so wie der Gegner abgestimmt ist);
    ohne Leiter: nur die erste Stufe (kann scheitern). Rückgabe (asg, ok)."""
    empty = np.full(inst.n, -1, dtype=np.int64)
    best, bc = None, None
    for k in (leiter(kappa) if mit_leiter else [kappa]):
        asg, ok = complete(inst, empty, k)
        if ok:
            cst = cost_of(inst, asg)
            if bc is None or cst < bc:
                best, bc = asg, cst
    return (best, True) if best is not None else (empty, False)


def greedy_gestoert(inst, rng, starts=200, sigma=0.05, ls_tol=0.01):
    """Kontrolle zur Kandidatenzahl: der Greedy mit gleich vielen Ergänzungsläufen wie die Reparatur sie braucht. `starts` Läufe der Ergänzung aus der leeren Zuordnung,
    κ zyklisch über die Leiter, Wunschzahlen mit gleichverteiltem Rauschen der Standardabweichung σ · mittlere Kosten (rng: SplitMix64, nur `random()`). Wie in R1 wird jedes
    Ergebnis mit Kosten ≤ beste · (1 + ls_tol) nachgebessert. Rückgabe (beste Zuordnung nach Nachbesserung oder None, beste Kosten ohne Nachbesserung oder None)."""
    empty = np.full(inst.n, -1, dtype=np.int64)
    best, best_raw = None, None
    scale = sigma * inst.cbar * math.sqrt(3.0)
    for s in range(starts):
        noise = scale * (2.0 * np.array([[rng.random() for _ in range(inst.n)] for _ in range(inst.m)]) - 1.0)
        asg, ok = complete(inst, empty, LEITER[s % len(LEITER)], noise)
        if not ok:
            continue
        cst = cost_of(inst, asg)
        if best_raw is None or cst < best_raw:
            best_raw = cst
        if best is None or cst <= cost_of(inst, best) * (1.0 + ls_tol):
            asg = local_search(inst, asg)
            if best is None or cost_of(inst, asg) < cost_of(inst, best):
                best = asg
    return best, best_raw


def start_from_x(inst, X):
    """Startlösung der Reparatur aus x(λ): jede mehrfach gedeckte Fahrt behält ihr billigstes Fahrzeug (Gleichstand: kleinster Index), offene bleiben offen."""
    cnt = X.sum(axis=0)
    cm = np.where(X, inst.c, BIG)
    return np.where(cnt > 0, cm.argmin(axis=0), -1).astype(np.int64)


def repair(inst, X, kappa=0.0):
    """Reparatur der Lösung x(λ) des relaxierten Problems: `start_from_x`, dann dieselbe Ergänzung wie beim Greedy; bei Fehlschlag die nächste Stufe der Leiter.
    Jedes Fahrzeug in X hält seine Kapazität ein, das Weglassen doppelter Fahrten kann sie nicht verletzen. Rückgabe (asg, ok)."""
    asg0 = start_from_x(inst, X)
    for k in leiter(kappa):
        asg, ok = complete(inst, asg0, k)
        if ok:
            return asg, True
    return asg0, False


def repair_weights(inst, W, schwelle=0.5, kappa=0.0):
    """Reparatur aus einer gemischten (gemittelten) Lösung W (m×n, Werte in [0,1]): jede Fahrt, deren größtes Gewicht ≥ schwelle ist, geht auf dieses Fahrzeug
    (Gleichstand: kleinster Index); überlaufende Fahrzeuge werfen die Fahrten mit dem größten Verbrauch zuerst hinaus; der Rest wird ergänzt."""
    asg = np.where(W.max(axis=0) >= schwelle, W.argmax(axis=0), -1).astype(np.int64)
    for i in range(inst.m):
        mine = [j for j in range(inst.n) if asg[j] == i]
        mine.sort(key=lambda j: (-int(inst.a[i, j]), j))
        load = sum(int(inst.a[i, j]) for j in mine)
        while load > inst.b[i] and mine:
            j = mine.pop(0)
            load -= int(inst.a[i, j])
            asg[j] = -1
    for k in leiter(kappa):
        res, ok = complete(inst, asg, k)
        if ok:
            return res, True
    return asg, False


# ---------------------------------------------------------------- Einheit 3: Nachbesserung (Verschieben und Tauschen bis zum lokalen Optimum)
def move_delta(inst, asg, j, i2):
    """Kostenänderung beim Verschieben von Fahrt j auf Fahrzeug i2 (Delta, getrennt von der vollen Neubewertung)."""
    return int(inst.c[i2, j] - inst.c[asg[j], j])


def local_search(inst, asg):
    """Bestverbesserung mit Verschieben (shift) und Tauschen (swap) bis kein Zug mehr billiger und zulässig ist. Gleiche Routine für alle Verfahren."""
    c, a, b = inst.c, inst.a, inst.b
    m, n = inst.m, inst.n
    J = np.arange(n)
    asg = asg.copy()
    load = np.zeros(m, dtype=np.int64)
    np.add.at(load, asg, a[asg, J])
    while True:
        cur = c[asg, J]
        feas = a <= (b - load)[:, None]
        d_sh = np.where(feas, c - cur[None, :], BIG)
        d_sh[asg, J] = BIG
        k = int(np.argmin(d_sh))
        i2, j = divmod(k, n)
        best_sh = int(d_sh[i2, j])
        aj = a[asg, J]
        A12 = a[asg[:, None], J[None, :]]
        ok1 = (load[asg] - aj)[:, None] + A12 <= b[asg][:, None]
        ok2 = (load[asg] - aj)[None, :] + A12.T <= b[asg][None, :]
        diff = asg[:, None] != asg[None, :]
        C12 = c[asg[:, None], J[None, :]]
        d_sw = np.where(ok1 & ok2 & diff, C12 + C12.T - cur[:, None] - cur[None, :], BIG)
        k2 = int(np.argmin(d_sw))
        j1, j2 = divmod(k2, n)
        best_sw = int(d_sw[j1, j2])
        if min(best_sh, best_sw) >= 0:
            return asg
        if best_sh <= best_sw:
            i = asg[j]
            load[i] -= a[i, j]
            load[i2] += a[i2, j]
            asg[j] = i2
        else:
            i1, i2b = asg[j1], asg[j2]
            load[i1] += a[i1, j2] - a[i1, j1]
            load[i2b] += a[i2b, j1] - a[i2b, j2]
            asg[j1], asg[j2] = i2b, i1


# ---------------------------------------------------------------- Einheit 4: Subgradienten-Verfahren (Polyak-Schritt mit oberer Schranke als Ziel)
def subgradient(inst, theta0=2.0, halve_after=10, max_iter=200, t_budget=None, kappa=0.0, ls_tol=None, stop_proven=True, record=False, lam0=None, ub0=None):
    """Aufstieg auf L(λ): g_j = 1 − (Zahl der Fahrzeuge, die j in x(λ) wählen), Schritt t = θ (UB − L)/‖g‖², θ halbiert nach `halve_after` Schritten ohne neue beste Schranke
    (θ ist die „Schrittweite“, t die „Schrittlänge“). UB = beste bekannte zulässige Lösung (Greedy zu Beginn, dann Reparaturen), nur eine Ersatzgröße für den Dualwert.
    Mit `ls_tol`: Nachbesserung jeder Reparatur mit Kosten ≤ UB (1 + ls_tol).
    Abbruch: UB ≤ aufgerundetes bestes L (bewiesen optimal), g = 0 (x(λ) zulässig), θ < 1e-4, max_iter, t_budget (Sekunden Wanduhr).
    Rückgabe dict: L (Liste), bestL, ub, best_asg, raw (Kosten der reinen Reparatur je Schritt oder None), lam und X (nur mit record), iters, time, proven."""
    t0 = time.perf_counter()
    lam = np.min(inst.c, axis=0).astype(float) if lam0 is None else lam0.astype(float).copy()
    best_asg, ub = None, (math.inf if ub0 is None else ub0)
    if ub0 is None:
        g_asg, ok = greedy(inst, kappa)
        if ok:
            best_asg, ub = g_asg, cost_of(inst, g_asg)
    theta, bestL, noimp = theta0, -math.inf, 0
    Ls, raw, lams, Xs = [], [], [], []
    proven = False
    for _ in range(max_iter):
        L, X = dual_eval(inst, lam)
        Ls.append(L)
        if record:
            lams.append(lam.copy())
            Xs.append(X)
        if L > bestL + 1e-9:
            bestL, noimp = L, 0
        else:
            noimp += 1
            if noimp >= halve_after:
                theta /= 2.0
                noimp = 0
        asg, ok = repair(inst, X, kappa)
        rc = None
        if ok:
            rc = cost_of(inst, asg)
            nc = rc
            if ls_tol is not None and rc <= ub * (1.0 + ls_tol):
                asg = local_search(inst, asg)
                nc = cost_of(inst, asg)
            if nc < ub:
                ub, best_asg = nc, asg
        raw.append(rc)
        if stop_proven and math.isfinite(ub) and ub <= math.ceil(bestL - 1e-7):
            proven = True
            break
        g = 1.0 - X.sum(axis=0)
        gg = float(g @ g)
        if gg == 0.0:
            proven = True  # x(λ) deckt jede Fahrt genau einmal: zulässig, und L = Kosten, also optimal
            break
        target = ub if math.isfinite(ub) else bestL * 1.1 + 1.0
        lam = lam + theta * max(target - L, 1e-6) / gg * g
        if theta < 1e-4:
            break
        if t_budget is not None and time.perf_counter() - t0 >= t_budget:
            break
    return dict(L=Ls, bestL=bestL, ub=ub, best_asg=best_asg, raw=raw, lam=lams, X=Xs, iters=len(Ls), time=time.perf_counter() - t0, proven=proven)


# ---------------------------------------------------------------- Dual-Optimum unabhängig (Dantzig-Wolfe, Spaltengenerierung) und Referenzlöser (milp)
def dual_opt(inst, tol=1e-9, max_iter=2000):
    """Optimum des Lagrange-Duals = LP über den konvexen Hüllen der Rucksack-Lösungsmengen (Master-LP mit HiGHS, Spaltengenerierung).
    Rückgabe (Master-Wert, beste Schranke L, Zahl Master-LPs, Summe der künstlichen Spalten)."""
    n, m = inst.n, inst.m
    M = 10.0 * float(inst.c.max()) * n
    cols = [(i, np.zeros(0, dtype=np.int64)) for i in range(m)]
    bestL, obj, art, it = -math.inf, math.inf, math.nan, 0
    for it in range(1, max_iter + 1):
        K = len(cols)
        rows, cidx = [], []
        for k, (i, items) in enumerate(cols):
            for j in items:
                rows.append(int(j))
                cidx.append(k)
            rows.append(n + i)
            cidx.append(k)
        for j in range(n):
            rows.append(j)
            cidx.append(K + j)
        A = csc_matrix((np.ones(len(rows)), (rows, cidx)), shape=(n + m, K + n))
        cost = np.array([float(inst.c[i, items].sum()) for (i, items) in cols] + [M] * n)
        res = linprog(cost, A_eq=A, b_eq=np.ones(n + m), bounds=(0, None), method="highs")
        assert res.status == 0, res.message
        obj = float(res.fun)
        art = float(res.x[K:].sum())
        lam = np.array(res.eqlin.marginals[:n])
        mu = np.array(res.eqlin.marginals[n:])
        L = float(lam.sum())
        added = 0
        for i in range(m):
            val, items = rucksack(inst.c[i] - lam, inst.a[i], int(inst.b[i]))
            L += val
            if val - mu[i] < -tol:
                cols.append((i, items))
                added += 1
        bestL = max(bestL, L)
        if added == 0 or obj - bestL <= 1e-9 * max(1.0, abs(obj)):
            break
    return obj, bestL, it, art


def solve_milp(inst, time_limit=None, mip_rel_gap=0.0):
    """scipy.optimize.milp (HiGHS), ein Faden, kein Warmstart. Rückgabe dict(status, proven, obj, asg, bound, nodes, wall).
    „Status 0 ist kein Beweis“: Kosten und Zulässigkeit werden aus der Zuordnung neu gerechnet (getrennte Prüfer), `proven` nur bei Status 0 UND zulässiger,
    ganzzahliger Lösung mit Kosten = Schranke (auf 1e-6). Status 1 (Limit) mit Lösung heißt: beste gefundene Lösung, nicht bewiesen; ohne Lösung: offen, nie „unzulässig“ (das ist Status 2)."""
    n, m = inst.n, inst.m
    N = m * n
    rows, cols, vals = [], [], []
    for i in range(m):
        for j in range(n):
            v = i * n + j
            rows += [j, n + i]
            cols += [v, v]
            vals += [1.0, float(inst.a[i, j])]
    A = coo_matrix((vals, (rows, cols)), shape=(n + m, N)).tocsr()
    lo = np.concatenate([np.ones(n), np.full(m, -np.inf)])
    hi = np.concatenate([np.ones(n), inst.b.astype(float)])
    opts = {"mip_rel_gap": float(mip_rel_gap)}
    if time_limit is not None:
        opts["time_limit"] = float(time_limit)
    t0 = time.perf_counter()
    res = milp(inst.c.reshape(-1).astype(float), constraints=LinearConstraint(A, lo, hi), integrality=np.ones(N), bounds=Bounds(0, 1), options=opts)
    wall = time.perf_counter() - t0
    out = dict(status=int(res.status), proven=False, obj=None, asg=None, bound=getattr(res, "mip_dual_bound", None), nodes=getattr(res, "mip_node_count", None), wall=wall)
    if res.x is not None:
        x = res.x.reshape(m, n)
        if np.abs(x - np.round(x)).max() < 1e-5 and np.allclose(np.round(x).sum(axis=0), 1):
            asg = np.round(x).argmax(axis=0).astype(np.int64)
            if check_feasible(inst, asg):
                out["asg"], out["obj"] = asg, cost_of(inst, asg)
    if out["obj"] is not None and out["status"] == 0 and out["bound"] is not None and abs(out["obj"] - out["bound"]) <= 1e-6 * max(1.0, abs(out["obj"])):
        out["proven"] = True
    return out
