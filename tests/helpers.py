"""Hilfen nur für die Tests: Wahrheit auf kleinen Instanzen durch Aufzählung und ein LP über alle aufgezählten Rucksack-Lösungen.

Nichts hier benutzt die Rechenkerne der Demo (`lgh_algorithm`); `lgh_check` (Prüfer in reinem Python) ist die einzige geteilte Stelle, und er ist selbst gegen Handwerte getestet."""

import itertools
import math

import numpy as np
from scipy.optimize import linprog

from lgh_check import check_feasible, cost_of


def enumerate_opt(inst):
    """Wahrheit für n ≤ 8: alle m^n Zuordnungen. Rückgabe (Optimum oder None, Zahl zulässiger, Liste aller optimalen Zuordnungen)."""
    best, nfeas, arg = None, 0, []
    for tup in itertools.product(range(inst.m), repeat=inst.n):
        if check_feasible(inst, tup):
            nfeas += 1
            cst = cost_of(inst, tup)
            if best is None or cst < best:
                best, arg = cst, [tup]
            elif cst == best:
                arg.append(tup)
    return best, nfeas, arg


def brute_rucksack(cost, a_row, cap):
    """Wahrheit für den Rucksack: alle Teilmengen (reines Python)."""
    n = len(cost)
    best = 0.0
    for mask in range(1 << n):
        w = sum(int(a_row[j]) for j in range(n) if mask >> j & 1)
        if w <= cap:
            best = min(best, sum(float(cost[j]) for j in range(n) if mask >> j & 1))
    return best


def dual_opt_enum(inst):
    """Dual-Optimum für n ≤ 10: LP über ALLEN aufgezählten Rucksack-Lösungen (jede Teilmenge, die in ein Fahrzeug passt), ohne Spaltengenerierung."""
    n, m = inst.n, inst.m
    cols = []
    for i in range(m):
        for mask in range(1 << n):
            items = [j for j in range(n) if mask >> j & 1]
            if sum(int(inst.a[i, j]) for j in items) <= int(inst.b[i]):
                cols.append((i, items))
    A = np.zeros((n + m, len(cols)))
    cost = np.zeros(len(cols))
    for k, (i, items) in enumerate(cols):
        for j in items:
            A[j, k] = 1.0
        A[n + i, k] = 1.0
        cost[k] = sum(int(inst.c[i, j]) for j in items)
    res = linprog(cost, A_eq=A, b_eq=np.ones(n + m), bounds=(0, None), method="highs")
    return float(res.fun) if res.status == 0 else math.inf
