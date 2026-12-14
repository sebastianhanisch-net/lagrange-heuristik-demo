"""Prüfer in reinem Python (Schleifen, kein numpy-Kern): getrennt vom Rechenkern, damit ein Fehler im Kern nicht in der Prüfung wiederkehrt.

`check_feasible` läuft auch in der App (Ergebnis vor der Anzeige validieren, DEMO-PLAYBOOK §1d)."""


def cost_of(inst, asg) -> int:
    """Kosten einer vollständigen Zuordnung asg[j] = Fahrzeug der Fahrt j (Summe über die Fahrten)."""
    return sum(int(inst.c[int(asg[j]), j]) for j in range(inst.n))


def load_of(inst, asg) -> list[int]:
    """Last je Fahrzeug (Summe der Verbräuche der ihm zugeordneten Fahrten)."""
    load = [0] * inst.m
    for j in range(inst.n):
        load[int(asg[j])] += int(inst.a[int(asg[j]), j])
    return load


def check_feasible(inst, asg) -> bool:
    """Jede Fahrt auf genau einem Fahrzeug (Wert in 0..m-1, richtige Länge), Kapazität je Fahrzeug eingehalten."""
    if len(asg) != inst.n:
        return False
    load = [0] * inst.m
    for j in range(inst.n):
        i = int(asg[j])
        if i < 0 or i >= inst.m:
            return False
        load[i] += int(inst.a[i, j])
    return all(load[i] <= int(inst.b[i]) for i in range(inst.m))


def is_local_opt(inst, asg) -> bool:
    """Unabhängige Prüfung: kein zulässiges Verschieben und kein zulässiges Tauschen senkt die Kosten (volle Neubewertung)."""
    base = cost_of(inst, asg)
    for j in range(inst.n):
        for i2 in range(inst.m):
            if i2 != asg[j]:
                t = list(asg)
                t[j] = i2
                if check_feasible(inst, t) and cost_of(inst, t) < base:
                    return False
    for j1 in range(inst.n):
        for j2 in range(j1 + 1, inst.n):
            if asg[j1] != asg[j2]:
                t = list(asg)
                t[j1], t[j2] = t[j2], t[j1]
                if check_feasible(inst, t) and cost_of(inst, t) < base:
                    return False
    return True
