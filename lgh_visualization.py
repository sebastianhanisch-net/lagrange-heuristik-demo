"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import plotly.graph_objects as go

import lgh_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.22), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_verlauf(res, k, opt, best_ub_verlauf):
    """Verlauf des Aufstiegs: L(λ) je Auswertung, bestes L bis dahin, Kosten der rohen Reparatur je Auswertung, beste bekannte Lösung (laufendes Minimum, Start: Greedy mit Leiter),
    Optimum (gestrichelt, falls bekannt), senkrechte Linie bei der gewählten Auswertung k."""
    xs = list(range(1, res["iters"] + 1))
    best_l, cur = [], None
    for v in res["L"]:
        cur = v if cur is None or v > cur else cur
        best_l.append(cur)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=res["L"], mode="lines", line=dict(color=C.COLOR_L, width=1.5), name="L(λ) je Auswertung", hovertemplate="Auswertung %{x}: L = %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=best_l, mode="lines", line=dict(color=C.COLOR_BEST_L, width=3), name="beste Schranke bis dahin", hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    rx = [x for x, v in zip(xs, res["raw"]) if v is not None]
    ry = [v for v in res["raw"] if v is not None]
    fig.add_trace(go.Scatter(x=rx, y=ry, mode="markers", marker=dict(color=C.COLOR_RAW, size=5), name="Kosten der Reparatur", hovertemplate="Auswertung %{x}: Reparatur %{y}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=best_ub_verlauf, mode="lines", line=dict(color=C.COLOR_UB, width=3, shape="hv"), name="beste Lösung bis dahin", hovertemplate="%{x}: %{y}<extra></extra>"))
    if opt is not None:
        fig.add_hline(y=opt, line=dict(color=C.COLOR_OPT, dash="dash", width=2), annotation_text=f"Optimum {opt}", annotation_position="bottom right")
    fig.add_vline(x=k, line=dict(color="rgba(120,120,120,0.7)", width=1, dash="dot"))
    fig.update_xaxes(title_text="Auswertung k (je Auswertung ein Satz Preise λ)")
    fig.update_yaxes(title_text="Kosten (Rechenwerte)")
    return _base(fig, 380)


def build_deckung(X):
    """Wie oft wählt die Lösung x(λ) der Relaxation jede Fahrt: genau einmal (zulässig), keinmal (offen) oder mehrfach (doppelt gedeckt)."""
    cnt = X.sum(axis=0)
    labels = [f"F{j + 1}" for j in range(len(cnt))]
    colors = [C.COLOR_OK if c == 1 else (C.COLOR_OPEN if c == 0 else C.COLOR_DOUBLE) for c in cnt]
    fig = go.Figure(go.Bar(x=labels, y=[int(c) for c in cnt], marker_color=colors, hovertemplate="%{x}: von %{y} Fahrzeugen gewählt<extra></extra>"))
    fig.update_yaxes(title_text="Fahrzeuge, die die Fahrt wählen", dtick=1)
    fig.update_xaxes(title_text="Fahrten (grün: genau einmal, orange: offen, rot: mehrfach)")
    return _base(fig, 300)


def build_methoden(methoden, optimum_linie=0.0):
    """Streuung der Lücken je Verfahren über die Instanzen des Rasters (Punkte) mit Mittelwert. `methoden`: {Name: Liste der Lücken in Prozent}."""
    fig = go.Figure()
    for name, werte in methoden.items():
        fig.add_trace(go.Box(y=werte, name=name, boxpoints="all", jitter=0.4, pointpos=0, boxmean=True, marker=dict(size=4), line=dict(width=1.5), showlegend=False,
                             hovertemplate="%{y:.2f} %<extra></extra>"))
    fig.update_yaxes(title_text="Lücke zum bewiesenen Optimum (%)", rangemode="tozero")
    return _base(fig, 380)


def build_warten(namen, mittel, se):
    """Mittlere Lücke je Probenart (a) bis (e) mit Standardfehler."""
    fig = go.Figure(go.Bar(x=namen, y=mittel, error_y=dict(type="data", array=se, visible=True), marker_color=C.COLOR_BEST_L, hovertemplate="%{x}: %{y:.2f} %<extra></extra>"))
    fig.update_yaxes(title_text="Lücke zum Optimum (%), Mittel ± Standardfehler", rangemode="tozero")
    return _base(fig, 340)


def build_budget(budgets, lag, highs):
    """Mittlere Lücke von Lagrange R1 und von `milp` über das Zeitbudget (Sekunden, logarithmisch)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=budgets, y=lag, mode="lines+markers", line=dict(color=C.COLOR_LAG, width=3), name="Lagrange-Heuristik R1", hovertemplate="B = %{x} s: %{y:.2f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=budgets, y=highs, mode="lines+markers", line=dict(color=C.COLOR_HIGHS, width=3, dash="dash"), name="milp (HiGHS, ohne Warmstart)", hovertemplate="B = %{x} s: %{y:.2f} %<extra></extra>"))
    fig.update_xaxes(title_text="Zeitbudget B (Sekunden Wanduhr, Richtwerte)", type="log")
    fig.update_yaxes(title_text="Lücke gegen den Bezug (%), Mittel", rangemode="tozero")
    return _base(fig, 340)


def build_verteilung(luecken):
    """Verteilung der Lücke von R1 über die bewiesenen Instanzen (Histogramm)."""
    fig = go.Figure(go.Histogram(x=luecken, xbins=dict(start=-0.05, end=max(1.0, max(luecken) + 0.1), size=0.1), marker_color=C.COLOR_LAG, hovertemplate="Lücke %{x:.2f} %: %{y} Instanzen<extra></extra>"))
    fig.update_xaxes(title_text="Lücke von R1 zum bewiesenen Optimum (%)")
    fig.update_yaxes(title_text="Instanzen")
    return _base(fig, 300)


def build_empfindlichkeit(namen, mittel, se):
    """Mittlere Lücke von R1 je Kombination (θ0, Halbierung) mit Standardfehler."""
    fig = go.Figure(go.Bar(x=namen, y=mittel, error_y=dict(type="data", array=se, visible=True), marker_color=C.COLOR_BEST_L, hovertemplate="%{x}: %{y:.3f} %<extra></extra>"))
    fig.update_yaxes(title_text="Lücke von R1 (%), Mittel ± Standardfehler", rangemode="tozero")
    fig.update_xaxes(title_text="Schrittweite θ0 und Halbierung nach … Auswertungen")
    return _base(fig, 320)
