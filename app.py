"""Aus Preisen eine Lösung machen: Lagrange-Heuristik - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Verallgemeinerte Zuordnung (Fahrten auf Fahrzeuge mit Kapazität, erfundene Daten): aus den Preisen (Lagrange-Multiplikatoren) eines Subgradienten-Aufstiegs eine zulässige
Lösung reparieren, an einem Regret-Greedy mit derselben Ergänzungsroutine und an `milp` mit gleichem Zeitbudget messen. Aufbau nach DEMO-PLAYBOOK §2.

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import lgh_algorithm as A
import lgh_constants as C
import lgh_evaluation as ev
import lgh_tables as T
import lgh_visualization as V
from lgh_check import check_feasible, cost_of
from lgh_layout import dunkles_design, kopf_css
from lgh_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from lgh_scenario import make_instance

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Aus Preisen eine Lösung machen – Sebastian Hanisch", layout="wide")

de = ev.de


def md_tabelle(kopf, zeilen):
    """Markdown-Tabelle aus Kopfzeile und Zeilen (Zeichenketten); kein pandas nötig, das Dezimalkomma bleibt, wie es geschrieben ist."""
    out = ["| " + " | ".join(kopf) + " |", "|" + "|".join("---" for _ in kopf) + "|"]
    out += ["| " + " | ".join(str(c) for c in z) + " |" for z in zeilen]
    return "\n".join(out)


def pm(mean, se, stellen=2):
    return f"{de(mean, stellen)} ± {de(se, stellen)}"


# ------------------------------------------------------------------------------------------------------------------------------------------
# Zwischengespeicherte Rechnungen (die Instanz ist ein reines Ergebnis der Einstellungen)
@st.cache_data(show_spinner=False)
def _analyse(typ, n, m, kap, seed):
    return ev.analysiere(typ, n, m, kap, seed)


@st.cache_data(show_spinner=False)
def _vergleich(typ, n, m, kap, seed):
    """Greedy (eine Stufe, mit Leiter, mit Nachbesserung), R0 und R1 auf der Instanz der Seitenleiste (dieselben Funktionen wie in der eingefrorenen Tabelle)."""
    inst = make_instance(typ, n, m, seed, kap)
    g1, ok1 = A.greedy(inst, 0.0, mit_leiter=False)
    g, ok = A.greedy(inst, 0.0)
    r0 = T.r0_lauf(inst)
    r1 = T.r1_lauf(inst)
    return dict(G0_einstufig=cost_of(inst, g1) if ok1 else None, G0=cost_of(inst, g) if ok else None, G1=cost_of(inst, A.local_search(inst, g)) if ok else None,
                R0=r0["cost"], R1=r1["cost"], R1_iters=r1["iters"])


@st.cache_data(show_spinner=False)
def _r1_live(typ, n, m, kap, seed, theta0, halve):
    """R1 auf der Instanz der Seitenleiste mit gewähltem θ0 und gewählter Halbierung (Experiment „Empfindlichkeit“)."""
    r = T.r1_lauf(make_instance(typ, n, m, seed, kap), theta0, halve)
    return dict(cost=r["cost"], iters=r["iters"])


@st.cache_data(show_spinner=False)
def _tabelle(name):
    return T.load(name)


@st.cache_data(show_spinner=False)
def _h5():
    return ev.h5_auswertung(T.load("h5"))


@st.cache_data(show_spinner=False)
def _h8(tau, K):
    return ev.h8_auswertung(T.load("h8"), tau, K)


@st.cache_data(show_spinner=False)
def _budget(zelle):
    return ev.budget_auswertung(T.load("budget"), zelle)


@st.cache_data(show_spinner=False)
def _tune():
    return ev.tune_auswertung(T.load("tune"))


def optimum_bekannt(settings):
    """Optimum der Instanz der Seitenleiste: eingefroren bei den Preset-Instanzen, sonst aus dem Optimum-Knopf (Session State). Rückgabe (opt oder None, Text)."""
    key = f"{settings.typ}-{settings.n}-{settings.m}-{settings.kap}-{settings.seed}"
    fest = T.load("presets_opt")["optima"].get(key)
    if fest is not None and fest["proven"]:
        return fest["opt"], "Optimum bewiesen (eingefroren, `milp` mit mip_rel_gap = 0)"
    erg = st.session_state.get("opt_" + key)
    if erg is None:
        return None, None
    if erg["proven"]:
        return erg["opt"], f"Optimum bewiesen (`milp` mit mip_rel_gap = 0, {de(erg['wall'], 1)} s)"
    if erg["status"] == 2:
        return None, "`milp` meldet: die Instanz ist unzulässig (Status 2), es gibt keine zulässige Zuordnung."
    gef = "" if erg["obj"] is None else f" beste gefundene Lösung {erg['obj']}, nicht bewiesen;"
    return None, f"Optimum nicht bewiesen innerhalb von {de(C.OPT_LIMIT_S, 0)} s (Status {erg['status']});{gef} das Verdikt rechnet deshalb ohne Optimum."


# ------------------------------------------------------------------------------------------------------------------------------------------
# Kopf, Einleitung, Erklärung
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧮 Aus Preisen eine Lösung machen: Lagrange-Heuristik")
st.markdown(
    """
Eine **Lagrange-Relaxation** (Lagrangean Relaxation) ersetzt die Bedingung „jede Fahrt fährt genau ein Fahrzeug“ durch **Preise** je Fahrt; der Aufstieg auf die beste
**untere Schranke** liefert aber keine **zulässige Lösung**: manche Fahrten sind doppelt gedeckt, manche offen. Diese Demo zeigt an der **verallgemeinerten Zuordnung**
(Fahrten auf Fahrzeuge mit Kapazität, Kosten und Verbrauch in Rechenwerten), wie man aus den Preisen eine zulässige Lösung **repariert**, wie weit sie vom Optimum liegt,
was die Schranke davon beweist, wann sich das Warten lohnt und wann ein Löser (`milp`, ohne Warmstart) bei gleichem Zeitbudget vorn liegt.

Alle Daten sind **erfunden** (Anwendungsbeispiel Lieferverkehr, keine Beratung). Nicht zu verwechseln mit der Demo `lagrange-kkt-demo`: dort geht es um KKT-Bedingungen, nicht um
Relaxation. Weiter unten: die **Experimente 🔬**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/lagrange-heuristik-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Die Aufgabe: Fahrten sollen auf Fahrzeuge verteilt werden, jede Fahrt zu genau einem Fahrzeug, und kein Fahrzeug darf überladen werden. Beim Aufstieg der Preise gilt die Regel „genau ein Fahrzeug“ vorübergehend nicht. Das liefert eine Untergrenze für die Kosten, aber keinen Plan: Manche Fahrten sind doppelt vergeben, manche offen.

Die Reparatur macht daraus einen gültigen Plan. Doppelte Fahrten behalten das billigste Fahrzeug, die offenen ergänzt ein einfaches Verfahren. Die Demo fragt, wie nah dieser Plan am Besten liegt, ob der Vorsprung vor einem Greedy an den Preisen liegt oder nur an der größeren Zahl der Versuche, und wie sich ein Löser bei gleicher Zeit schlägt.

Alle Daten sind erfunden; die Aussagen gelten für diese Beispiele.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/lagrange-heuristik-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert die Reparatur aus Preisen", expanded=True):
    st.markdown(
        """
1. **Preise setzen.** Jede Fahrt j bekommt einen Preis λ_j; Start ist ihre billigste Fahrzeug-Zuordnung. Mit diesen Preisen rechnet jedes Fahrzeug **allein**: es wählt unter den Fahrten, die
   weniger kosten, als der Preis zahlt, die beste Menge, die in seine Kapazität passt (ein Rucksack-Problem, hier per dynamischer Programmierung). Das ergibt eine Lösung x(λ), die jede
   Kapazität einhält, aber nicht jede Fahrt genau einmal deckt, und den Wert **L(λ)**, eine untere Schranke für die Kosten jeder zulässigen Lösung.
2. **Preise anpassen (Subgradienten-Verfahren).** Doppelt gedeckte Fahrten werden billiger, offene teurer: λ ← λ + t·g mit g_j = 1 − (Zahl der Fahrzeuge, die j wählen). Die Schrittlänge ist
   t = θ·(UB − L)/‖g‖²; UB, die beste bekannte zulässige Lösung, ersetzt den unbekannten Dualwert (eine **Praxisregel**, die nach Barahona und Anbil die Voraussetzungen der dort genannten Konvergenzsätze nicht erfüllt, siehe Literatur im 📐-Expander), und θ wird halbiert, wenn die Schranke 10 Auswertungen
   lang nicht besser wurde. L(λ) steigt dabei nicht von Schritt zu Schritt.
3. **Reparieren.** Aus x(λ) wird eine zulässige Lösung: jede mehrfach gedeckte Fahrt behält ihr billigstes Fahrzeug (die Kapazität kann dabei nicht verletzt werden), die offenen Fahrten ergänzt
   ein Regret-Greedy (mit einer Leiter für das Gewicht der Kapazität, bei Bedarf Verdrängung). **Dieselbe Ergänzungsroutine** startet beim Greedy aus der leeren Zuordnung: der Unterschied
   liegt in der Startlösung und in der Zahl der Versuche (Greedy: sechs Kandidaten, Reparatur: bis zu 200 Auswertungen). Der Greedy rechnet alle Stufen der Leiter und nimmt die billigste zulässige Lösung (sechs Kandidaten), die Reparatur nimmt die erste Stufe, die gelingt.
4. **Nachbesserung.** Verschieben und Tauschen bis zum lokalen Optimum, für beide Verfahren dieselbe Routine. Die Kürzel: **G0** Greedy (mit Leiter), **G1** G0 mit Nachbesserung, **R0** beste
   Reparatur der Auswertungen 1 bis 200 ohne Nachbesserung, **R1** mit Nachbesserung in der Schleife und am Ende.
5. **Was die Schranke beweist.** Ist die beste Lösung ≤ aufgerundetes bestes L (Kosten sind ganzzahlig), ist sie optimal. Sonst bleibt nur die zertifizierte Lücke; sie liegt über der
   wahren Lücke zum Optimum.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Instanz (erfunden)**")
    typ = st.radio("Familie", C.TYPEN, format_func=lambda t: C.TYP_LABEL[t], key="typ_radio",
                   help="Typ C: Verbrauch 5 bis 25, Kosten 10 bis 50, unabhängig. Typ D: Verbrauch 1 bis 100, Kosten = 111 − Verbrauch ± 10: wer wenig verbraucht, kostet viel.")
    n = st.slider("Fahrten n", *bounds("n_slider"), key="n_slider", help="Größere Instanzen gibt es nur in den eingefrorenen Tabellen (bis 100 Fahrten).")
    m = st.slider("Fahrzeuge m", *bounds("m_slider"), key="m_slider")
    kap = st.slider("Kapazität in % der mittleren Last", *bounds("kap_slider"), step=C.KAP_STEP, key="kap_slider",
                    help="Kapazität b_i = ⌊Kapazität/100 · Summe der Verbräuche des Fahrzeugs / m⌋. Größer heißt lockerer: bei 80 % ist es eng, bei 120 % locker.")
    seed = st.number_input("Zufalls-Seed der Instanz", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Instanz generieren", width="stretch", on_click=randomize_seed)
    st.markdown("**Aufstieg**")
    k = st.slider("Auswertung k", *bounds("k_slider"), key="k_slider",
                  help="Wie viele Auswertungen von L(λ) der Aufstieg schon gemacht hat. Nach Auswertung 1 gilt der Start (Preise = billigste Fahrzeug-Zuordnung).")

sync_query_params({"typ_radio": typ, "n_slider": int(n), "m_slider": int(m), "kap_slider": int(kap), "seed_input": int(seed), "k_slider": int(k)})

settings = ev.Settings(typ, int(n), int(m), int(kap), int(seed), int(k))
an = _analyse(typ, int(n), int(m), int(kap), int(seed))
inst = an["inst"]
a = ev.schritt_ansicht(an, settings.k)
opt, opt_text = optimum_bekannt(settings)

# ------------------------------------------------------------------------------------------------------------------------------------------
# Ergebnis: eine Instanz, Auswertung für Auswertung
st.markdown("## 🎯 Ergebnis: eine Instanz, Auswertung für Auswertung")
st.caption(f"{ev.zelle_text(typ, int(n), int(m), int(kap))}, Zufalls-Seed {int(seed)}. Zähleinheit: Auswertungen von L(λ) (je Auswertung m Rucksack-DPs); Kosten sind Rechenwerte.")
if a["k"] != settings.k:
    st.info(f"Der Aufstieg endete nach {a['iters']} Auswertungen (die Schrittweite wurde zu klein oder x(λ) wurde zulässig): angezeigt wird die letzte, Auswertung {a['k']}.")
m1, m2, m3, m4 = st.columns(4)
m1.metric(f"L(λ) in Auswertung {a['k']}", de(a["L"]), delta=f"beste Schranke bis dahin {de(a['best_l'])}", delta_color="off")
m2.metric("Doppelt gedeckt / offen", f"{a['doppelt']} / {a['offen']}", delta="Fahrten, die x(λ) mehrfach bzw. gar nicht deckt", delta_color="off")
m3.metric("Kosten der Reparatur", "keine" if a["repair"] is None else str(a["repair"]),
          delta=None if (a["repair"] is None or a["best_ub"] is None) else f"beste bekannte Lösung {a['best_ub']}", delta_color="off")
m4.metric("Optimum", "unbekannt" if opt is None else str(opt), delta=None if a["best_ub"] is None or opt is None else f"beste Lösung {a['best_ub'] - opt:+d} gegen Optimum",
          delta_color="off")
c1, c2 = st.columns([3, 2])
ub_verlauf = an["ub_verlauf"]
c1.plotly_chart(V.build_verlauf(an["res"], a["k"], opt, ub_verlauf), width="stretch", key="verlauf_chart")
c2.plotly_chart(V.build_deckung(an["res"]["X"][a["k"] - 1]), width="stretch", key="deckung_chart")
st.caption("Links: der Aufstieg (grau: L(λ) je Auswertung, es fällt auch zwischendurch; blau: beste Schranke; orange: Kosten der Reparatur; grün: beste bekannte Lösung, sie startet beim Greedy mit Leiter). "
           "Rechts: wie oft x(λ) in der gewählten Auswertung jede Fahrt wählt.")
best = an["res"]["best_asg"]
if best is not None:
    st.caption("Geprüft: " + ("die beste bekannte Lösung ist zulässig (unabhängiger Prüfer, Schleifen statt numpy)." if check_feasible(inst, best) else "FEHLER: die beste Lösung verletzt eine Bedingung."))
    if not check_feasible(inst, best):
        st.error("Die beste bekannte Lösung ist nicht zulässig. Das darf nicht vorkommen: bitte melden.")

if opt is None:
    key_opt = f"{typ}-{int(n)}-{int(m)}-{int(kap)}-{int(seed)}"
    if st.button(f"Optimum berechnen (`milp`, Limit {de(C.OPT_LIMIT_S, 0)} s, Spinner zeigt die Zeit)", key="opt_button",
                 help="HiGHS über scipy mit mip_rel_gap = 0; bewiesen heißt Status 0 und die neu gerechnete Zuordnung hat Kosten gleich der Schranke."):
        with st.spinner(f"`milp` rechnet (höchstens {de(C.OPT_LIMIT_S, 0)} s lokal; auf einem langsameren Rechner entsprechend länger) …"):
            t = A.solve_milp(inst, time_limit=C.OPT_LIMIT_S)
        st.session_state["opt_" + key_opt] = dict(opt=t["obj"] if t["proven"] else None, proven=t["proven"], status=t["status"], obj=t["obj"], wall=t["wall"])
        st.rerun()
if opt_text:
    st.caption(opt_text)

st.markdown("## ❓ Kernfrage: Wie weit liegt die Lösung aus den Preisen vom Optimum, und was beweist die Schranke?")
kind, text = ev.verdict_aufstieg(a, opt)
getattr(st, kind)(text)

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Experiment 2: gleiche Ergänzung, andere Startlösung
st.subheader("🔬 Experiment: Gleiche Ergänzung, andere Startlösung")
st.markdown(
    "Greedy und Reparatur benutzen **dieselbe Ergänzungsroutine** (Regret-Greedy mit Leiter, Verdrängung als letzte Hilfe) und dieselbe Nachbesserung; der Greedy startet aus der leeren Zuordnung, "
    "die Reparatur aus der Lösung x(λ) der Preise. **Benannte Falle: der Strohmann-Greedy.** Ein Greedy mit nur einer Stufe der Leiter scheitert oft; hier ist der Gegner der Greedy mit Leiter und, "
    "als Kontrolle zur Zahl der Versuche, ein Greedy mit 200 gestörten Starts."
)
with st.spinner("Rechnet Regret-Greedy und Reparatur auf der Instanz der Seitenleiste (Sekunden, auf einem langsameren Rechner länger) …"):
    vg = _vergleich(typ, int(n), int(m), int(kap), int(seed))
st.markdown("**Die Instanz der Seitenleiste** (live; Zähleinheit: Kosten in Rechenwerten, R0 und R1 mit höchstens 200 Auswertungen)")


def _zelle(v):
    if v is None:
        return "keine Lösung"
    return str(v) if opt is None else f"{v} ({de(100.0 * (v - opt) / opt)} %)"


st.markdown(md_tabelle(["Greedy, eine Stufe (κ = 0)", "G0: Greedy mit Leiter", "G1: G0 mit Nachbesserung", "R0: Reparatur aus den Preisen", "R1: R0 mit Nachbesserung"],
                       [[_zelle(vg["G0_einstufig"]), _zelle(vg["G0"]), _zelle(vg["G1"]), _zelle(vg["R0"]), _zelle(vg["R1"])]]))
st.caption("In Klammern die Lücke zum Optimum, sobald es bekannt ist (Knopf oben). „keine Lösung“ zählt nie als Lücke 0.")
kind, text = ev.verdict_vergleich_instanz(vg, opt)
getattr(st, kind)(text)

s5 = _h5()
st.markdown(f"**Das Raster** (eingefroren, {s5['n_alle']} Instanzen: 8 Zellen mal 6, Typ C und D, 20 bis 100 Fahrten, 5 oder 10 Fahrzeuge, Kapazität 80 und 90 %; Optimum bewiesen bei "
            f"{s5['n_bewiesen']}). Lücke gegen das bewiesene Optimum in %, Mittel ± Standardfehler; „ohne Lösung“ zählt nicht als Lücke.")
zeilen = []
for key, name, erg, start, nb in (("G0", "G0 Greedy mit Leiter", "Regret-Greedy", "leere Zuordnung", "nein"), ("G200", "Greedy, 200 gestörte Starts", "Regret-Greedy", "leere Zuordnung, gestört", "nein"),
                                  ("R0", "R0 Reparatur", "Regret-Greedy", "x(λ) der Preise", "nein"), ("G1", "G1", "Regret-Greedy", "leere Zuordnung", "ja"),
                                  ("G200L", "Greedy, 200 gestörte Starts, nachgebessert", "Regret-Greedy", "leere Zuordnung, gestört", "ja"), ("R1", "R1 Reparatur", "Regret-Greedy", "x(λ) der Preise", "ja")):
    r = s5["stat"][key]
    zeilen.append([name, erg, start, nb, r["n"], pm(r["mean"], r["se"]), de(r["median"]), de(r["max"]), r["optimal"], r["ohne_loesung"]])
st.markdown(md_tabelle(["Verfahren", "Ergänzung", "Startlösung", "Nachbesserung", "n", "Lücke Mittel ± SE", "Median", "Maximum", "genau optimal", "ohne Lösung"], zeilen))
st.caption(f"Greedy mit nur einer Stufe (κ = 0): keine zulässige Lösung in {s5['einstufig_scheitert']} von {s5['n_alle']} Instanzen; mit Leiter in {s5['leiter_scheitert']}. "
           f"Der Greedy mit 200 gestörten Starts: gemessen mit Rauschen 5 % und 20 % der mittleren Kosten (gleichverteilt auf die Wunschzahlen), in der Tabelle steht je Zeile die bessere Stärke (roh {s5['sigma_raw']} %, nachgebessert {s5['sigma_ls']} %).")
zeilen = []
for key, name in (("R0-G0", "R0 − G0"), ("R0-G200", "R0 − G200"), ("R1-G1", "R1 − G1"), ("R1-G200L", "R1 − G200L")):
    p = s5["paare"][key]
    z = p["zaehlung"]
    zeilen.append([name, p["n"], pm(p["mean"], p["se"]), z["A besser"], z["gleich"], z["B besser"]])
st.markdown(md_tabelle(["Paar (gleiche Instanz)", "n", "Differenz in Prozentpunkten (negativ: erstes besser)", "erstes besser", "gleich", "erstes schlechter"], zeilen))
st.plotly_chart(V.build_methoden({"G0": s5["lueck"]["G0"], "G200": s5["lueck"]["G200"], "R0": s5["lueck"]["R0"], "G1": s5["lueck"]["G1"], "G200L": s5["lueck"]["G200L"], "R1": s5["lueck"]["R1"]}),
                width="stretch", key="methoden_chart")
kind, text = ev.verdict_startloesung(s5)
getattr(st, kind)(text)
st.caption("Mit Leiter und Nachbesserung schrumpft der Vorsprung, er verschwindet nicht. Instanzen, auf denen beide gleichziehen, stehen in der Spalte „gleich“; "
           "ein lockeres Kapazitäts-Preset in der Seitenleiste zeigt einen solchen Fall live.")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Experiment 3: wie lange warten?
st.subheader("🔬 Experiment: Wie lange warten? Eine Kontrolle")
st.markdown(
    "Je Instanz läuft der Aufstieg 400 Auswertungen. **τ** ist die Schwelle: der erste Schritt k_τ, ab dem L(λ) ≥ τ·L* gilt (L*, das beste erreichbare L, per Spaltengenerierung bestimmt). "
    "Verglichen wird bei **gleicher Probenzahl K** (Zähleinheit: Reparaturen), Lücke in % gegen das bewiesene Optimum: (a) die Reparatur des **einen** Iterats bei k_τ; (b) das Minimum der ersten K Reparaturen; "
    "(c) das Minimum der K Reparaturen bis k_τ; (d) das Minimum von K Reparaturen **gestörter** Multiplikatoren λ_beste + σ·N(0,1) (σ in Anteilen der mittleren Kosten); "
    "(e) **eine** Reparatur des Mittels der Lösungen x(λ) über das Fenster von (c)."
)
cw1, cw2 = st.columns(2)
tau = cw1.radio("Schwelle τ", C.TAUS, format_func=lambda t: f"{de(100 * t, 1)} % von L*", horizontal=True, key="tau_radio")
K = cw2.radio("Zahl der Proben K", C.KS, horizontal=True, key="K_radio")
a8 = _h8(tau, K)
sp = a8["spalten"]
zeilen = [[sp[key]["name"], sp[key]["n"], sp[key]["ohne_loesung"], pm(sp[key]["mean"], sp[key]["se"])] for key in ("iter", "run_first", "run_window", "pert_1", "pert_4", "pert_16", "mix")]
st.markdown(md_tabelle(["Probenart", "n mit Lösung", "ohne Lösung", "Lücke in %, Mittel ± SE"], zeilen))
cp = a8["paare"]["run_window-run_first"]
st.caption(f"{a8['n']} Instanzen (Typ C und D, 20 bis 60 Fahrten, Kapazität 80 %), k_τ im Mittel {de(a8['k_tau'], 0)}. Gepaart (c) − (b): {pm(cp['mean'], cp['se'])} Prozentpunkte, (c) besser in {cp['besser']}, "
           f"gleich in {cp['gleich']}, schlechter in {cp['schlechter']} von {cp['n']}."
           + (f" In {a8['fenster_gleich_anfang']} von {a8['n']} Instanzen ist das Fenster (c) gleich den ersten K Auswertungen: dort ist (c) = (b)." if a8["fenster_gleich_anfang"] else ""))
st.plotly_chart(V.build_warten([sp[key]["name"] for key in sp], [sp[key]["mean"] for key in sp], [sp[key]["se"] for key in sp]), width="stretch", key="warten_chart")
kind, text = ev.verdict_warten(a8, tau, K)
getattr(st, kind)(text)
st.markdown(
    "**Primal-Rückgewinnung (ergodisches Mittel).** Aus einem Subgradienten-Aufstieg lassen sich primale Lösungen über **gemittelte** Teilproblem-Lösungen gewinnen: Für konvexe Aufgaben zeigen "
    "Larsson, Patriksson und Strömberg (Mathematical Programming 86, 1999), dass bei geeigneten Schrittlängen gewichtete Mittel gegen die Lösungsmenge der Ausgangsaufgabe streben; Barahona und Anbil "
    "erweitern das Subgradienten-Verfahren zum Volume-Verfahren, das neben den Dualwerten näherungsweise Lösungen der LP-Relaxation liefert. Hier sind die Variablen ganzzahlig, ein Mittel ist im Allgemeinen gebrochen und muss noch repariert werden. Gemessen ist nur die einfachste Fassung, Spalte (e): eine Reparatur des "
    "ungewichteten Mittels über das Fenster. Schrittgewichtete Mittel sind an GAP **nicht** gemessen; eine eigene Vormessung gab es nur an einer Block-Familie, nicht an GAP, und sie gehört nicht zu dieser Demo."
)

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Experiment 4: Verfahrenswahl (gelb)
st.subheader("🟡 Experiment: Budget – Lagrange-Heuristik oder Löser?")
st.markdown(
    "**Verfahrenswahl, gelb:** Die Reihenfolge wechselt mit Zelle und Budget; hier steht deshalb eine Zählung je Zelle und Budget, nie eine Schlagzeile. R1 (Aufstieg mit Zeitbudget B, danach Nachbesserung) "
    "gegen `scipy.optimize.milp` (HiGHS, ein Faden, **ohne Warmstart**, kein abstimmbarer Aufruf) mit `time_limit = B`. Zähleinheit: Sekunden Wanduhr (Richtwerte dieses Rechners), "
    "gepaart je Instanz und Budget; Lücke in % gegen den Bezug (bewiesenes Optimum, sonst beste bekannte Lösung aller Läufe)."
)
kind, text = ev.verdict_gleiche_zeit(s5)
st.markdown("**Erst das Raster aus dem Experiment oben, Budget = Zeit von R1** (eingefroren, Instanzen mit bewiesenem Optimum)")
getattr(st, kind)(text)
st.markdown("**Dann der Verlauf über das Budget in fünf Zellen** (eingefroren)")
d_b = _tabelle("budget")
zellen = [tuple(z[:4]) for z in d_b["zellen"]]
cb1, cb2 = st.columns(2)
zelle = cb1.selectbox("Zelle", zellen, format_func=lambda z: ev.zelle_text(*z), key="zelle_select")
B = cb2.select_slider("Zeitbudget B in Sekunden", options=d_b["budgets"], key="budget_select", format_func=lambda b: de(b, 1))
ab = _budget(tuple(zelle))
zeilen = []
for je in ab["je_b"]:
    z = je["zaehlung"]
    zeilen.append([de(je["B"], 1), pm(je["lag"]["mean"], je["lag"]["se"]), f"{pm(je['highs']['mean'], je['highs']['se'])} ({je['highs']['ohne_loesung']})" if je["highs"]["n"] else f"– ({je['highs']['ohne_loesung']})",
                   f"{z['A besser']} / {z['gleich']} / {z['B besser']}"])
st.markdown(md_tabelle(["B (s)", "Lücke R1 %, Mittel ± SE", "Lücke `milp` %, Mittel ± SE (Instanzen ohne Lösung)", "R1 besser / gleich / `milp` besser"], zeilen))
st.plotly_chart(V.build_budget([je["B"] for je in ab["je_b"]], [je["lag"]["mean"] for je in ab["je_b"]], [je["highs"]["mean"] for je in ab["je_b"]]), width="stretch", key="budget_chart")
kind, text = ev.verdict_budget(tuple(zelle), ab, B)
getattr(st, kind)(text)
kind, text = ev.verdict_zeit_opt(ab)
getattr(st, kind)(text)
st.caption(f"Gemessen am {d_b['gemessen_am']} ({d_b['maschine']}) Diese Tabelle ist eingefroren und wird nicht neu gerechnet; geprüft werden ihre Struktur und die Zählungen (tests/test_claims.py). "
           "Bei sehr kleinem Budget liefert `milp` oft nur die erste gefundene Lösung: „gleiche Zeit“ ohne Budgetangabe ist keine Aussage.")

st.markdown("**Live-Duell auf der Instanz der Seitenleiste** (nur Budgets bis 2 s; die Wanduhr hängt von diesem Rechner ab)")
B_live = st.select_slider("Budget des Duells in Sekunden", options=[0.2, 0.5, 1.0, 2.0], key="duell_budget", format_func=lambda b: de(b, 1))
duell_key = f"duell_{typ}-{int(n)}-{int(m)}-{int(kap)}-{int(seed)}-{B_live}"
if st.button("Duell starten (Lagrange R1 gegen `milp`)", key="duell_button"):
    with st.spinner(f"Beide laufen je höchstens {de(B_live, 1)} s (zusammen höchstens etwa {de(2 * B_live + 1, 0)} s) …"):
        r1 = T.r1_lauf(inst, max_iter=100000, t_budget=B_live)
        h = A.solve_milp(inst, time_limit=B_live)
    st.session_state[duell_key] = dict(R1=r1["cost"], H=h["obj"], H_status=h["status"])
if duell_key in st.session_state:
    dd = st.session_state[duell_key]
    bekannt = [x for x in (dd["R1"], dd["H"], opt) if x is not None]
    if bekannt:
        kind, text = ev.verdict_duell(B_live, dd["R1"], dd["H"], min(bekannt), "Optimum" if opt is not None else "beste bekannte Lösung")
        getattr(st, kind)(text)
    else:
        st.warning("Weder R1 noch `milp` fand in diesem Budget eine Lösung.")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Experiment 5: die Reparatur ist nicht der Löser
st.subheader("🔬 Experiment: Die Reparatur ist nicht der Löser")
st.markdown(
    "Verteilung der Lücke von R1 über die Instanzen mit bewiesenem Optimum (Raster oben) und was die Schranke davon beweisen kann. Zähler: Instanzen; Nenner: bewiesene Instanzen bzw. alle Instanzen des Rasters (steht dabei)."
)
st.plotly_chart(V.build_verteilung([x for x in s5["lueck"]["R1"] if x is not None]), width="stretch", key="verteilung_chart")
kind, text = ev.verdict_nicht_loeser(s5)
getattr(st, kind)(text)

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Experiment 6: Empfindlichkeit
st.subheader("🔬 Experiment: Wie empfindlich ist die Reparatur gegen θ0 und die Halbierung?")
t6 = _tune()
st.markdown(
    "θ0 ist die Schrittweite des Aufstiegs, die Halbierung sagt, nach wie vielen Auswertungen ohne neue beste Schranke θ halbiert wird. Die Werte der anderen Experimente (θ0 = 2, Halbierung nach 10) "
    f"wurden auf **getrennten Zufalls-Seeds** ausgesucht ({t6['n_instanzen']} Instanzen in 4 Zellen: Typ C 40×5 und 60×10, Typ D 30×5 und 40×5, Kapazität 80 und 90 %, {t6['n_bewiesen']} mit bewiesenem Optimum), "
    "nicht auf den Instanzen des Rasters. Die Tabelle zeigt, ob die Wahl überhaupt etwas ändert."
)
zeilen = [[de(x["theta0"], 0), x["halve"], x["n"], pm(x["mean"], x["se"], 3)] for x in t6["kombis"]]
st.markdown(md_tabelle(["θ0", "Halbierung nach … Auswertungen", "n", "Lücke von R1 %, Mittel ± SE"], zeilen))
st.plotly_chart(V.build_empfindlichkeit([f"θ0 {de(x['theta0'], 0)}, {x['halve']}" for x in t6["kombis"]], [x["mean"] for x in t6["kombis"]], [x["se"] for x in t6["kombis"]]),
                width="stretch", key="emp_chart")
kind, text = ev.verdict_empfindlichkeit(t6)
getattr(st, kind)(text)
ce1, ce2 = st.columns(2)
th = ce1.select_slider("θ0 (live auf der Instanz der Seitenleiste)", options=[1.0, 2.0], value=C.THETA0, key="theta_select", format_func=lambda x: de(x, 0))
hv = ce2.select_slider("Halbierung nach … Auswertungen (live)", options=[5, 10, 20], value=C.HALVE, key="halve_select")
live = _r1_live(typ, int(n), int(m), int(kap), int(seed), th, hv)
st.caption(f"Diese eine Instanz mit θ0 = {de(th, 0)} und Halbierung nach {hv}: R1 findet {live['cost'] if live['cost'] is not None else 'keine Lösung'}"
           + ("" if opt is None or live["cost"] is None else f" ({de(100.0 * (live['cost'] - opt) / opt)} % über dem Optimum)") + f", {live['iters']} Auswertungen. Eine Instanz ist keine Aussage über das Mittel.")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Grenzen
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wo es steht |
|---|---|---|
| **Der Greedy ist eine Einstellung, keine Eigenschaft von GAP.** | Mit einer Stufe scheitert er in {s5['einstufig_scheitert']} von {s5['n_alle']} Instanzen, mit Leiter in {s5['leiter_scheitert']}; ein anderer Greedy gibt andere Zahlen. | Experiment „Gleiche Ergänzung“ |
| **UB als Ziel ist eine Ersatzgröße.** | Der Schritt t = θ(UB − L)/‖g‖² ist eine Praxisregel: Mit UB statt des Dualwerts sind nach Barahona und Anbil die Voraussetzungen der dort genannten Konvergenzsätze verletzt; L(λ) fällt zwischendurch. | „So funktioniert“, Verlauf oben |
| **Das Optimum ist nicht überall bewiesen.** | Im Raster bewies `milp` {s5['n_bewiesen']} von {s5['n_alle']} Optima innerhalb von {de(T.H5_LIMIT, 0)} s; auf den großen Typ-D-Zellen im Budget-Experiment gilt die beste bekannte Lösung als Bezug. | Experimente „Gleiche Ergänzung“, „Budget“ |
| **`milp` ohne Warmstart und ohne abstimmbare Einstellung.** | Ein abgestimmter Löseraufruf (Warmstart, Heuristik-Aufwand, anderer Löser) kann anders liegen; hier ist nichts davon gemessen. | Experiment „Budget“ |
| **Sekunden sind Richtwerte.** | Die Wanduhr hängt vom Rechner und seiner Auslastung ab, Python-Eigenbau und C++-Löser skalieren verschieden; in der Cloud kann die Reihenfolge anders sein. | Experiment „Budget“ |
| **Gemessen sind nur diese Zellen.** | Typ C und D, 20 bis 100 Fahrten, 5 und 10 Fahrzeuge, Kapazität 80 und 90 % (Budget: nur 80 %, 4 bis 6 Instanzen je Zelle); Typ C ab 150×10 und Typ D 400×10 nicht gemessen; die Typen sind wie bei Yagiura u. a. (2006, Abschnitt 2.2) erzeugt, nicht mit Bibliotheksdateien verglichen. | alle Experimente |
| **Die Reparatur ist nicht der Löser.** | Sie ist nicht in jeder Instanz optimal, und die Schranke beweist es nur selten. | Experiment „Die Reparatur ist nicht der Löser“ |
| **Die Kontrolle zum Warten ist klein.** | 24 Instanzen, nur Kapazität 80 %; bei großem K überlappen sich die Fenster; λ_beste ist erst im Rückblick bekannt. | Experiment „Wie lange warten?“ |
| **Der Greedy ist keine stärkere Heuristik.** | Ein Greedy mit 200 gestörten Starts wurde kontrolliert; stärkere Heuristiken (etwa Tabu-Suche) sind nicht gemessen. | Experiment „Gleiche Ergänzung“ |
| **Abgrenzung zu Nachbarn.** | `kapazitierte-standortplanung-demo` baut schon aus Preisen eine primale Heuristik (Regret, Verschieben, Tauschen); `loeser-oder-heuristik-demo` vergleicht Löser und Heuristik am Set Covering. Neu ist hier nur die Messung gegen einen Greedy mit gleicher Ergänzung, gegen das bewiesene Optimum auf GAP, die Kontrolle des Wartens und das Zeitbudget gegen `milp`. | – |
"""
)

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/lagrange-heuristik-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Fahrten, $m$ Fahrzeuge, Kosten $c_{ij}$, Verbrauch $a_{ij}$ und Kapazität $b_i$. Gesucht ist eine Zuordnung, die jede Fahrt genau einem Fahrzeug gibt, keine Kapazität überschreitet und die Gesamtkosten minimiert.

| Symbol | Bedeutung |
|---|---|
| $i \in \{1,\dots,m\}$, $j \in \{1,\dots,n\}$ | Fahrzeug, Fahrt |
| $x_{ij} \in \{0,1\}$ | gleich 1, wenn Fahrt $j$ von Fahrzeug $i$ gefahren wird, sonst 0 |
| $c_{ij}$, $a_{ij}$, $b_i$ | Kosten, Verbrauch und Kapazität (Rechenwerte) |
| $\lambda_j$ | Preis (Lagrange-Multiplikator) der Fahrt $j$, frei im Vorzeichen |
| $L(\lambda)$, $L^*$ | Wert des Lagrange-Duals bei $\lambda$ und sein Maximum über $\lambda$ |
| $X_i$ | Menge der Zuordnungen, die Fahrzeug $i$ allein zulässig fahren kann (Rucksack-Menge) |
| $g_j$, $t_k$, $\theta_k$ | Subgradient, Schrittlänge und Schrittweite im Schritt $k$ |
| $UB$ | Kosten der besten bekannten zulässigen Lösung |
| $f_{ij}$, $\kappa$ | Wunschzahl der Ergänzung und das Gewicht der Kapazität in ihr |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/lagrange-heuristik-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** $n$ Fahrten, $m$ Fahrzeuge, Kosten $c_{ij}$, Verbrauch $a_{ij}$, Kapazität $b_i$ (alle ganzzahlig). Gesucht ist eine Zuordnung mit minimalen Gesamtkosten.

| Symbol | Bedeutung |
|---|---|
| $i \in \{1,\dots,m\}$, $j \in \{1,\dots,n\}$ | Fahrzeug, Fahrt |
| $x_{ij} \in \{0,1\}$ | Fahrt $j$ fährt Fahrzeug $i$ |
| $c_{ij}$, $a_{ij}$, $b_i$ | Kosten, Verbrauch, Kapazität (Rechenwerte) |
| $\lambda_j$ | Preis (Lagrange-Multiplikator) der Fahrt $j$, frei im Vorzeichen |
| $L(\lambda)$, $L^*$ | Wert des Lagrange-Duals bei $\lambda$, sein Maximum über $\lambda$ |
| $UB$ | beste bekannte zulässige Lösung (Kosten) |

**Modell.**

$$\min \sum_{i=1}^{m}\sum_{j=1}^{n} c_{ij}\,x_{ij}$$

$$\sum_{i=1}^{m} x_{ij} = 1 \quad (j = 1,\dots,n), \qquad \sum_{j=1}^{n} a_{ij}\,x_{ij} \le b_i \quad (i = 1,\dots,m), \qquad x_{ij} \in \{0,1\}$$

**Lagrange-Relaxation der Zuordnungsbedingungen.** Mit $X_i = \{x_i \in \{0,1\}^n : \sum_j a_{ij}x_{ij} \le b_i\}$ zerfällt das relaxierte Problem in $m$ Rucksack-Probleme:

$$L(\lambda) = \sum_{j=1}^{n} \lambda_j + \sum_{i=1}^{m} \min_{x_i \in X_i} \sum_{j=1}^{n} (c_{ij} - \lambda_j)\,x_{ij}$$

Schwache Dualität: $L(\lambda) \le$ Optimum für jedes $\lambda$; $L$ ist konkav und nicht überall differenzierbar.

**Subgradient und Schritt.** Mit $x(\lambda)$ einer Lösung der Rucksäcke:

$$g_j = 1 - \sum_{i=1}^{m} x_{ij}(\lambda), \qquad \lambda^{k+1} = \lambda^{k} + t_k\, g^{k}, \qquad t_k = \theta_k\,\frac{UB - L(\lambda^{k})}{\lVert g^{k}\rVert^{2}}$$

$\theta_k$ ist die Schrittweite (Start $\theta_0$, halbiert nach 10 Auswertungen ohne neue beste Schranke), $t_k$ die Schrittlänge. $UB$ ersetzt den unbekannten Wert $L^*$ im Polyak-Schritt: eine Praxisregel (Barahona und Anbil: sie verletzt die Voraussetzungen der dort genannten Konvergenzsätze).

**Reparatur.** Eine mehrfach gedeckte Fahrt $j$ behält das Fahrzeug $\arg\min_{i:\,x_{ij}(\lambda)=1} c_{ij}$; die offenen Fahrten ergänzt ein Regret-Greedy mit Wunschzahl $f_{ij} = c_{ij} + \kappa\,\bar c\,a_{ij}/b_i$ ($\bar c$ mittlere Kosten, $\kappa \in \{0,1,2,4,8,16\}$: erste Stufe, die gelingt).

**Lücken.** Wahre Lücke und zertifizierte Lücke:

$$\text{Lücke} = 100\,\frac{\text{Kosten} - \text{Optimum}}{\text{Optimum}}\;[\%], \qquad \text{zertifizierte Lücke} = 100\,\frac{UB - \max_k L(\lambda^k)}{\max_k L(\lambda^k)}\;[\%]$$

Sind alle Kosten ganzzahlig und gilt $UB \le \lceil \max_k L(\lambda^k) \rceil$, ist die Lösung optimal.

**Was fehlt.** Das Modell ist vollständig; nicht dargestellt sind die Rucksack-Rekursion der dynamischen Programmierung, die Verdrängung (`eject`) und die Nachbesserung (Verschieben und Tauschen), sie stehen in `lgh_algorithm.py`.

**Literatur** (keine Neuheitsaussage; „zitiert nach“ heißt: Original nicht gelesen). M. Guignard, S. Kim, [RAIRO 21(4), 1987](https://www.numdam.org/item/RO_1987__21_4_307_0/), Lemma 1 (nach Geoffrion 1974): der Dualwert ist das LP über der konvexen
Hülle der Rucksack-Lösungen, geschnitten mit den relaxierten Bedingungen. F. Barahona, R. Anbil, [Preprint, Optimization Online 265](https://optimization-online.org/wp-content/uploads/2001/01/265.pdf): Schrittregel nach Held, Wolfe und Crowder (1974, zitiert nach
Barahona und Anbil), Volume-Verfahren, Heuristiken zur Mengenüberdeckung (darunter Caprara, Fischetti und Toth 1999, zitiert nach Barahona und Anbil). D. G. Cattrysse, L. N. Van Wassenhove, [Report 9010/A, 1990](https://ageconsearch.umn.edu/record/272389/files/erasmus207.pdf):
Multiplikator-Anpassungsverfahren von Fisher, Jaikumar und Van Wassenhove (1986, zitiert nach diesem Bericht). T. Larsson, M. Patriksson, A.-B. Strömberg, [Mathematical Programming 86, 1999](https://www.math.chalmers.se/~mipat/LATEX/Dualerg.pdf): ergodische Mittel.
M. Yagiura, T. Ibaraki, F. Glover, [European Journal of Operational Research 169, 2006](https://leeds-faculty.colorado.edu/glover/article%20-%20Ejection%20Chains%20&%20Path%20Relinking%20for%20GAP%20YagiuraIbarakiGloverEJOR2006.pdf): NP-Schwere, Instanztypen C und D.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
