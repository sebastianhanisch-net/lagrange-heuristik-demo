"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

TYPEN = ("C", "D")
TYP_LABEL = {"C": "Typ C: Kosten und Verbrauch unabhängig", "D": "Typ D: Kosten gegenläufig zum Verbrauch"}
DEFAULT_TYP = "C"
N_MIN, N_MAX, DEFAULT_N = 8, 40, 24          # Fahrten; größere Instanzen nur eingefroren (Cloud etwa 3-mal langsamer als lokal)
M_MIN, M_MAX, DEFAULT_M = 2, 6, 4            # Fahrzeuge
KAP_MIN, KAP_MAX, KAP_STEP, DEFAULT_KAP = 80, 120, 5, 80   # Kapazität in % der mittleren Last (größer = lockerer)
SEED_MAX, DEFAULT_SEED = 999999, 3
K_MIN, K_MAX, DEFAULT_K = 1, 200, 30         # Auswertung k des Aufstiegs (Anzeige); gerechnet werden höchstens K_MAX Auswertungen
THETA0, HALVE = 2.0, 10                      # Schrittweite θ0 und Halbierung nach 10 Auswertungen ohne neue beste Schranke
OPT_LIMIT_S = 10.0                           # Zeitlimit für den Optimum-Knopf (milp); nicht bewiesen heißt: kein Optimum angeben
DUELL_B_MAX = 2.0                            # größtes Budget des Live-Duells in Sekunden

# Experiment 3 (H8): Reglerwerte der eingefrorenen Tabelle
TAUS = (0.99, 0.999)
KS = (10, 40, 100)

COLOR_L = "#8e8e8e"
COLOR_BEST_L = "#4c78a8"
COLOR_UB = "#2F6B65"
COLOR_RAW = "#e08a1e"
COLOR_OPT = "#c0392b"
COLOR_OK = "#2F6B65"
COLOR_OPEN = "#e08a1e"
COLOR_DOUBLE = "#c0392b"
COLOR_LAG = "#2F6B65"
COLOR_HIGHS = "#4c78a8"

PRESETS = {
    "Standardfall: Greedy daneben, Reparatur optimal": {"typ": "C", "n": 24, "m": 4, "kap": 80, "seed": 3, "k": 30},
    "Typ D: Greedy weit daneben": {"typ": "D", "n": 24, "m": 4, "kap": 80, "seed": 1, "k": 60},
    "Schranke beweist das Optimum": {"typ": "C", "n": 24, "m": 4, "kap": 95, "seed": 3, "k": 34},
    "Lockere Kapazität: Greedy reicht": {"typ": "C", "n": 24, "m": 4, "kap": 120, "seed": 2, "k": 30},
}
PRESET_HELP = {
    "Standardfall: Greedy daneben, Reparatur optimal": "Typ C, 24 Fahrten, 4 Fahrzeuge, Kapazität 80 %: der Greedy liegt über dem Optimum, die Reparatur aus den Preisen findet es, die Schranke beweist es noch nicht. Voreinstellung.",
    "Typ D: Greedy weit daneben": "Typ D, Kapazität 80 %: der Greedy liegt weit über dem Optimum, die Reparatur kommt in 200 Auswertungen nahe heran, ohne es zu treffen.",
    "Schranke beweist das Optimum": "Typ C, Kapazität 95 %: der Aufstieg endet, weil x(λ) jede Fahrt genau einmal deckt; die beste Schranke ist dann das Optimum und beweist es.",
    "Lockere Kapazität: Greedy reicht": "Typ C, Kapazität 120 %: schon der Greedy trifft das Optimum, die Reparatur ändert nichts (Fall ohne Effekt).",
}
