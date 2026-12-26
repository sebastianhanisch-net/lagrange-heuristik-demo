# Aus Preisen eine Lösung machen: Lagrange-Heuristik – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-lagrange-heuristik-demo.streamlit.app/)**

Stück der **lagrange-zerlegung** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Der Quellcode liegt unter
[github.com/sebastianhanisch-net/lagrange-heuristik-demo](https://github.com/sebastianhanisch-net/lagrange-heuristik-demo). Ein Subgradienten-Aufstieg liefert Preise und eine untere Schranke, aber keine
zulässige Lösung: manche Fahrten sind doppelt gedeckt, manche offen. Die Demo zeigt an der **verallgemeinerten Zuordnung** (Fahrten auf Fahrzeuge mit Kapazität, erfundener Lieferverkehr, Kosten und
Verbrauch in Rechenwerten), wie man aus den Preisen eine zulässige Lösung repariert, wie weit sie vom bewiesenen Optimum liegt, was die Schranke davon belegt, wann sich das Warten auf bessere Preise lohnt und
wie das Verfahren bei gleichem Zeitbudget gegen `scipy.optimize.milp` (HiGHS, ohne Warmstart) steht.

**Nicht zu verwechseln** mit der Demo `lagrange-kkt-demo`: dort geht es um die KKT-Bedingungen, nicht um Relaxation. Andere Demos der Linie werden hier nur beim Namen genannt.

## Warum dieses Problem

Eine Lagrange-Relaxation ist als Schranke bekannt. Weniger klar ist, was man mit den Preisen **tun** kann, wenn man eine Lösung braucht. Die Frage der Demo: Ist die Lösung, die man aus den Preisen repariert,
besser als die eines Greedys mit **derselben** Ergänzungsroutine, der aus der leeren Zuordnung startet, und wie viel davon ist nur die größere Zahl der Versuche? Dazu das Gegenstück: Die Schranke beweist die
Optimalität der Lösung nur selten, und die zertifizierte Lücke liegt über der wahren Lücke; ein Löser mit gleichem Zeitbudget ist je nach Zelle und Budget vorn oder hinten.

## Kernbotschaft (gemessen, mit Voraussetzungen)

Gilt für **48 erfundene Instanzen** (acht Zellen mit je sechs Wiederholungen: Typ C und Typ D, 20 bis 100 Fahrten, 5 oder 10 Fahrzeuge, Kapazität 80 und 90 % der mittleren Last), diese Python-Umsetzung und einen
Regret-Greedy mit Leiter; das Optimum ist bei 45 von 48 bewiesen (Lücken beziehen sich auf diese 45). Die Reparatur aus den Preisen (bis zu 200 Versuche) schlägt den Greedy mit Leiter (sechs Versuche, einer je Stufe der Leiter) bei sehr ungleicher Versuchszahl
(R0 gegen G0: 45 von 45 Instanzen besser, mit Nachbesserung R1 gegen G1: 44 von 45 besser, 1 gleich; R1 startet mit dem Greedy als Anfangslösung, die 44 von 45 sind deshalb kein unabhängiger Test). Ein Greedy mit 200 gestörten Starts, die Kontrolle zur Zahl der Versuche, holt einen Teil des Abstands auf
(1,45 % statt 2,68 % mit Nachbesserung), bleibt aber hinter R1 zurück: R1 ist in 35 von 45 Instanzen besser, in 9 gleich, in 1 schlechter. Das vorab festgelegte Kriterium (R1 besser als dieser Greedy in mindestens
80 % der Instanzen) ist mit 78 % **verfehlt** (die 9 Gleichstände zählen als nicht besser); die Aussage ist deshalb: **ein Teil des Vorsprungs ist die Zahl der Versuche, ein Teil bleibt der Startlösung aus den Preisen** (gegen diesen gestörten Greedy mit 200 Starts; andere Störungen sind nicht gemessen). Die Schranke beweist die
Optimalität nur selten, in 8 von 48 Instanzen (mit dem exakten Dual-Optimum L* in 9 von 48); sie begrenzt die Lücke von R1 im Mittel auf 0,40 % (bei den 45 Instanzen mit bewiesenem Optimum), die wahre mittlere Lücke liegt bei 0,14 %. Im Rückblick betrachtet (das beste λ ist erst nach dem Lauf bekannt) bringt das Sammeln vieler Reparaturen nahe einem guten Multiplikator den größten Teil des Wartegewinns; ein einzelnes Iterat ist dort deutlich schlechter (ein Iterat gegen das Minimum aus 40 Reparaturen; 24 Instanzen, Kapazität 80 %, τ = 0,999, K = 40). Ein Löser mit gleichem Zeitbudget
liegt je nach Zelle vorn oder hinten (siehe Befunde und Experiment 4 der App).

## Modell

Gegeben sind n Fahrten und m Fahrzeuge, Kosten c<sub>ij</sub>, Verbrauch a<sub>ij</sub> und Kapazität b<sub>i</sub>. Jede Fahrt fährt genau ein Fahrzeug, kein Fahrzeug überschreitet seine Kapazität, die Kosten
sind zu minimieren (NP-schwer, siehe Yagiura u. a. in der Literatur; zum Vergleich mit `milp` gelöst, bewiesen nur innerhalb des Zeitlimits). Relaxiert wird die Zuordnungsbedingung mit einem Multiplikator λ<sub>j</sub> je Fahrt; es bleiben m Rucksack-Probleme, jedes per eigener dynamischer
Programmierung gelöst. Der Subgradient ist g<sub>j</sub> = 1 − (Zahl der Fahrzeuge, die Fahrt j in x(λ) wählen); die Schrittlänge ist t = θ·(UB − L)/‖g‖² mit der besten bekannten zulässigen Lösung UB als
**Ersatzgröße** für den unbekannten Dualwert (eine Praxisregel; Barahona und Anbil halten fest, dass sie die Voraussetzungen der dort genannten Konvergenzsätze nicht erfüllt, siehe Literatur). Die Schrittweite θ startet bei 2 und halbiert sich nach 10 Auswertungen ohne neue beste Schranke. Formeln und Begriffe im Expander
**📐 Mathematische Formulierung** der App.

Die Familien Typ C (Verbrauch 5 bis 25, Kosten 10 bis 50, unabhängig) und Typ D (Verbrauch 1 bis 100, Kosten 111 − Verbrauch ± 10) sind **wie die Typen C und D bei Yagiura, Ibaraki und Glover (2006, Abschnitt 2.2)
erzeugt**; dort ist die Kapazität 80 % der mittleren Last. Die Testdateien der OR-Library sind nicht verglichen. Der Regler „Kapazität in % der mittleren Last“ setzt b<sub>i</sub> = ⌊Kapazität/100 · Summe der Verbräuche des Fahrzeugs / m⌋; größer heißt lockerer.

## Methodik

* **Greedy und Reparatur teilen die Ergänzungsroutine:** ein Regret-Greedy, der für jede offene Fahrt die Differenz der zwei besten Wunschzahlen betrachtet, mit einer **Leiter** für das Gewicht der Kapazität
  (κ = 0, 1, 2, 4, 8, 16) und einer Verdrängung als letzter Hilfe. Der Greedy rechnet **alle sechs Stufen** und nimmt die billigste zulässige Lösung (Mehrfachstart, sechs Kandidaten); die Reparatur nimmt die **erste Stufe, die gelingt** (ein Kandidat je Auswertung). G0 ist der Greedy aus der leeren Zuordnung, R0 die beste rohe Reparatur der
  ersten 200 Auswertungen; G1 und R1 verwenden zusätzlich dieselbe Nachbesserung (Verschieben und Tauschen bis zum lokalen Optimum), R1 auch in der Schleife (Kosten ≤ UB · 1,01).
* **Kontrolle zur Zahl der Versuche:** G200 ist der Greedy mit 200 gestörten Starts (Rauschen 5 % und 20 % der mittleren Kosten, die bessere Stärke steht in der Tabelle), G200L nachgebessert wie R1.
* **Zählregeln:** Lücke = (Kosten − Bezug)/Bezug; „keine Lösung“ zählt nie als Lücke 0 oder Maximum, sondern in einer eigenen Spalte; „nicht bewiesen innerhalb des Limits“ ist zensiert (nie Zeit = Limit),
  daneben stehen Anteil der Erreichenden und Median der Erreichenden; „besser“ heißt kleinere Kosten, Gleichstand wird getrennt gezählt. Zähleinheiten werden nie vermischt: Auswertungen von L(λ), Reparaturen,
  Sekunden (Wanduhr, nur Richtwerte), Instanzen.
* **Bezugswert** heißt hier das bewiesene Optimum (Status 0 von `milp` **und** Kosten gleich der Schranke, neu aus der Zuordnung gerechnet); bei nicht bewiesenen Instanzen die beste bekannte Lösung (steht
  jeweils dabei). `milp` läuft mit einem Faden, `mip_rel_gap = 0` und ohne Warmstart.
* **Notation:** L* ist das Dual-Optimum (per Spaltengenerierung bestimmt), λ die Preise, θ die Schrittweite, t die Schrittlänge.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stehen in `tests/test_claims.py` und sind dort aus den eingefrorenen Tabellen (`data/*.json`) nachgerechnet. Mittel ± Standardfehler, Lücken in Prozent gegen das bewiesene Optimum (45 Instanzen).

| Frage | Befund | Test |
|---|---|---|
| Wie oft scheitert der Greedy? | Mit nur einer Stufe (κ = 0) findet er in **32 von 48** Instanzen keine zulässige Lösung, mit Leiter in 0. Die Zahl hängt an dieser Ausgestaltung des Regrets. | `test_greedy_stufen` |
| Reparatur gegen Greedy, ohne Nachbesserung | R0 0,19 ± 0,04 % gegen G0 5,07 ± 1,03 %; Differenz -4,88 ± 1,02 Prozentpunkte; R0 besser in **45 von 45**. | `test_mittel_und_se_der_verfahren`, `test_gepaarte_zaehlungen` |
| Reparatur gegen Greedy, mit Nachbesserung | R1 0,14 ± 0,03 % gegen G1 2,68 ± 0,31 %; Differenz -2,54 ± 0,30; R1 besser in **44 von 45**, 1 gleich. | `test_mittel_und_se_der_verfahren`, `test_gepaarte_zaehlungen` |
| Kontrolle zur Zahl der Versuche | Greedy mit 200 gestörten Starts: 1,97 ± 0,30 % (roh) und 1,45 ± 0,24 % (nachgebessert, G200L); R0 − G200 = -1,78 ± 0,30 (besser in 36 von 45); R1 − G200L = -1,30 ± 0,23, R1 besser in **35 von 45**, gleich in 9, schlechter in 1. Das vorab festgelegte Kriterium (80 % der Instanzen, 36 von 45) ist mit 78 % **verfehlt**. Mit stärkerem Rauschen (20 %) liegt G200 bei 4,68 %, G200L bei 3,00 %. | `test_gepaarte_zaehlungen`, `test_vorab_festgelegtes_kriterium_ist_verfehlt_und_die_app_sagt_es`, `test_g200_kontrolle_stufen_und_staerken` |
| Wie oft trifft die Reparatur das Optimum? | R1 in **27 von 45** Instanzen, R0 in 25 von 45, G1 und G0 nie. Maximum der Lücke von R1: 0,83 %, 90. Perzentil 0,48 %; bei R0 1,25 %, bei G0 35,84 %, bei G1 7,56 %. | `test_optimal_median_maximum_von_r1_und_r0` |
| Was beweist die Schranke? | Die Optimalität von R1 beweist sie nur in **8 von 48** Instanzen (mit dem exakten Dual-Optimum L* statt des besten L nach höchstens 200 Auswertungen in 9 von 48). Die zertifizierte Lücke (R1 − bestes L)/bestes L liegt bei den 45 Instanzen mit bewiesenem Optimum bei 0,40 % im Mittel (Median 0,34 %, Maximum 1,07 %), also über der wahren mittleren Lücke von R1 (0,14 %). | `test_haerte_der_schranke` |
| Gleiche Zeit gegen `milp` (Raster) | Mit der Zeit von R1 als Budget (mindestens 0,1 s): `milp` liegt im Mittel 2,46 ± 1,29 % über dem Optimum, Median 0,24 %, Maximum 51,75 %; R1 − `milp` = -2,32 ± 1,29; R1 besser in 23, gleich in 15, schlechter in 7 von 45. `milp` ist bis zum Beweis schneller als R1 in 7 von 45 Instanzen. Der Mittelwert hängt an wenigen Ausreißern. | `test_gleiche_zeit_milp`, `test_gepaarte_zaehlungen` |
| Wie lange warten? (Kontrolle, τ = 0,999, K = 40; 24 Instanzen, k<sub>τ</sub> im Mittel 102) | Lücke in %: (a) ein Iterat bei k<sub>τ</sub> 2,08 ± 0,36 % (22 Instanzen, 2 ohne Lösung); (b) Minimum der ersten 40 Reparaturen 1,55 ± 0,30 %; (c) Minimum der 40 Reparaturen bis k<sub>τ</sub> 0,54 ± 0,10 %; (d) 40 Reparaturen gestörter Multiplikatoren (σ = 1 % der mittleren Kosten um das beste λ) 0,93 ± 0,14 %; (e) eine Reparatur des Mittels der Lösungen x(λ) 2,72 ± 0,56 %. (c) − (b) = -1,01 ± 0,25 Prozentpunkte, (c) besser in 17 von 24, gleich in 5, schlechter in 2; (c) gegen (d): besser in 16 von 24, gleich in 6, schlechter in 2. In 1 Instanz ist das Fenster gleich den ersten 40 Auswertungen. | `test_h8_zahlen_tau_0999_k40` |
| Wie lange warten? (τ = 0,99, K = 40, k<sub>τ</sub> im Mittel 47) | (a) 4,34 ± 0,66 % (18 Instanzen, 6 ohne Lösung), (c) 0,99 ± 0,16 %. In **11 von 24** Instanzen ist das Fenster (c) gleich den ersten 40 Auswertungen (b): dort sagt der Vergleich (c) gegen (b) nichts über die Nähe zu L*; bei K = 100 gilt das in **23 von 24** (τ = 0,99). Die Aussage über das Warten gilt nur für kleine K und τ = 0,999. | `test_h8_zahlen_tau_099_k40_fenster_gleich_anfang`, `test_h8_fenster_k100_fast_immer_gleich_anfang` |
| Wie empfindlich ist die Reparatur gegen θ0 und die Halbierung? | Sechs Kombinationen auf 12 Abstimmungs-Instanzen (4 Zellen mal 3, Seeds getrennt von den Messungen): 0,141 ± 0,051 % (θ0 = 1, Halbierung nach 5) bis 0,294 ± 0,102 % (θ0 = 2, nach 20); die gewählte Voreinstellung (2, nach 10) liegt bei 0,146 ± 0,060 %. Abstand bester gegen schlechtester Mittelwert 0,152 Prozentpunkte, Summe der Standardfehler 0,153. Die Summe der Standardfehler ist kein Test, und alle Kombinationen laufen auf denselben 12 Instanzen: gepaart ergab die unabhängige Prüfung t ≈ 1,9 für beste gegen schlechteste Kombination, bei sechs Kombinationen und nachträglicher Wahl nicht signifikant. Ein Unterschied ist bei 12 Instanzen **nicht nachweisbar**; ein kleiner Nachteil der Halbierung nach 20 ist nicht ausgeschlossen. | `test_empfindlichkeit_zahlen` |
| Budget gegen `milp`: Typ C, 40 Fahrten, 5 Fahrzeuge, Kapazität 80 %, 6 Instanzen | B = 0,2 s: R1 0,10 % / `milp` 0,08 % (R1 besser 0, gleich 5, `milp` besser 1); B = 0,5 s: R1 0,08 % / `milp` 0,06 % (R1 besser 0, gleich 5, `milp` besser 1); B = 1,0 s: R1 0,08 % / `milp` 0,00 % (R1 besser 0, gleich 4, `milp` besser 2); B = 2,0 s: R1 0,08 % / `milp` 0,00 % (R1 besser 0, gleich 4, `milp` besser 2); B = 5,0 s: R1 0,08 % / `milp` 0,00 % (R1 besser 0, gleich 4, `milp` besser 2). `milp` beweist das Optimum in 18 von 18 Läufen, Median der erreichenden 0,21 s, Bereich 0,05 bis 0,81 s. | `test_budget_zellen` |
| Budget gegen `milp`: Typ C, 100 Fahrten, 10 Fahrzeuge, Kapazität 80 %, 5 Instanzen | B = 0,2 s: R1 0,76 % / `milp` 38,53 % (R1 besser 5, gleich 0, `milp` besser 0); B = 0,5 s: R1 0,29 % / `milp` 0,14 % (R1 besser 1, gleich 1, `milp` besser 3); B = 1,0 s: R1 0,21 % / `milp` 0,07 % (R1 besser 0, gleich 2, `milp` besser 3); B = 2,0 s: R1 0,21 % / `milp` 0,06 % (R1 besser 0, gleich 1, `milp` besser 4); B = 5,0 s: R1 0,21 % / `milp` 0,00 % (R1 besser 0, gleich 1, `milp` besser 4). `milp` beweist das Optimum in 15 von 15 Läufen, Median der erreichenden 1,23 s, Bereich 0,99 bis 3,52 s. | `test_budget_zellen` |
| Budget gegen `milp`: Typ D, 40 Fahrten, 5 Fahrzeuge, Kapazität 80 %, 5 Instanzen | B = 0,2 s: R1 0,18 % / `milp` 0,35 % (R1 besser 3, gleich 1, `milp` besser 1); B = 0,5 s: R1 0,02 % / `milp` 0,18 % (R1 besser 4, gleich 1, `milp` besser 0); B = 1,0 s: R1 0,02 % / `milp` 0,12 % (R1 besser 3, gleich 2, `milp` besser 0); B = 2,0 s: R1 0,02 % / `milp` 0,12 % (R1 besser 3, gleich 2, `milp` besser 0); B = 5,0 s: R1 0,02 % / `milp` 0,12 % (R1 besser 3, gleich 2, `milp` besser 0). `milp` beweist das Optimum in 10 von 10 Läufen, Median der erreichenden 7,16 s, Bereich 4,27 bis 15,56 s. | `test_budget_zellen` |
| Budget gegen `milp`: Typ D, 60 Fahrten, 10 Fahrzeuge, Kapazität 80 %, 4 Instanzen | B = 0,2 s: R1 2,43 % / `milp` 7,18 % (R1 besser 4, gleich 0, `milp` besser 0); B = 0,5 s: R1 1,15 % / `milp` 0,92 % (R1 besser 2, gleich 0, `milp` besser 2); B = 1,0 s: R1 0,56 % / `milp` 0,53 % (R1 besser 2, gleich 0, `milp` besser 2); B = 2,0 s: R1 0,29 % / `milp` 0,45 % (R1 besser 3, gleich 0, `milp` besser 1); B = 5,0 s: R1 0,29 % / `milp` 0,34 % (R1 besser 2, gleich 0, `milp` besser 2). `milp` beweist das Optimum in 0 von 4 Läufen innerhalb von 20 s (zensiert); Bezug ist die beste bekannte Lösung. | `test_budget_zellen` |
| Budget gegen `milp`: Typ D, 100 Fahrten, 10 Fahrzeuge, Kapazität 80 %, 4 Instanzen | B = 0,2 s: R1 4,68 % / `milp` 7,20 % (R1 besser 2, gleich 0, `milp` besser 2); B = 0,5 s: R1 3,75 % / `milp` 2,37 % (R1 besser 0, gleich 1, `milp` besser 3); B = 1,0 s: R1 1,63 % / `milp` 0,63 % (R1 besser 0, gleich 0, `milp` besser 4); B = 2,0 s: R1 0,30 % / `milp` 0,39 % (R1 besser 3, gleich 0, `milp` besser 1); B = 5,0 s: R1 0,13 % / `milp` 0,18 % (R1 besser 2, gleich 0, `milp` besser 2). `milp` beweist das Optimum in 0 von 4 Läufen innerhalb von 20 s (zensiert); Bezug ist die beste bekannte Lösung. | `test_budget_zellen` |
| Wie lange rechnet R1 im Budget-Experiment? | R1 endet vor dem Budget, wenn die Schrittweite θ unter 10<sup>-4</sup> fällt oder die Lösung bewiesen optimal ist. Bei B = 5 s: nach 44 bis 444 Auswertungen, 0,07 bis 4,44 s Wanduhr (Richtwerte); 23 der 24 Läufe enden wegen θ (248 bis 444 Auswertungen), einer (Typ C, 40 Fahrten) nach 44, weil er bewiesen optimal war. Die Kosten von R1 ändern sich dann mit mehr Budget nicht. | `test_budget_zellen` |

**Voraussetzungen der Budget-Zeilen:** Kapazität 80 %, 4 bis 6 Instanzen je Zelle (Zählungen, keine Signifikanz), `milp` ohne Warmstart und mit einem Faden, eine Maschine, Wanduhr (Richtwerte, auf dem Rechner liefen andere Programme), Python-Eigenbau gegen C++-Löser; „gleiche Zeit“ ohne Budgetangabe ist keine Aussage. Bei kleinem Budget liefert `milp` oft nur die erste gefundene Lösung (Typ C 100×10, B = 0,2 s: 38,53 %). Tabelle eingefroren („gemessen am 2026-12-14, nicht neu gerechnet“): `--check` rechnet Sekunden-Budgets nicht neu, der Test prüft Struktur, Zählungen und Bänder. Eine Aussage der Vormessung zu Typ D 100×10 gilt nur für deren Löseraufruf (anderer Aufruf als `milp`) und wird hier nicht wiederholt.

### Befunde und Korrekturen

Der Plan nannte Erwartungswerte aus Vormessungen auf einem belasteten Rechner. Die Neumessung mit dem eigenen Generator (SplitMix64, feste Zufalls-Seeds) bestätigt die Zahlen des Plans für das Raster
(R1 0,143 ± 0,034 %, G1 2,679 ± 0,306 %, R0 0,191 %, G0 5,070 %, 45 von 48 bewiesen, Greedy mit einer Stufe 32 von 48 ohne Lösung, R1 besser als G1 in 44 von 45). Abweichungen und Ergänzungen:

* **Kontrolle zur Zahl der Versuche (G200).** Im Plan fehlte sie in der Messung der Demo; mit ihr ist das vorab festgelegte Kriterium **verfehlt** (78 % statt 80 %). Die Kernbotschaft wurde deshalb geändert:
  nicht „die Startlösung aus den Preisen schlägt den Greedy“, sondern „ein Teil des Vorsprungs ist die Zahl der Versuche“. Der Vorsprung gegen G1 (-2,54 Prozentpunkte) schrumpft gegen G200L auf -1,30.
* **Abstimmung.** Die Aussage im Gegenlesen, die Abstimmung sei nur auf einer Zelle geschehen, trifft nicht zu: `tune` benutzt vier Zellen mit je drei Wiederholungen (12 Instanzen, getrennte Seeds). Die Zahl der Instanzen
  ist klein, das ist in der App und hier gesagt.
* **Experiment 6** heißt nun „Wie empfindlich ist die Reparatur gegen θ0 und die Halbierung?“; das Hauptergebnis ist, dass bei 12 Instanzen **kein Effekt nachweisbar** ist, ein Fehlschlag der Übertragung wurde nicht gemessen und wird nicht behauptet.
* **Warten.** Für τ = 0,99 und K ≥ k<sub>τ</sub> ist das Fenster (c) gleich den ersten K Auswertungen (b): dort sagt der Vergleich (c) gegen (b) nichts über die Nähe zu L*; die Tabelle nennt die Zahl dieser Instanzen
  und die Spalte (a) „ohne Lösung“.
* **Primal-Rückgewinnung.** Die ergodische Mittelung (Larsson, Patriksson und Strömberg 1999) und das verwandte Volume-Verfahren (Barahona und Anbil) sind hier nur in der einfachsten Fassung gemessen (Spalte (e): eine Reparatur des
  ungewichteten Mittels). Eine eigene Vormessung gab es nur an einer Block-Familie, nicht an GAP; sie steht nicht in dieser Demo.
* **Zahl der Versuche beim Greedy.** Eine Kontrolle beim Gegenlesen (eigener Code, andere Störung) fand für den Greedy mit 200 gestörten Starts höhere Lücken als hier gemessen; die Zahlen hängen an der Art der Störung (hier gleichverteilt, 5 % der mittleren Kosten) und sind nicht übertragbar. Bei 20 % Rauschen liegt der Greedy hier bei 4,68 % bzw. 3,00 %.
* **Greedy ohne Leiter (32 von 48)** hängt an der Ausgestaltung des Regrets (hier mit Verdrängung als letzter Hilfe); eine einfachere Regret-Regel scheitert nach einer Nachzählung beim Gegenlesen noch öfter, das ist in dieser Demo nicht gemessen.
* **Typ D** meint in dieser Demo die Familie mit Kosten gegenläufig zum Verbrauch (nicht die Familie anderer Demos der Linie).

## Ehrliche Grenzen

* Das Optimum ist in drei Instanzen des Rasters (Typ D 40×5) innerhalb von 30 s nicht bewiesen; sie bleiben bei den Lücken außen vor und werden gezählt (45 von 48).
* Greedy ist eine Einstellung, keine Eigenschaft von GAP: andere Wunschzahlen und eine andere Leiter geben andere Zahlen. Eine stärkere Heuristik (Tabu-Suche) ist nicht gemessen.
* `milp` läuft ohne Warmstart und ohne abstimmbaren Aufruf; ein abgestimmter Löseraufruf kann anders liegen. Sekunden sind Richtwerte dieses Rechners, Python-Eigenbau und C++-Löser skalieren verschieden;
  in der Cloud kann die Reihenfolge anders sein.
* Gemessen sind nur die genannten Zellen; Typ C ab 150×10 und Typ D 400×10 nicht; die Familien sind nicht mit Bibliotheksdateien verglichen.
* Die Kontrolle zum Warten hat 24 Instanzen (Kapazität 80 %); λ der Störung ist erst im Rückblick bekannt.
* Die Schranke wird mit UB als Ersatzgröße im Schritt aufgebaut; die von Barahona und Anbil genannten Konvergenzsätze greifen dafür nicht, L(λ) fällt zwischendurch.

## Abgrenzung

* `kapazitierte-standortplanung-demo` baut in einem anderen Modell (Standortwahl mit Zuordnung) ebenfalls primale Lösungen aus Lagrange-Preisen (Regret, Verschieben, Tauschen). Neu ist hier nur die Messung
  gegen einen Greedy mit **gleicher** Ergänzungsroutine, gegen das bewiesene Optimum auf GAP, die Kontrolle zur Zahl der Versuche, die Kontrolle des Wartens und das Zeitbudget gegen `milp`. Zahlen jener Demo werden
  hier nicht übernommen.
* `loeser-oder-heuristik-demo` vergleicht Löser und Heuristik an einer anderen Aufgabe; `fixieren-neu-loesen-demo` und `primalheuristiken-demo` zeigen andere primale Heuristiken. Hier wird nur die Reparatur aus
  Lagrange-Preisen gemessen.
* `lagrange-kkt-demo`: Namensvetter, es geht dort um KKT-Bedingungen, nicht um Relaxation.

## Literatur

Keine Neuheitsaussage. Gelesen sind die verlinkten Arbeiten; was mit „zitiert nach“ steht, ist im Original nicht gelesen.

* M. Guignard, S. Kim: [Lagrangean decomposition for integer programming: theory and applications](https://www.numdam.org/item/RO_1987__21_4_307_0/), RAIRO. Recherche opérationnelle 21(4), 1987, 307–323. Lemma 1 (nach Geoffrion 1974): der Wert des Lagrange-Duals ist der eines linearen Programms über der konvexen Hülle der Teilproblem-Lösungen.
* F. Barahona, R. Anbil: [On some difficult linear programs coming from set partitioning](https://optimization-online.org/wp-content/uploads/2001/01/265.pdf), Preprint, Optimization Online 265. Schrittregel nach Held, Wolfe und Crowder (1974, zitiert nach Barahona und Anbil), Volume-Verfahren (F. Barahona, R. Anbil, Mathematical Programming 87, 2000, zitiert nach dem Preprint) und Heuristiken zur Mengenüberdeckung, darunter Caprara, Fischetti und Toth (1999, zitiert nach Barahona und Anbil).
* D. G. Cattrysse, L. N. Van Wassenhove: [A survey of algorithms for the generalized assignment problem](https://ageconsearch.umn.edu/record/272389/files/erasmus207.pdf), Report 9010/A, Erasmus-Universität Rotterdam, 1990. Dort beschrieben: das Multiplikator-Anpassungsverfahren von Fisher, Jaikumar und Van Wassenhove (1986, zitiert nach diesem Bericht) in einem Branch-and-Bound.
* T. Larsson, M. Patriksson, A.-B. Strömberg: [Ergodic, primal convergence in dual subgradient schemes for convex programming](https://www.math.chalmers.se/~mipat/LATEX/Dualerg.pdf), Mathematical Programming 86, 1999, 283–312. Für konvexe Aufgaben streben geeignet gewichtete Mittel der Teilproblem-Lösungen gegen die Lösungsmenge der Ausgangsaufgabe.
* M. Yagiura, T. Ibaraki, F. Glover: [A path relinking approach with ejection chains for the generalized assignment problem](https://leeds-faculty.colorado.edu/glover/article%20-%20Ejection%20Chains%20&%20Path%20Relinking%20for%20GAP%20YagiuraIbarakiGloverEJOR2006.pdf), European Journal of Operational Research 169, 2006, 548–569. NP-Schwere und die Instanztypen (Abschnitt 2.2).

## Verifikation

Die Suite umfasst 151 Tests.

- **Kern:** Handbeispiel (6 Fahrten, 2 Fahrzeuge; Optimum 31, Greedy 34 und mit Leiter 32, L<sub>0</sub> = 27, L<sub>1</sub> = 28, Dual-Optimum 30,5) gegen Aufzählung und `milp`; Rucksack gegen alle Teilmengen;
  Mini-Instanzen (n = 7, m = 3, 40 Fälle, beide Familien, auch unzulässige) gegen Aufzählung, `milp`, CP-SAT und ein LP über alle Rucksack-Lösungen (`tests/test_oracle_lagrange_heuristik.py`).
- **Randfälle:** n = 1, m = 1, alle Fahrten doppelt gedeckt oder offen, unzulässige Instanz, lockere Kapazität, x(λ) zulässig, Gleichstände.
- **Fehlerfinder:** fünf eingebaute Fehlerklassen (zu große Rucksackkapazität, Ergänzung ohne Kapazitätsprüfung, vertauschtes Vorzeichen, zensiert als Limit, Prüfer nur auf Kosten).
- **Zahlen:** jede Zahl dieser README in `tests/test_claims.py`; eingefrorene Tabellen mit Erzeuger `tools/lgh_make_tables.py` (`--check` rechnet Kosten und Schrittzahlen neu und vergleicht, Sekunden nie).
- **Presets, Layout, Oberfläche:** Presets vollständig und die Optima ihrer Instanzen eingefroren (zweite Prüfung mit CP-SAT); Schnellstart in der Seitenleiste, aktives Preset hervorgehoben; AppTest-Rauchtest
  (jeder Button, jeder Regler an Min und Max, jede Auswahl) und Footer-Test.
- **Kopien:** `tests/test_copies.py` (Prüfsummen des Zufallsgenerators und der Rucksack-Routine für den Vergleich mit den Nachbardemos der Linie).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `lgh_algorithm.py` | Kern: Rucksack-DP, Dual, Greedy mit Leiter, Reparatur, Nachbesserung, Subgradienten-Verfahren, Spaltengenerierung, `milp` |
| `lgh_check.py` | Unabhängiger Prüfer (reines Python): Kosten, Zulässigkeit, lokales Optimum |
| `lgh_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `lgh_evaluation.py` | Zählregeln, Kennzahlen, Verdikte als reine Funktionen |
| `lgh_layout.py` | Fester Kopf (Stylesheet) |
| `lgh_presets.py` | Permalink, Presets (Schnellstart in der Seitenleiste), Zufalls-Seed-Button |
| `lgh_rng.py` | SplitMix64 (Kopie der Vorlage) |
| `lgh_scenario.py` | Instanzen Typ C und D |
| `lgh_tables.py` | Messläufe der eingefrorenen Tabellen, Entscheidungskriterien vorab |
| `lgh_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `modul_frisch.py` | Neu laden der Hilfsmodule nach einem Update in der Cloud |
| `data/*.json` | Eingefrorene Tabellen (Raster, Warten, Budget, Abstimmung, Optima der Presets) |
| `tools/lgh_make_tables.py` | Erzeuger und `--check` der Tabellen |
| `requirements-dev.txt` | Laufzeit plus pytest und OR-Tools |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Kern, Orakel, Randfälle, Fehlerfinder, Zahlen, Presets, Layout, AppTest, Footer, Kopien |

## Bewusst nicht umgesetzt

* Kein PDF-Export.
* Typ C ab 150×10 und Typ D 400×10: nicht gemessen.
* Kein Warmstart für `milp` (HiGHS über scipy bietet ihn nicht an), kein anderer Löser in der App; OR-Tools dient nur als zweite Prüfung in den Tests.
* Schrittgewichtete Mittel der Teilproblem-Lösungen (Primal-Rückgewinnung) an GAP nicht gemessen.
* Bundle und Volume-Verfahren: nicht umgesetzt.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
