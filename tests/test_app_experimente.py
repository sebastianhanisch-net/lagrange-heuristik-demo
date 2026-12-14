"""Ergänzende AppTests zur Vorlage `tests/test_app.py` (Smoke-Test: jeder Button, jeder Regler an Min und Max): Presets mit ihrer Instanz, Optimum-Knopf und Duell, jede Auswahl der Experimente, Permalink,
extreme Größen. AppTest löst keine Klicks im Diagramm aus (nur Knöpfe und Eingaben)."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import lgh_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "▶"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texte(at) -> str:
    teile = [m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info] + [s.value for s in at.success] + [w.value for w in at.warning] + [e.value for e in at.error]
    return "\n".join(teile)


def test_app_loads_without_exception_and_shows_the_standard_case():
    at = _fresh_app()
    assert at.title[0].value.startswith("🧮 Aus Preisen eine Lösung machen")
    text = _texte(at)
    assert "Typ C, 24 Fahrten, 4 Fahrzeuge, Kapazität 80 %, Zufalls-Seed 3" in text
    assert "Kernfrage" in text and "🚧 Wo die Annahmen enden" in text
    assert not at.error, [e.value for e in at.error]


def test_jedes_preset_laedt_ohne_fehler_und_zeigt_seine_instanz():
    for name, p in C.PRESETS.items():
        at = _fresh_app()
        at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
        assert not at.exception, (name, [str(e) for e in at.exception])
        assert f"{p['n']} Fahrten, {p['m']} Fahrzeuge, Kapazität {p['kap']} %, Zufalls-Seed {p['seed']}" in _texte(at), name
        assert not at.error, (name, [e.value for e in at.error])


def test_jeder_button_und_jeder_regler_hat_keine_fehlermeldung_im_rueckgabewert():
    """Ergänzung zum Vorlagen-Test (tests/test_app.py): kein `st.error` nach Klick auf einen Button oder nach Reglerrand."""
    labels = [b.label for b in _fresh_app().button]
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception and not at.error, (label, [e.value for e in at.error])
    for index in range(len(_fresh_app().slider)):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            slider.set_value(int(slider.min if edge == "min" else slider.max)).run(timeout=TIMEOUT)
            assert not at.exception and not at.error, (slider.label, edge)


def test_typ_d_und_seed_grenzen_und_neue_instanz():
    at = _fresh_app()
    at.sidebar.radio(key="typ_radio").set_value("D").run(timeout=TIMEOUT)
    assert not at.exception and "Typ D, 24 Fahrten" in _texte(at)
    at.sidebar.number_input(key="seed_input").set_value(0).run(timeout=TIMEOUT)
    assert not at.exception
    at.sidebar.number_input(key="seed_input").set_value(C.SEED_MAX).run(timeout=TIMEOUT)
    assert not at.exception


def test_optimum_knopf_und_duell_liefern_ein_verdikt():
    at = _fresh_app()
    # Die Instanz der Voreinstellung hat ein eingefrorenes Optimum: der Knopf fehlt dann, das Optimum steht in der Kennzahl.
    assert not any(b.key == "opt_button" for b in at.button)
    assert any(m.label == "Optimum" and m.value == "527" for m in at.metric)
    at.sidebar.number_input(key="seed_input").set_value(777).run(timeout=TIMEOUT)             # unbekannte Instanz: der Knopf erscheint
    knopf = next(b for b in at.button if b.key == "opt_button")
    knopf.click().run(timeout=TIMEOUT)
    assert not at.exception and any(m.label == "Optimum" and m.value not in ("unbekannt", "") for m in at.metric)
    duell = next(b for b in at.button if b.key == "duell_button")
    duell.click().run(timeout=TIMEOUT)
    assert not at.exception and "Bei B = " in _texte(at)


def test_alle_auswahlen_der_experimente_laufen():
    at = _fresh_app()
    for key in ("tau_radio", "K_radio"):
        for opt in at.radio(key=key).options:
            at.radio(key=key).set_value(opt).run(timeout=TIMEOUT)
            assert not at.exception, (key, opt)
    # Auswahlen mit format_func serialisiert AppTest nur mit den ursprünglichen Werten (nicht mit den angezeigten Zeichenketten)
    werte = {"budget_select": [0.2, 0.5, 1.0, 2.0, 5.0], "duell_budget": [0.2, 0.5, 1.0, 2.0], "theta_select": [1.0, 2.0], "halve_select": [5, 10, 20],
             "zelle_select": [("C", 40, 5, 80), ("C", 100, 10, 80), ("D", 40, 5, 80), ("D", 60, 10, 80), ("D", 100, 10, 80)]}
    for key, optionen in werte.items():
        for opt in optionen:
            widget = at.select_slider(key=key) if key != "zelle_select" else at.selectbox(key=key)
            widget.set_value(opt)
            at.run(timeout=TIMEOUT)
            assert not at.exception, (key, opt, [str(e) for e in at.exception])
    assert not at.error


def test_permalink_uebernimmt_werte_und_begrenzt_sie():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["n"] = "1000"
    at.query_params["typ"] = "Z"
    at.query_params["kap"] = "95"
    at.run(timeout=TIMEOUT)
    assert not at.exception
    assert at.sidebar.slider(key="n_slider").value == C.N_MAX
    assert at.sidebar.radio(key="typ_radio").value == C.DEFAULT_TYP
    assert at.sidebar.slider(key="kap_slider").value == 95


@pytest.mark.parametrize("n,m,kap", [(C.N_MIN, C.M_MAX, C.KAP_MIN), (C.N_MAX, C.M_MIN, C.KAP_MAX), (C.N_MIN, C.M_MIN, C.KAP_MIN)])
def test_extreme_instanzgroessen_laufen_ohne_fehler(n, m, kap):
    at = _fresh_app()
    at.sidebar.slider(key="n_slider").set_value(n)
    at.sidebar.slider(key="m_slider").set_value(m)
    at.sidebar.slider(key="kap_slider").set_value(kap)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error
