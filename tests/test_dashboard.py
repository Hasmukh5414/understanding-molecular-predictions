"""The dashboard starts without errors on the exported results and reacts to the main selections."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def control(app: AppTest, label: str):
    """The sidebar and chart switches are segmented controls (button groups)."""
    return next(w for w in app.segmented_control if w.label == label)


class DashboardTest(unittest.TestCase):
    def run_app(self) -> AppTest:
        app = AppTest.from_file(APP, default_timeout=180).run()  # opens on the Task 2 page
        app.switch_page("views/model_errors.py").run()
        self.assertEqual([e.value for e in app.exception], [])
        return app

    def test_starts_with_every_block(self):
        app = self.run_app()
        headings = [h.value for h in app.subheader]
        for expected in ("Model comparison", "Predicted vs measured solubility", "Error by molecular characteristics",
                         "Individual molecules"):
            self.assertIn(expected, headings)

    def test_selections_do_not_break_it(self):
        app = self.run_app()
        control(app, "Metric").set_value("MAE").run()
        control(app, "Split type").set_value("scaffold").run()
        control(app, "Seed").set_value("1").run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertTrue(any("seed 1" in m.value for m in app.markdown))

    def test_insight_blocks(self):
        app = self.run_app()
        self.assertIn("Hard for every model, or one model's mistake?", [h.value for h in app.subheader])
        self.assertTrue(any(e.label.startswith("Settings explored") for e in app.expander))
        self.assertTrue(any("seed sd" in m.value for m in app.markdown))
        control(app, "View").set_value("GNN vs ESOL equation error").run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertTrue(any("the ESOL equation's four properties" in m.value for m in app.markdown))

    def test_selected_molecule_shows_every_model(self):
        app = self.run_app()
        next(b for b in app.button if b.label.startswith("Largest error")).click().run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertNotIn("What the GNN learned vs the ESOL equation", [h.value for h in app.subheader])

    def test_no_test_scores(self):
        """The public bundle has no test partition: the shared model is selected on validation data."""
        app = self.run_app()
        self.assertEqual(control(app, "Molecules").options, ["Validation", "Training", "All"])  # no Test
        self.assertEqual(control(app, "Molecules").value, "validation")


class ExplanationsPageTest(unittest.TestCase):
    """Page 2: GNNExplainer scores of the shared model (Task 2)."""

    def run_page(self, molecule: str | None = None) -> AppTest:
        app = AppTest.from_file(APP, default_timeout=180)
        if molecule:
            app.query_params["x_molecule"] = molecule
        app.run()
        app.switch_page("views/explanations.py").run()
        self.assertEqual([e.value for e in app.exception], [])
        return app

    def test_is_the_start_page(self):
        app = AppTest.from_file(APP, default_timeout=180).run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertIn("Score vs prediction error", [h.value for h in app.subheader])
        self.assertEqual([m.label for m in app.metric][:3],
                         ["Necessity above random", "Sufficiency above random", "Seed agreement"])

    def test_starts_with_every_block(self):
        app = self.run_page()
        self.assertIn("Score vs prediction error", [h.value for h in app.subheader])
        self.assertEqual([t.label for t in app.tabs], ["Selected molecule in detail",
                                                       "Which molecules are explained well?",
                                                       "How faithful overall?", "All molecules"])
        self.assertEqual(control(app, "Molecules").value, "test")  # the 113 evaluation molecules first
        # never an empty panel: it starts on the best explained "strong, accurate" example
        self.assertIn(":orange-badge[example: strong, accurate]", [m.value for m in app.markdown])

    def test_all_characteristics(self):
        app = self.run_page()
        next(t for t in app.toggle if t.label.startswith("Show all")).set_value(True).run()
        self.assertEqual([e.value for e in app.exception], [])

    def test_reset_view_returns_to_the_start(self):
        app = self.run_page(molecule="456")  # Etomidate
        control(app, "Atom removal").set_value("delete").run()
        control(app, "Molecules").set_value("validation").run()
        next(s for s in app.selectbox if s.label == "Score").set_value("sufficiency").run()
        next(b for b in app.button if b.label == "Reset view").click().run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertEqual(control(app, "Molecules").value, "test")
        self.assertEqual(control(app, "Atom removal").value, "zero")
        self.assertEqual(next(s for s in app.selectbox if s.label == "Score").value, "quality")
        self.assertIn(":orange-badge[example: strong, accurate]", [m.value for m in app.markdown])

    def test_settings_do_not_break_it(self):
        app = self.run_page()
        control(app, "Atom removal").set_value("delete").run()
        control(app, "Molecules").set_value("validation").run()
        next(s for s in app.selectbox if s.label == "Score").set_value("sufficiency").run()
        self.assertEqual([e.value for e in app.exception], [])

    def test_filters_keep_every_block(self):
        """A functional-group bar or a small box selection filters the whole page."""
        for group in ({"kind": "functional_groups", "value": "sulfur", "label": "with sulfur"},
                      {"kind": "selection", "keys": ["9", "28", "109", "181", "298", "456"], "label": "6 selected"}):
            app = self.run_page()
            app.session_state["x_group"] = group
            app.run()
            self.assertEqual([e.value for e in app.exception], [])
            self.assertTrue(any(b.label == "Clear filter" for b in app.button))
            next(b for b in app.button if b.label == "Clear filter").click().run()
            self.assertFalse(any(b.label == "Clear filter" for b in app.button))

    def test_every_explanation_view(self):
        app = self.run_page()
        examples = next(s for s in app.selectbox if s.label.startswith("Jump to an example"))
        start = next(m.value for m in app.markdown if m.value.startswith("### "))
        examples.set_value(examples.options[-1]).run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertNotIn(start, [m.value for m in app.markdown])  # the example replaced the start molecule
        for mode in ("importance", "features", "bonds", "direction"):
            control(app, "Colour atoms by").set_value(mode).run()
            self.assertEqual([e.value for e in app.exception], [])


if __name__ == "__main__":
    unittest.main()
