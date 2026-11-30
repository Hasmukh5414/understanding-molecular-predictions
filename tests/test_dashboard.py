"""The dashboard starts without errors on the exported results and reacts to the main selections."""

import os
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class DashboardTest(unittest.TestCase):
    def run_app(self) -> AppTest:
        app = AppTest.from_file(APP, default_timeout=180).run()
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
        radio = {r.label: r for r in app.radio}
        radio["Metric"].set_value("MAE").run()
        {r.label: r for r in app.radio}["Split type"].set_value("scaffold").run()
        {r.label: r for r in app.radio}["Seed"].set_value(1).run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertTrue(any("seed 1" in m.value for m in app.markdown))

    def test_insight_blocks(self):
        app = self.run_app()
        self.assertIn("Hard for every model, or one model's mistake?", [h.value for h in app.subheader])
        self.assertTrue(any(e.label.startswith("Settings explored") for e in app.expander))
        self.assertTrue(any("seed sd" in m.value for m in app.markdown))
        {r.label: r for r in app.radio}["View"].set_value("GNN vs ESOL equation error").run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertTrue(any("the ESOL equation's four properties" in m.value for m in app.markdown))

    def test_selected_molecule_shows_every_model(self):
        app = self.run_app()
        next(b for b in app.button if b.label.startswith("Largest error")).click().run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertNotIn("What the GNN learned vs the ESOL equation", [h.value for h in app.subheader])

    def test_test_scores_hidden_by_default(self):
        os.environ.pop("ESOL_SHOW_TEST", None)
        app = self.run_app()
        options = {r.label: r for r in app.radio}["Molecules"].options
        self.assertNotIn("Test", options)
        self.assertEqual({r.label: r for r in app.radio}["Molecules"].value, "validation")

    def test_test_scores_behind_switch(self):
        os.environ["ESOL_SHOW_TEST"] = "1"
        try:
            app = self.run_app()
            molecules = {r.label: r for r in app.radio}["Molecules"]
            self.assertIn("Test", molecules.options)
            self.assertEqual(molecules.value, "test")  # test becomes the default once it is shown
            self.assertEqual(app.selectbox[0].value, "attentivefp")  # but the starting model is chosen on validation
            {r.label: r for r in app.radio}["Split type"].set_value("scaffold").run()
            self.assertEqual([e.value for e in app.exception], [])
        finally:
            os.environ.pop("ESOL_SHOW_TEST", None)


if __name__ == "__main__":
    unittest.main()
