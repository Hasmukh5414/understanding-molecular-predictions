"""The dashboard starts without errors on the exported results and reacts to the main selections."""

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

    def test_finding_cards(self):
        app = self.run_app()
        cards = [b.key for b in app.button if b.key and b.key.startswith("card_")]
        self.assertGreaterEqual(len(cards), 4)
        self.assertIn("Look-alike molecules: does the model see the difference?", [h.value for h in app.subheader])
        for key in cards:
            app.button(key=key).click().run()
            self.assertEqual([e.value for e in app.exception], [], key)
            app.button(key=key).click().run()  # second click resets
            self.assertEqual([e.value for e in app.exception], [], key)


if __name__ == "__main__":
    unittest.main()
