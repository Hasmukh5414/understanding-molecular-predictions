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


if __name__ == "__main__":
    unittest.main()
