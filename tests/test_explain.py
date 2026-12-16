"""Task 2: the GNNExplainer runner on the shared model."""

import unittest

import torch

from explain.gnnexplainer import build_explainer, element_symbols, explain_molecule, load_plan
from explain.shared import ROOT, load_shared

PLAN = load_plan(ROOT / "configs" / "gnnexplainer.json")
SETTINGS = {**PLAN["explainer"], "epochs": 50}  # short runs keep the tests fast


def molecule(name: str) -> int:
    rows = load_shared().rows
    return next(i for i, r in enumerate(rows) if r["Compound ID"].strip() == name)


class ExplainTest(unittest.TestCase):
    def setUp(self):
        self.shared = load_shared()
        self.explainer = build_explainer(self.shared.model, SETTINGS)

    def test_split_covers_every_molecule_once(self):
        self.assertEqual([self.shared.partition.count(p) for p in ("train", "validation", "test")], [902, 113, 113])

    def test_one_importance_per_atom_between_zero_and_one(self):
        graph = self.shared.graphs[molecule("Phenol")]
        importance, info = explain_molecule(self.explainer, self.shared.model, graph, seed=0)
        self.assertEqual(importance.shape, (graph.num_nodes,))
        self.assertTrue(((importance >= 0) & (importance <= 1)).all())
        self.assertGreaterEqual(info["mask_change"], 0)
        self.assertEqual(element_symbols(graph, self.shared.feature_names), ["C"] * 6 + ["O"])

    def test_same_seed_gives_same_explanation(self):
        graph = self.shared.graphs[molecule("Phenol")]
        first, _ = explain_molecule(self.explainer, self.shared.model, graph, seed=3)
        second, _ = explain_molecule(self.explainer, self.shared.model, graph, seed=3)
        self.assertTrue(torch.equal(first, second))

    def test_weights_stay_fixed(self):
        before = {k: v.clone() for k, v in self.shared.model.state_dict().items()}
        explain_molecule(self.explainer, self.shared.model, self.shared.graphs[molecule("Phenol")], seed=0)
        after = self.shared.model.state_dict()
        self.assertTrue(all(torch.equal(before[k], after[k]) for k in before))

    def test_single_atom_molecule(self):
        graph = self.shared.graphs[molecule("Methane")]
        importance, _ = explain_molecule(self.explainer, self.shared.model, graph, seed=0)
        self.assertEqual(importance.shape, (1,))


if __name__ == "__main__":
    unittest.main()
