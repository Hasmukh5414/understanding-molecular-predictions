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

    def test_feature_mask_score_ignores_zero_features(self):
        from explain.gnnexplainer import atom_scores
        x = torch.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]])
        mask = torch.tensor([[0.8, 0.9, 0.4], [0.7, 0.2, 0.1]])
        self.assertTrue(torch.allclose(atom_scores(mask, x), torch.tensor([0.6, 0.2])))
        self.assertTrue(torch.equal(atom_scores(mask[:, :1], x), mask[:, 0]))

    def test_mask_change_uses_the_bond_mask(self):
        from explain.gnnexplainer import soft_prediction
        from explain.shared import predict
        graph = self.shared.graphs[molecule("Phenol")]
        ones = torch.ones(graph.num_nodes, 1)
        full = predict(self.shared.model, graph)
        self.assertAlmostEqual(soft_prediction(self.shared.model, graph, ones, None), full, places=5)
        self.assertAlmostEqual(soft_prediction(self.shared.model, graph, ones, torch.ones(graph.edge_index.size(1))),
                               full, places=5)
        no_messages = soft_prediction(self.shared.model, graph, ones, torch.zeros(graph.edge_index.size(1)))
        self.assertNotAlmostEqual(no_messages, full, places=3)
        self.assertAlmostEqual(predict(self.shared.model, graph), full, places=6)  # masks removed again

    def test_feature_and_bond_tables(self):
        from explain.gnnexplainer import bond_rows, feature_rows
        graph = self.shared.graphs[molecule("Phenol")]
        symbols = element_symbols(graph, self.shared.feature_names)
        mask = torch.rand(graph.num_nodes, graph.x.size(1))
        rows = feature_rows(0, 0, mask, graph.x, symbols)
        oxygen = next(r for r in rows if r["element"] == "O")
        self.assertEqual(oxygen["hydrogens"], 1)
        self.assertAlmostEqual(oxygen["element_mask"], float(mask[oxygen["atom_index"], 2]), places=6)
        self.assertIsNone(oxygen["charge_mask"])
        bonds = bond_rows(0, 0, torch.arange(graph.edge_index.size(1), dtype=torch.float), graph, symbols)
        self.assertEqual(len(bonds), graph.edge_index.size(1) // 2)
        self.assertEqual({b["bond_type"] for b in bonds}, {"single", "aromatic"})


class FidelityTest(unittest.TestCase):
    def setUp(self):
        self.shared = load_shared()
        self.settings = PLAN["fidelity"]

    def test_batched_masked_predictions_match_single_predictions(self):
        import numpy as np
        from explain.fidelity import predict_masked
        from explain.shared import predict
        graph = self.shared.graphs[molecule("4-Chlorophenol")]
        keep = np.random.default_rng(0).random((8, graph.num_nodes)) > 0.5
        batched = predict_masked(self.shared.model, graph, keep)
        single = [predict(self.shared.model, graph, graph.x * torch.tensor(k, dtype=torch.float32)[:, None])
                  for k in keep]
        self.assertLess(np.abs(batched - np.array(single)).max(), 1e-5)

    def test_phenol_oxygen_beats_random_atoms(self):
        import numpy as np
        from explain.fidelity import molecule_fidelity
        graph = self.shared.graphs[molecule("Phenol")]
        importance = np.array([0, 0, 0, 0, 0, 0, 1.0])  # only the oxygen
        result = molecule_fidelity(self.shared.model, graph, importance, 0.1, self.settings,
                                   np.random.default_rng(0))
        self.assertEqual(result["k"], 1)
        self.assertAlmostEqual(result["fid_plus"], abs(result["prediction_removed"] - result["prediction"]))
        self.assertGreater(result["fid_plus"], result["random_fid_plus"])

    def test_explanation_size(self):
        from explain.fidelity import explanation_size
        self.assertEqual(explanation_size(12, 0.25, 1), 3)
        self.assertEqual(explanation_size(1, 0.1, 1), 1)
        self.assertEqual(explanation_size(3, 0.1, 1), 1)

    def test_delete_masking_equals_predicting_the_smaller_molecule(self):
        import numpy as np
        from torch_geometric.utils import subgraph
        from explain.fidelity import predict_masked
        graph = self.shared.graphs[molecule("4-Chlorophenol")]
        keep = np.random.default_rng(1).random((6, graph.num_nodes)) > 0.4
        keep[0] = True
        batched = predict_masked(self.shared.model, graph, keep, "delete")
        for row, value in zip(keep, batched):
            mask = torch.tensor(row)
            edge_index, edge_attr = subgraph(mask, graph.edge_index, graph.edge_attr, relabel_nodes=True)
            self.assertAlmostEqual(value, self.shared.model(graph.x[mask], edge_index, edge_attr).item(), places=5)

    def test_accuracy_groups_follow_measurement_noise(self):
        from explain.fidelity import accuracy_group
        groups = self.settings["accuracy_groups"]
        self.assertEqual([accuracy_group(e, groups) for e in (0.3, 0.7, 1.4)], ["accurate", "moderate", "wrong"])

    def test_single_atom_contributions(self):
        from explain.atom_effects import single_atom_contributions
        from explain.shared import predict
        graph = self.shared.graphs[molecule("Phenol")]
        full = predict(self.shared.model, graph)
        zero = single_atom_contributions(self.shared.model, graph, "zero")
        for atom in range(graph.num_nodes):
            x = graph.x.clone()
            x[atom] = 0
            self.assertAlmostEqual(zero[atom], full - predict(self.shared.model, graph, x), places=4)
        oxygen = element_symbols(graph, self.shared.feature_names).index("O")
        self.assertGreater(zero[oxygen], 0)  # the hydroxyl oxygen raises the predicted solubility


class StabilityTest(unittest.TestCase):
    def test_identical_seeds_are_perfectly_stable(self):
        import pandas as pd
        from explain.stability import molecule_stability
        table = pd.DataFrame({seed: [0.9, 0.1, 0.5, 0.05] for seed in range(5)})
        result = molecule_stability(table, 0.5, 1)
        self.assertAlmostEqual(result["rank_agreement"], 1.0)
        self.assertEqual(result["top_overlap"], 1.0)
        self.assertTrue(result["same_top_atom"])
        self.assertEqual(result["importance_sd_max"], 0.0)
        self.assertEqual(result["needed_share"], 0.25)

    def test_random_overlap_formula(self):
        from explain.stability import random_jaccard
        self.assertEqual(random_jaccard(5, 5), 1.0)
        self.assertAlmostEqual(random_jaccard(4, 1), 0.25)  # two single atoms coincide with probability 1/4
        self.assertAlmostEqual(random_jaccard(4, 2), (4 / 6) * (1 / 3) + (1 / 6) * 1.0)


class ExamplesAndPerformanceTest(unittest.TestCase):
    def test_quality_is_high_only_when_both_scores_are_high(self):
        import pandas as pd
        from explain.examples import harmonic
        q = harmonic(pd.Series([1.0, 1.0, 0.5, 0.0]), pd.Series([1.0, 0.2, 0.5, 0.0]))
        self.assertEqual(q.round(3).tolist(), [1.0, 0.333, 0.5, 0.0])

    def test_example_selection_rule(self):
        import pandas as pd
        from explain.examples import select
        table = pd.DataFrame({
            "accuracy_group": ["accurate"] * 4 + ["wrong"] * 4 + ["moderate"],
            "quality": [0.9, 0.8, 0.3, 0.2, 0.95, 0.6, 0.5, 0.1, 0.7],
            "quality_delete": [0.9, 0.8, 0.3, 0.2, 0.95, 0.6, 0.5, 0.1, 0.0],
            "rank_agreement": [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.4],
            "flat_explanation": [False] * 9,
        })
        example = select(table, per_cell=1)
        self.assertEqual(example[0], "strong, accurate")
        self.assertEqual(example[3], "weak, accurate")
        self.assertEqual(example[4], "strong, wrong")
        self.assertEqual(example[7], "weak, wrong")
        self.assertEqual(example[8], "least stable")

    def test_accuracy_groups_and_metrics(self):
        import pandas as pd
        from explain.performance import accuracy_group, metrics
        groups = accuracy_group(pd.Series([0.1, 0.5, 0.7, 1.0, 1.2]), {"accurate": 0.5, "wrong": 1.0})
        self.assertEqual(groups.tolist(), ["accurate", "accurate", "moderate", "moderate", "wrong"])
        m = metrics(pd.Series([0.0, 1.0, 2.0]), pd.Series([1.0, 1.0, 1.0]))
        self.assertAlmostEqual(m["rmse"], (2 / 3) ** 0.5)
        self.assertAlmostEqual(m["mae"], 2 / 3)
        self.assertAlmostEqual(m["r2"], 0.0)


if __name__ == "__main__":
    unittest.main()
