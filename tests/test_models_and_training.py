import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch_geometric.loader import DataLoader

from esol import train as training
from esol.features import molecule_graph
from esol.models import MODEL_NAMES, USES_BOND_FEATURES, build_model

SMILES = ["C", "c1ccccc1O", "CC(=O)OC", "N#CC(OC1OC(CO)C(O)C1O)c1ccccc1"]


def small_batch():
    graphs = [molecule_graph(s, 0.0, i) for i, s in enumerate(SMILES, 1)]
    return next(iter(DataLoader(graphs, batch_size=len(graphs))))


class ModelTest(unittest.TestCase):
    def test_every_model_returns_one_value_per_molecule(self):
        batch = small_batch()
        for name in MODEL_NAMES:
            model = build_model(name).eval()
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            self.assertEqual(tuple(out.shape), (len(SMILES),), name)

    def test_bond_features_matter_only_where_expected(self):
        batch = small_batch()
        for name in MODEL_NAMES:
            torch.manual_seed(0)
            model = build_model(name).eval()
            a = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            b = model(batch.x, batch.edge_index, torch.zeros_like(batch.edge_attr), batch.batch)
            self.assertEqual(not torch.allclose(a, b), USES_BOND_FEATURES[name], name)

    def test_batched_edges_stay_paired_for_dmpnn(self):
        edges = small_batch().edge_index
        self.assertTrue(torch.equal(edges[:, 0::2], edges[:, 1::2].flip(0)))


class TrainingTest(unittest.TestCase):
    def test_short_run_is_reproducible_and_never_scores_test(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(training, "RUNS_DIR", Path(folder)), \
                mock.patch.dict(training.TRAINING, {"max_epochs": 3}):
            first = training.train("gcn", {"hidden": 16, "num_layers": 1}, "random", 0, "test", verbose=False)
            second = training.train("gcn", {"hidden": 16, "num_layers": 1}, "random", 0, "test",
                                    overwrite=True, verbose=False)
            self.assertEqual(first["validation"], second["validation"])
            self.assertNotIn("test", first)
            run = next(Path(folder).glob("test/gcn/*/random-seed0"))
            self.assertEqual(json.loads((run / "config.json").read_text())["seed"], 0)
            self.assertFalse((run / "test_metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
