"""The shared Task 2 checkpoint must load unchanged and reproduce the supplied predictions."""

import csv
import importlib.util
import json
import unittest
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

SHARED = Path(__file__).resolve().parents[1] / "shared_model"


def load_module(name):
    spec = importlib.util.spec_from_file_location(f"shared_{name}", SHARED / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SharedModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_module("dataset")
        model_module = load_module("model")
        cls.checkpoint = torch.load(SHARED / "reference" / "best_model.pt", map_location="cpu", weights_only=True)
        cls.rows, cls.graphs, cls.schema, cls.digest = cls.dataset.read_esol(
            SHARED / "data" / "delaney-processed.csv", cls.checkpoint["feature_schema"]["atomic_numbers"])
        cls.model = model_module.ResGatedGraphConvRegression(**cls.checkpoint["config"])
        cls.model.load_state_dict(cls.checkpoint["model_state_dict"])
        cls.model.eval()

    def test_features_and_data_match_the_checkpoint(self):
        self.assertEqual(self.schema, self.checkpoint["feature_schema"])
        self.assertEqual(self.digest, self.checkpoint["split"]["dataset_digest"])
        self.assertEqual(self.checkpoint["split"], json.loads((SHARED / "reference" / "split.json").read_text()))

    def test_predictions_match_the_supplied_reference(self):
        with (SHARED / "reference" / "predictions.csv").open() as handle:
            reference = {int(r["row_index"]): float(r["y_pred"]) for r in csv.DictReader(handle)}
        self.assertEqual(len(reference), len(self.graphs))
        loader = DataLoader(self.graphs, batch_size=256)
        with torch.no_grad():
            predicted = torch.cat([self.model(b.x, b.edge_index, b.edge_attr, b.batch).flatten() for b in loader])
        expected = torch.tensor([reference[i] for i in range(len(self.graphs))])
        self.assertLess((predicted - expected).abs().max().item(), 1e-4)

    def test_split_partitions_are_disjoint_and_complete(self):
        indices = self.checkpoint["split"]["indices"]
        self.assertEqual([len(indices[p]) for p in ("train", "validation", "test")], [902, 113, 113])
        self.assertEqual(sorted(i for p in indices.values() for i in p), list(range(len(self.graphs))))


if __name__ == "__main__":
    unittest.main()
