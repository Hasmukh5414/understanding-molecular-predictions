import unittest

from esol.data import load_data
from esol.features import ATOM_DIM, BOND_DIM, molecule_graph
from esol.splits import SEEDS, SPLIT_TYPES, load_split, make_split, scaffold_key


class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()

    def test_all_records_kept(self):
        self.assertEqual(len(self.data), 1128)
        self.assertEqual(self.data["record_id"].tolist(), list(range(1, 1129)))
        self.assertEqual(int(self.data["repeated_structure"].sum()), 22)

    def test_graph_shapes(self):
        graph = molecule_graph("c1ccccc1O", -0.5, 1)  # phenol: 7 atoms, 7 bonds
        self.assertEqual(tuple(graph.x.shape), (7, ATOM_DIM))
        self.assertEqual(tuple(graph.edge_index.shape), (2, 14))
        self.assertEqual(tuple(graph.edge_attr.shape), (14, BOND_DIM))
        self.assertEqual((ATOM_DIM, BOND_DIM), (45, 14))

    def test_single_atom_has_no_edges(self):
        graph = molecule_graph("C", -1.0, 2)
        self.assertEqual(tuple(graph.edge_attr.shape), (0, BOND_DIM))


class SplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()

    def test_frozen_splits_match_generator(self):
        for split_type in SPLIT_TYPES:
            for seed in SEEDS:
                frozen = load_split(split_type, seed, self.data)
                fresh = make_split(self.data, split_type, seed)
                self.assertTrue(frozen["split"].equals(fresh["split"]), f"{split_type}-{seed} changed")
                counts = frozen["split"].value_counts().to_dict()
                self.assertEqual(counts, {"train": 902, "validation": 113, "test": 113})

    def test_scaffold_split_has_no_shared_ring_cores(self):
        scaffolds = self.data["canonical_smiles"].map(scaffold_key)
        for seed in SEEDS:
            split = load_split("scaffold", seed, self.data)["split"]
            train = set(scaffolds[split == "train"])
            for partition in ("validation", "test"):
                self.assertFalse(scaffolds[split == partition].isin(train).any())


if __name__ == "__main__":
    unittest.main()
