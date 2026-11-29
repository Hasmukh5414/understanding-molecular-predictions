"""Turn a SMILES string into a graph: atoms are nodes, bonds are edges.

Atom features (45) and bond features (14) are fixed lists. They never depend on
labels or splits, so every model and every split sees identical inputs.
Atom order follows RDKit's parsing of the SMILES, which later lets explanation
scores be mapped back onto the drawn molecule.
"""

from rdkit import Chem
import torch
from torch_geometric.data import Data

# Each category list gets an extra "unknown" slot for values outside it.
ATOM_CATEGORIES = {
    "atomic_number": (1, 6, 7, 8, 9, 15, 16, 17, 35, 53),
    "degree": (0, 1, 2, 3, 4, 5),
    "formal_charge": (-2, -1, 0, 1, 2),
    "hydrogens": (0, 1, 2, 3, 4),
    "hybridization": ("S", "SP", "SP2", "SP3", "SP3D", "SP3D2"),
    "chirality": (0, 1, 2, 3),
}
ATOM_FEATURE_NAMES = [
    f"{name}={value}" for name, values in ATOM_CATEGORIES.items() for value in (*values, "unknown")
] + ["aromatic", "in_ring", "mass_divided_by_100"]

BOND_TYPES = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
BOND_STEREO = ("STEREONONE", "STEREOANY", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS")
BOND_FEATURE_NAMES = (
    [f"type={value}" for value in (*BOND_TYPES, "unknown")]
    + ["conjugated", "in_ring"]
    + [f"stereo={value}" for value in (*BOND_STEREO, "unknown")]
)

ATOM_DIM = len(ATOM_FEATURE_NAMES)
BOND_DIM = len(BOND_FEATURE_NAMES)


def _one_hot(value, categories) -> list[float]:
    return [float(value == category) for category in categories] + [float(value not in categories)]


def atom_features(atom: Chem.Atom) -> list[float]:
    values = (atom.GetAtomicNum(), atom.GetDegree(), atom.GetFormalCharge(),
              atom.GetTotalNumHs(), str(atom.GetHybridization()), int(atom.GetChiralTag()))
    features = []
    for value, categories in zip(values, ATOM_CATEGORIES.values()):
        features += _one_hot(value, categories)
    return features + [float(atom.GetIsAromatic()), float(atom.IsInRing()), atom.GetMass() / 100]


def bond_features(bond: Chem.Bond) -> list[float]:
    return (_one_hot(str(bond.GetBondType()), BOND_TYPES)
            + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
            + _one_hot(str(bond.GetStereo()), BOND_STEREO))


def molecule_graph(smiles: str, target: float, record_id: int) -> Data:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Record {record_id}: invalid SMILES {smiles!r}")
    edges, edge_features = [], []
    for bond in molecule.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        vector = bond_features(bond)
        edges += [(start, end), (end, start)]  # both directions, same features
        edge_features += [vector, vector]
    return Data(
        x=torch.tensor([atom_features(atom) for atom in molecule.GetAtoms()], dtype=torch.float32),
        edge_index=(torch.tensor(edges, dtype=torch.long).t().contiguous()
                    if edges else torch.empty((2, 0), dtype=torch.long)),
        edge_attr=torch.tensor(edge_features, dtype=torch.float32).reshape(-1, BOND_DIM),
        y=torch.tensor([target], dtype=torch.float32),
        record_id=torch.tensor([record_id], dtype=torch.long),
    )
