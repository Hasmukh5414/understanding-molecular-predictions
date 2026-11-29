"""Load the ESOL dataset into a clean table. Source rows are never dropped or changed."""

from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "delaney-processed.csv"
DATA_SHA256 = "8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189"

COLUMNS = {
    "Compound ID": "compound_id",
    "smiles": "smiles",
    "measured log solubility in mols per litre": "measured_log_s",
    # Delaney's ESOL equation. A baseline to compare against, never a model input.
    "ESOL predicted log solubility in mols per litre": "esol_prediction",
    "Minimum Degree": "minimum_degree",
    "Molecular Weight": "molecular_weight",
    "Number of H-Bond Donors": "hbond_donors",
    "Number of Rings": "rings",
    "Number of Rotatable Bonds": "rotatable_bonds",
    "Polar Surface Area": "polar_surface_area",
}


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Return one row per source record.

    record_id is the one-based CSV data-row number and is the key used by
    every split file, run and prediction table.
    """
    raw = pd.read_csv(path)
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    data = raw[list(COLUMNS)].rename(columns=COLUMNS)
    data.insert(0, "record_id", range(1, len(data) + 1))
    data["smiles"] = data["smiles"].astype(str).str.strip()

    canonical = []
    with rdBase.BlockLogs():
        for smiles in data["smiles"]:
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None or molecule.GetNumAtoms() == 0:
                raise ValueError(f"Invalid SMILES in source data: {smiles!r}")
            canonical.append(Chem.MolToSmiles(molecule))
    data["canonical_smiles"] = canonical
    # Repeated structures must always land in the same split partition.
    data["repeated_structure"] = data["canonical_smiles"].duplicated(keep=False)
    return data
