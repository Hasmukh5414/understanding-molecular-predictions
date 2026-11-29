# ESOL GNN

Train and compare graph neural networks that predict aqueous solubility (log S) on the ESOL dataset (1,128 molecules). This repository covers the first half of the Understanding Molecular Predictions project: training, model comparison and model selection. The shared checkpoint it produces is the input for the explanation and dashboard work.

## Layout

| Path | Contents |
|---|---|
| `data/raw/delaney-processed.csv` | ESOL source data, unchanged |
| `data/splits/{random,scaffold}/seed-N.csv` | Frozen 80/10/10 splits, one partition label per record |
| `esol/data.py` | Load the CSV; `record_id` is the one-based row number used everywhere |
| `esol/features.py` | SMILES → graph with 45 atom features and 14 bond features |
| `esol/splits.py` | Create, check and load splits |
| `esol/models/` | One file per model |
| `configs/` | Search spaces and experiment plans |
| `runs/` | Training runs (not tracked) |
| `results/` | Leaderboards and final tables (tracked) |
| `tests/` | Unit tests |

## Splits

Each split type has its own complete train / validation / test partition (902 / 113 / 113), created with seeds 0, 1 and 2.

- **Random**: molecules shuffled at random. Repeated structures stay in one partition.
- **Scaffold**: molecules grouped by Bemis–Murcko ring core. Validation and test contain only ring cores that training never sees. Ring-free molecules are grouped by their own structure. Groups larger than half a held-out partition (for example the 254 benzene derivatives) stay in training.

Regenerate and verify with `python -m esol.splits`. The generator refuses to run if the source CSV changes.

## Evaluation rules

1. Report RMSE and MAE in log S as mean ± standard deviation over seeds.
2. Choose models and settings on validation scores only.
3. Evaluate each split type's test partitions once, for the final models.
4. Compare against two baselines: the training-set mean and the ESOL equation column.

## Run the tests

```
python -m unittest discover -s tests
```
