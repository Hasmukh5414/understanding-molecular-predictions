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
| `esol/models/` | The 7 models; GCN, GraphSAGE, GAT, GATv2 and GINE share one frame |
| `esol/train.py` | Train one run (never touches test) |
| `esol/run.py` | Run a whole plan in parallel |
| `esol/evaluate.py` | Score final runs on test |
| `esol/results.py` | Build `runs.csv` and `summary.csv`, including baselines |
| `configs/` | One plan file per experiment |
| `runs/` | Training runs (not tracked) |
| `results/` | Leaderboards and final tables (tracked) |
| `tests/` | Unit tests |

## Where outputs go

Every experiment uses one name in three places, and nothing is written anywhere else:

```
configs/<experiment>.json                 the plan: which models and settings (tracked)
runs/<experiment>/                        raw runs (not tracked)
  plan.json                               frozen copy of the plan
  <model>/<config_id>/<split_type>-seed<k>/
    config.json  history.csv  metrics.json  predictions.csv  model.pt
    test_metrics.json  test_predictions.csv   (final models only)
results/<experiment>/                     tables (tracked)
  runs.csv                                one row per run
  summary.csv                             one row per model setting, identical columns for all
```

Rules:

1. A plan file must be named after its experiment.
2. An existing experiment cannot be changed. A different plan needs a new experiment name.
3. Only `esol.train` and `esol.evaluate` write to `runs/`. Only `esol.results` and `esol.export` (the dashboard bundle in `results/<experiment>/dashboard/`) write to `results/`.
4. `config_id` is a short hash of the model and its settings, so identical settings always map to the same folder.
5. Repeat *k* uses split file `seed-k` and training seed *k*. One number describes both.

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
