# Understanding Molecular Predictions

Graph neural networks predict the aqueous solubility (log S) of the 1,128 molecules in the ESOL dataset, and an interactive Streamlit dashboard shows where they predict well and where they make larger errors. This repository holds the whole project: data, splits, model training and selection, results, and the dashboard.

**Live dashboard:** https://understanding-molecular-predictions.streamlit.app/

## Quick start

With Python 3.12:

```
# dashboard only (reads the results already in this repository)
python -m pip install -r requirements.txt
python -m streamlit run app.py

# training and tests as well
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests
```

## Repository layout

| Path | Contents |
|---|---|
| `app.py` | Dashboard entry point (`streamlit run app.py`) |
| `dashboard/` | Dashboard code: `data.py` loads results, `charts.py` draws the figures, `molecule.py` draws structures |
| `esol/` | Training code (see below) |
| `configs/` | One plan file per experiment |
| `data/raw/delaney-processed.csv` | ESOL source data, unchanged |
| `data/splits/{random,scaffold}/seed-N.csv` | Frozen 80/10/10 splits, one partition label per record |
| `results/<experiment>/` | Leaderboards and the dashboard data (tracked) |
| `runs/` | Raw training runs and model weights (not tracked) |
| `tests/` | Unit tests for data, splits, models, training and the dashboard |
| `requirements.txt` | Dashboard dependencies (installed by Streamlit Community Cloud) |
| `requirements-training.txt` | Adds PyTorch and PyTorch Geometric for training |
| `packages.txt` | Linux libraries RDKit needs to draw molecules on Streamlit Community Cloud |

### Training code (`esol/`)

| Module | Contents |
|---|---|
| `data.py` | Load the CSV; `record_id` is the one-based row number used everywhere |
| `features.py` | SMILES → graph with 45 atom features and 14 bond features |
| `splits.py` | Create, check and load splits |
| `models/` | The 7 models (GCN, GraphSAGE, GAT, GATv2, GINE, AttentiveFP, D-MPNN); the first five share one frame |
| `train.py` | Train one run (never touches test) |
| `run.py` | Run a whole plan in parallel |
| `evaluate.py` | Score final runs on test |
| `results.py` | Build `runs.csv` and `summary.csv`, including baselines |
| `export.py` | Write the dashboard data for one experiment |

## Workflow

```
python -m esol.splits                      # create / verify the frozen splits
python -m esol.run configs/tuning.json     # train every model and setting of a plan
python -m esol.results tuning              # leaderboards: results/tuning/runs.csv, summary.csv
python -m esol.evaluate runs/tuning/<model>/<config_id>/<split_id> ...   # test scores, selected runs only
python -m esol.results tuning --test-check # results/tuning/test_check.csv: every test-scored run + baselines
python -m esol.export tuning               # dashboard data: results/tuning/dashboard-data/
python -m streamlit run app.py             # explore
```

Experiments so far: `baseline` (each model once with default settings) and `tuning` (30 settings per model, the best chosen on mean validation RMSE over 3 random + 3 scaffold runs). The dashboard reads `results/final`, else `results/tuning`, else `results/baseline` — whichever has `dashboard-data/` first — or any folder given in the `ESOL_DASHBOARD_DATA` environment variable. The dashboard data contains training and
validation predictions only; `python -m esol.export <experiment> --with-test` adds test partitions, which are kept out
of the public bundle because the shared model is selected on validation data.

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
  dashboard-data/                         what the dashboard reads (python -m esol.export <experiment>)
```

Rules:

1. A plan file must be named after its experiment.
2. An existing experiment cannot be changed. A different plan needs a new experiment name.
3. Only `esol.train` and `esol.evaluate` write to `runs/`. Only `esol.results` and `esol.export` (the dashboard data in `results/<experiment>/dashboard-data/`) write to `results/`.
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
3. Evaluate each split type's test partitions once, for the final models. Done for the `tuning` experiment
   after the settings were fixed: the 42 selected runs, plus 21 runs of the best setting per split type as a
   sensitivity check (`results/tuning/test_check.csv`). Test scores are not used to choose settings or models.
4. Compare against two baselines: the training-set mean and the ESOL equation column.

## Dashboard

### Layout: from the big picture to one molecule

Each block has a plain heading; where a pattern is clear, a bold line under it states the current finding (for example "Error rises most with heavy atoms") and updates with the selection.

| Block | What it shows | Interaction |
|---|---|---|
| Model comparison | RMSE or MAE of every model on random and scaffold splits (mean ± sd over 3 seeds), the ESOL equation as reference, and the selected model's settings and best epochs. With one seed chosen: that run's training and validation curves per split | Switch RMSE/MAE; click a model to investigate it |
| Overall accuracy | RMSE, MAE and share within ±0.5 log S of the selected model, compared with the ESOL equation; largest and smallest error | Recomputed for the active group; the buttons select that molecule |
| Predicted vs measured solubility, error across the solubility range | How close predictions are, whether they are pulled toward the middle, and where the ESOL equation is wrong too | Click a point to select a molecule; box/lasso-select points to make them the group |
| Error by molecular characteristics | RMSE per group (low → high values) for ten characteristics, functional groups as sorted bars, and a detail chart for one characteristic | Click a panel for its detail; click a functional-group bar or box-select points to make a group |
| Hard for every model, or one model's mistake? | Heatmap of the ten predictions that the most models miss by more than 1 log S, with each model's error per molecule: dark rows are hard for every architecture, a single dark cell is one model's mistake | Click a cell to select that molecule |
| Individual molecules | Every prediction, largest error first; structure, measured and predicted values, the same molecule in other runs, and the closest training molecule | Select a row |

All blocks share three selections: the model, one prediction and one group of predictions. The sidebar picks which molecules are judged (validation by default, training as a reference, or all; test scores are kept out of the dashboard and reported in `results/tuning/test_check.csv`), the split type and, under *Run details*, the seed. Split type and seed default to **All**, which pools the matching runs into the overall picture; choosing one narrows every block, the model comparison included. With both split types shown, trend lines are drawn per split (random solid, scaffold dashed), so the split effect is visible in every error chart. The residual plot shades the typical measurement noise (about 0.6 log S).

### Dashboard data (`results/<experiment>/dashboard-data/`)

| File | Contents |
|---|---|
| `molecules.csv` | One row per molecule: name, SMILES, measured log S, ESOL equation, characteristics |
| `runs.csv` | RMSE and MAE per model, split type, seed and partition |
| `predictions.csv` | Prediction, error and similarity to the closest training molecule, per model, split type, seed and molecule |
| `history.csv` | Training and validation RMSE per epoch, per model, split type and seed |
| `manifest.json` | Source experiment and each model's chosen settings |
