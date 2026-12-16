# Understanding Molecular Predictions

Graph neural networks predict the aqueous solubility (log S) of the 1,128 molecules in the ESOL dataset. The project
has two parts: first we built, tuned and compared our own models and a dashboard that shows where they predict well
and where they fail (Task 1); then every group received one shared trained model, whose predictions we explain and
whose explanations we evaluate for fidelity (Task 2). This repository holds both parts.

**Live dashboard:** https://understanding-molecular-predictions.streamlit.app/

## Project flow

```
 Task 1: our own models                                   Task 2: one shared model
 ──────────────────────                                   ────────────────────────
 ESOL data ─► frozen splits ─► 7 GNN architectures         shared checkpoint (fixed weights)
   (data/)    random + scaffold  (esol/models/)              (shared_model/)
              3 seeds each            │                            │
                                      ▼                            ▼
                          baseline: default settings        reproduce supplied results  ✔
                          (configs/baseline.json)                   │
                                      │                             ▼
                                      ▼                     GNNExplainer atom importance ✔
                          tuning: 30 settings per model             │
                          × 6 runs = 1,260 runs                     ▼
                          (configs/tuning.json)             fidelity+ / fidelity− vs random masks,
                                      │                     second criterion          (next)
                                      ▼                             │
                          choose on validation only,                ▼
                          test checked once                 dashboard: scores beside errors (next)
                          (results/tuning/)
                                      │
                                      ▼
                          error dashboard (app.py)
```

| Stage | What was done | Where |
|---|---|---|
| 1. Data and splits | ESOL CSV unchanged; random and Bemis–Murcko scaffold 80/10/10 splits, seeds 0–2, frozen as files | `data/`, `esol/splits.py` |
| 2. Models | GCN, GraphSAGE, GAT, GATv2, GINE, AttentiveFP and our own D-MPNN on the same 45 atom + 14 bond features | `esol/models/`, `esol/features.py` |
| 3. Baseline | Every model once with plain default settings (42 runs) | `configs/baseline.json`, `results/baseline/` |
| 4. Tuning | 30 random settings per model, each trained on 3 random + 3 scaffold splits (1,260 runs, about 28 CPU hours) | `configs/tuning.json`, `results/tuning/` |
| 5. Selection and test | Best setting per model by mean validation RMSE; test partitions scored once afterwards | `results/tuning/summary.csv`, `test_check.csv` |
| 6. Error dashboard | Where and why the selected models make large errors | `app.py`, `dashboard/` |
| 7. Shared model | The model every group uses for Task 2, kept exactly as supplied and checked to reproduce its results | `shared_model/` |
| 8. Explanations | GNNExplainer on every molecule of the shared split, 5 seeds each: one importance value (0–1) per atom | `explain/`, `configs/gnnexplainer.json`, `results/gnnexplainer/` |
| 9. Fidelity | Fidelity+ and Fidelity− over 10–90 % of atoms, two masking operations, 50 random atom sets, robust fidelity | `explain/fidelity.py`, `results/gnnexplainer/fidelity*.csv` |
| 10. Stability and sparsity | Agreement of the 5 seeds' explanations (rank agreement, top-atom overlap vs chance) and how concentrated the importance is | `explain/stability.py`, `results/gnnexplainer/stability.csv` |
| 11. Settings check | GNNExplainer rerun with 5 other settings (fewer epochs, bond masks, feature masks) on 100 held-out molecules, scored with the same fidelity and stability measures | `explain/settings_check.py`, `results/gnnexplainer/settings_check.csv` |
| 12. Dashboard | Next: an Explanations page next to the Task 1 dashboard | to follow |

## Task 1 results

Validation RMSE in log S, mean over 3 seeds per split type, for each model's selected setting (lower is better).
Test RMSE is the one-time check after selection.

| Model | Baseline (mean of both splits) | Tuned: random | Tuned: scaffold | Test: random | Test: scaffold |
|---|---|---|---|---|---|
| **AttentiveFP** | 0.631 | **0.573** | 0.677 | **0.586** | 0.730 |
| D-MPNN | 0.707 | 0.618 | 0.690 | 0.629 | **0.682** |
| GraphSAGE | 0.672 | 0.616 | 0.693 | 0.664 | 0.768 |
| GINE | 0.691 | 0.635 | 0.680 | 0.705 | 0.788 |
| GAT | 0.683 | 0.662 | **0.655** | 0.711 | 0.736 |
| GCN | 0.678 | 0.610 | 0.726 | 0.928 | 0.795 |
| GATv2 | 0.677 | 0.650 | 0.703 | 0.738 | 0.762 |
| ESOL equation | 0.878 | 0.931 | 0.825 | 0.913 | 0.951 |
| Training-set mean | 2.004 | 1.970 | 2.037 | 2.212 | 2.111 |

AttentiveFP has the lowest mean validation RMSE (0.625) and is the dashboard's default model; D-MPNN, GraphSAGE, GINE
and GAT follow within 0.035. Every model beats the ESOL equation. Scaffold splits are harder than random splits for
almost every model, because their validation and test molecules have ring cores never seen in training. GCN's random
test RMSE is inflated by one molecule: it predicts −15.2 log S for methane (measured −0.9), a single atom with no
bonds; without it that run's test RMSE drops from 1.45 to 0.55.

## Task 2: the shared model

`shared_model/` holds the residual gated graph convolution network handed out to every group, unchanged (see
[`shared_model/README.md`](shared_model/README.md)). It uses a smaller feature set (11 atom features, 1 bond feature)
and one DeepChem scaffold split. Its RMSE is 0.438 / 0.877 / 0.934 (train / validation / test), against 0.852 /
1.205 / 1.013 for the ESOL equation on the same molecules. Our evaluation reproduces every supplied prediction to
within 1e-6. Its weights stay fixed; Task 2 explains this model rather than our own.

## Quick start

With Python 3.12:

```
# dashboard only (reads the results already in this repository)
python -m pip install -r requirements.txt
python -m streamlit run app.py

# training, the shared model and tests as well
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests
```

## Repository layout

| Path | Contents |
|---|---|
| `data/raw/delaney-processed.csv` | ESOL source data, unchanged |
| `data/splits/{random,scaffold}/seed-N.csv` | Task 1: frozen 80/10/10 splits, one partition label per record |
| `esol/` | Task 1: training code (see below) |
| `configs/` | One plan file per experiment: Task 1 `baseline`, `tuning`; Task 2 `gnnexplainer` |
| `results/<experiment>/` | Task 1: leaderboards, test check and dashboard data (tracked) |
| `runs/` | Task 1: raw training runs and model weights (not tracked) |
| `app.py`, `dashboard/` | Dashboard: `data.py` loads results, `charts.py` draws the figures, `molecule.py` draws structures |
| `shared_model/` | Task 2: the shared model, code, checkpoint and reference results exactly as supplied |
| `explain/` | Task 2: loads the shared model (`shared.py`), runs GNNExplainer (`gnnexplainer.py`), scores fidelity (`fidelity.py`) and stability (`stability.py`), compares GNNExplainer settings (`settings_check.py`) |
| `results/gnnexplainer/` | Task 2: per-molecule predictions, per-run diagnostics and per-atom importance |
| `tests/` | Unit tests for data, splits, models, training, the dashboard and the shared checkpoint |
| `requirements.txt` | Dashboard dependencies (installed by Streamlit Community Cloud) |
| `requirements-training.txt` | Adds PyTorch and PyTorch Geometric for training and the shared model |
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

## Task 1 in detail

### Workflow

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

### Where outputs go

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

### Splits

Each split type has its own complete train / validation / test partition (902 / 113 / 113), created with seeds 0, 1 and 2.

- **Random**: molecules shuffled at random. Repeated structures stay in one partition.
- **Scaffold**: molecules grouped by Bemis–Murcko ring core. Validation and test contain only ring cores that training never sees. Ring-free molecules are grouped by their own structure. Groups larger than half a held-out partition (for example the 254 benzene derivatives) stay in training.

Regenerate and verify with `python -m esol.splits`. The generator refuses to run if the source CSV changes.

### Evaluation rules

1. Report RMSE and MAE in log S as mean ± standard deviation over seeds.
2. Choose models and settings on validation scores only.
3. Evaluate each split type's test partitions once, for the final models. Done for the `tuning` experiment
   after the settings were fixed: the 42 selected runs, plus 21 runs of the best setting per split type as a
   sensitivity check (`results/tuning/test_check.csv`). Test scores are not used to choose settings or models.
4. Compare against two baselines: the training-set mean and the ESOL equation column.

### Dashboard

#### Layout: from the big picture to one molecule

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

#### Dashboard data (`results/<experiment>/dashboard-data/`)

| File | Contents |
|---|---|
| `molecules.csv` | One row per molecule: name, SMILES, measured log S, ESOL equation, characteristics |
| `runs.csv` | RMSE and MAE per model, split type, seed and partition |
| `predictions.csv` | Prediction, error and similarity to the closest training molecule, per model, split type, seed and molecule |
| `history.csv` | Training and validation RMSE per epoch, per model, split type and seed |
| `manifest.json` | Source experiment and each model's chosen settings |

## Task 2 in detail

### GNNExplainer (`python -m explain.gnnexplainer configs/gnnexplainer.json`)

GNNExplainer learns one mask value between 0 and 1 per atom. The atom features are multiplied by the mask and the
mask is optimised so that the masked molecule keeps the model's prediction (squared error, the regression form)
while as few atoms as possible stay switched on (size and entropy penalties). The final mask value is the atom's
importance. It has no sign: it says how much the model needs an atom, not whether the atom raises or lowers log S.

| Setting | Value | Why |
|---|---|---|
| Explanation type | `model` (explain the model's prediction, not the measured value) | The task asks how explanations reflect the model's behaviour; also meaningful for wrong predictions |
| Mask | one value per atom (`node_mask_type="object"`), no bond mask | Atom scores directly; bond masks made results unstable in a first check |
| Optimisation | 1000 epochs, Adam lr 0.01, PyG default penalties (size 1.0 mean, entropy 0.1) | Shorter runs did not keep the prediction |
| Seeds | 0–4 for every molecule | GNNExplainer starts from random mask values; repeated runs measure stability |
| Molecules | all 1,128 of the shared split | Validation and test are the main evaluation set; training is a reference |

Outputs in `results/gnnexplainer/`: `molecules.csv` (partition, measured and predicted log S, error, atom count),
`explanations.csv` (per molecule and seed: prediction with the soft mask applied and its change), `atom_importance.csv`
(per molecule, seed and atom: element and importance) and `manifest.json` (plan, checkpoint fingerprint, versions).
Row numbers follow the shared model (`row_index` from 0; `record_id = row_index + 1`).

### Fidelity (`python -m explain.fidelity gnnexplainer`)

The explanation of a molecule is its most important atoms (mean importance over the 5 seeds). For each share of
atoms from 10 % to 90 %:

- **Fidelity+** = |prediction − prediction without the selected atoms| (higher: the atoms are needed)
- **Fidelity−** = |prediction − prediction with only the selected atoms| (lower: the atoms are enough)

Both are absolute changes in predicted log S, the regression form of the fidelity definitions. Each is compared with
50 random atom sets of the same size; `plus_beats_random` / `minus_beats_random` give the share of random sets the
explanation beats, and the curve average summarises a molecule without depending on one size.

| Choice | Setting |
|---|---|
| Removing an atom | two variants: `zero` (all 11 features set to 0, what GNNExplainer's mask does) and `delete` (atom and bonds removed) |
| Robust fidelity | Zheng et al. (ICLR 2024): each explanation atom removed with probability 0.1, or each other atom with probability 0.1; 50 samples |
| Flat explanations | importance range < 0.05: top atoms are arbitrary, flagged `flat_explanation` (63 molecules, 61 of them training) |
| Accuracy groups | accurate ≤ 0.5, moderate, wrong > 1.0 log S absolute error (measurement noise is about 0.6) |

Main result (224 validation + test molecules with informative explanations, curve averages): with atoms switched
off, the explanation beats random for Fidelity+ in 92 % of molecules and for Fidelity− in 64 %. With atoms deleted it
does worse than random (22 % and 29 %): deleting any atom makes the molecule smaller, which the model reads as more
soluble, and GNNExplainer's choices (more O and N than random) partly cancel that size effect. GNNExplainer therefore
finds the atoms whose chemical identity the model uses, not its size effect. Explanation quality differs little
between accurate and wrong predictions.

Outputs: `fidelity.csv` (one row per molecule, masking and share), `fidelity_summary.csv` (one row per molecule and
masking: curve averages, value at 30 %, flags, accuracy group) and `fidelity_by_seed.csv` (each seed's explanation).

### Stability and sparsity (`python -m explain.stability gnnexplainer`)

Second evaluation criterion: GNNExplainer starts from random mask values, so the 5 seeds are compared pair by pair.
`rank_agreement` is the mean Spearman correlation of the atom importances (1 = same order); `top_overlap` is the mean
Jaccard overlap of the top 30 % of atoms, next to `random_top_overlap`, the exact chance level for random atom sets;
`fid_plus_sd` shows whether the Fidelity+ score itself changes with the seed. Sparsity of the mean explanation:
`needed_share` (atoms with importance above 0.5) and `top_mass_share` (share of the importance in the top 30 %).

Held-out molecules with informative explanations: median rank agreement 0.95 and top-atom overlap 0.83 (chance 0.19);
only 1 % fall below 0.5. The least stable molecules are ring hydrocarbons with many equivalent carbons. Stable
explanations are also more faithful (rank agreement vs Fidelity+ beating random: Spearman +0.31); stability does not
depend on prediction accuracy. About 1 atom in 10 has importance above 0.5.

### Settings check (`python -m explain.settings_check gnnexplainer --molecules 100`)

Checks that the conclusions do not hinge on our GNNExplainer settings. 100 held-out molecules (random sample, seed 0)
are explained again with 5 seeds under each variant and scored exactly like the main run (zero and delete masking,
fraction curve 0.1–0.9). For feature masks the atom score is the mean mask over the atom's non-zero features.

| Variant | Mask keeps prediction (median change) | Fid+ beats random (zero) | Fid− beats random (zero) | Fid+ beats random (delete) | Rank agreement | Top overlap |
|---|---|---|---|---|---|---|
| ours: atom mask, 1000 epochs | 0.06 | 0.84 | 0.59 | 0.37 | 0.95 | 0.86 |
| atom mask, 200 epochs | 0.06 | 0.80 | 0.53 | 0.40 | 0.90 | 0.70 |
| atom mask, 100 epochs (PyG default) | 0.08 | 0.78 | 0.49 | 0.44 | 0.79 | 0.60 |
| atom + bond mask, 1000 epochs | 0.59 | 0.61 | 0.44 | 0.66 | 0.81 | 0.59 |
| atom + bond mask, 200 epochs | 0.73 | 0.52 | 0.32 | 0.75 | 0.72 | 0.45 |
| feature mask, 1000 epochs | 0.62 | 0.83 | 0.62 | 0.40 | 0.94 | 0.80 |

Our setting is the most stable, keeps the model's prediction best and is best or tied on zero-masking fidelity
(feature masks are close). Fewer epochs give less stable, less faithful explanations. Bond masks change the prediction
a lot and are unstable, yet score better under delete masking because removing bonds resembles deleting atoms: the
fidelity verdict depends on how atoms are removed, so both maskings are reported throughout.
