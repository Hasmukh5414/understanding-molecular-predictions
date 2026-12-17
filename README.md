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
                          (configs/baseline.json)           where it predicts well / fails ✔
                                      │                             │
                                      ▼                             ▼
                          tuning: 30 settings per model     GNNExplainer: atom, feature and
                          × 6 runs = 1,260 runs             bond masks, 5 seeds; atom direction ✔
                          (configs/tuning.json)                     │
                                      │                             ▼
                                      ▼                     fidelity+ / fidelity− vs random,
                          choose on validation only,        two maskings, robust fidelity;
                          test checked once                 stability; settings check     ✔
                          (results/tuning/)                         │
                                      │                             ▼
                                      ▼                     examples by a fixed rule,
                          error dashboard (page 1)          accuracy vs quality, figures  ✔
                                                                    │
                                                                    ▼
                                                            dashboard: Explanations page   ✔
```

| Stage | What was done | Where |
|---|---|---|
| 1. Data and splits | ESOL CSV unchanged; random and Bemis–Murcko scaffold 80/10/10 splits, seeds 0–2, frozen as files | `data/`, `esol/splits.py` |
| 2. Models | GCN, GraphSAGE, GAT, GATv2, GINE, AttentiveFP and our own D-MPNN on the same 45 atom + 14 bond features | `esol/models/`, `esol/features.py` |
| 3. Baseline | Every model once with plain default settings (42 runs) | `configs/baseline.json`, `results/baseline/` |
| 4. Tuning | 30 random settings per model, each trained on 3 random + 3 scaffold splits (1,260 runs, about 28 CPU hours) | `configs/tuning.json`, `results/tuning/` |
| 5. Selection and test | Best setting per model by mean validation RMSE; test partitions scored once afterwards | `results/tuning/summary.csv`, `test_check.csv` |
| 6. Error dashboard | Where and why the selected models make large errors | `views/model_errors.py`, `dashboard/` |
| 7. Shared model | The model every group uses for Task 2, kept exactly as supplied and checked to reproduce its results | `shared_model/` |
| 8. Shared model performance | Where it predicts well and fails (test set, by solubility, size, similarity, functional group); our 7 models retrained on the same split for context | `explain/performance.py`, `explain/our_models.py`, `results/shared_model/` |
| 9. Explanations | GNNExplainer on every molecule of the shared split, 5 seeds: atom masks (main), per-feature masks and bond masks; direction of each atom's effect | `explain/gnnexplainer.py`, `explain/atom_effects.py`, `configs/gnnexplainer*.json`, `results/gnnexplainer*/` |
| 10. Fidelity | Fidelity+ and Fidelity− over 10–90 % of atoms, two masking operations, 50 random atom sets, robust fidelity | `explain/fidelity.py`, `results/gnnexplainer/fidelity*.csv` |
| 11. Stability and settings | Second criterion: agreement of the 5 seeds (vs chance) and sparsity; the same scores under 5 other GNNExplainer settings | `explain/stability.py`, `explain/settings_check.py`, `results/gnnexplainer/stability.csv`, `settings_check.csv` |
| 12. Patterns and examples | Scores by the Task 1 characteristics; strong and weak examples chosen by a fixed rule; accuracy vs explanation quality; report figures | `explain/patterns.py`, `explain/examples.py`, `explain/figures.py`, `results/gnnexplainer/characteristics.csv`, `examples.csv`, `figures/task2/` |
| 13. Dashboard | Explanations page next to the Task 1 page: explanation scores across molecules and beside prediction errors, down to one molecule's atoms | `views/explanations.py`, `dashboard/explanation_*.py` |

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
within 1e-6. Its weights stay fixed; Task 2 explains this model rather than our own. Retrained on the same split, our
best Task 1 models reach a lower test RMSE (AttentiveFP 0.81, D-MPNN 0.85), and most of the shared model's large errors
are large for our models too. GNNExplainer's explanations are necessary for the prediction (removing them changes it
far more than removing random atoms in 97 % of test molecules), less often sufficient, stable across seeds, and about
equally good for accurate and wrong predictions; see [Task 2 in detail](#task-2-in-detail).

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
| `configs/` | One plan file per experiment: Task 1 `baseline`, `tuning`; Task 2 `gnnexplainer`, `gnnexplainer_features`, `gnnexplainer_bonds` |
| `results/<experiment>/` | Task 1: leaderboards, test check and dashboard data (tracked) |
| `runs/` | Task 1: raw training runs and model weights (not tracked) |
| `app.py`, `views/`, `dashboard/` | Dashboard: `app.py` lists the two pages (`views/model_errors.py`, `views/explanations.py`); `data.py` / `explanation_data.py` load results, `charts.py` / `explanation_charts.py` draw the figures, `molecule.py` draws structures |
| `shared_model/` | Task 2: the shared model, code, checkpoint and reference results exactly as supplied |
| `explain/` | Task 2: loads the shared model (`shared.py`), its performance (`performance.py`, `our_models.py`), runs GNNExplainer (`gnnexplainer.py`), atom directions (`atom_effects.py`), fidelity (`fidelity.py`), stability (`stability.py`), settings check (`settings_check.py`), patterns by characteristic (`patterns.py`), examples (`examples.py`) and report figures (`figures.py`) |
| `results/shared_model/` | Task 2: shared-model errors with molecular characteristics; our models on the shared split |
| `results/gnnexplainer*/` | Task 2: explanations (atom, feature, bond masks), directions, fidelity, stability, settings check, examples |
| `figures/task2/` | Task 2: report figures (`python -m explain.figures`) |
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

Task 2 asks how well the assigned explainer, **GNNExplainer**, reflects the shared model's behaviour across
molecules. Everything below uses the shared checkpoint with fixed weights and the shared split. The **113 test
molecules are the evaluation set**: the course asks for scores "across test molecules" on one shared evaluation split,
and the supplied package fixes the split but no other list. Validation molecules confirm the test results; training
molecules are a reference only.

| Course requirement | Where it is answered |
|---|---|
| Shared model, fixed weights, method settings recorded | [Shared model performance](#shared-model-performance-python--m-explainperformance), [GNNExplainer](#gnnexplainer-python--m-explaingnnexplainer-configsgnnexplainerjson), `results/*/manifest.json` |
| Feature scores per atom, how they become an atom score, bond masks | [Feature and bond masks](#feature-and-bond-masks) |
| Preserve signs where meaningful | [Direction of atom effects](#direction-of-atom-effects-python--m-explainatom_effects-gnnexplainer) |
| Fidelity+ / Fidelity− with masking, fraction, random comparison | [Fidelity](#fidelity-python--m-explainfidelity-gnnexplainer) |
| Second criterion: why, how, limitations | [Stability and sparsity](#stability-and-sparsity-python--m-explainstability-gnnexplainer), [Settings check](#settings-check-python--m-explainsettings_check-gnnexplainer---molecules-100) |
| How scores vary across molecules (Task 1 characteristics) | [Scores across molecular characteristics](#scores-across-molecular-characteristics-python--m-explainpatterns-gnnexplainer) |
| Examples with stronger and weaker scores, accurate and inaccurate | [Examples](#examples-with-stronger-and-weaker-scores-python--m-explainexamples-gnnexplainer) |
| Explanation quality vs prediction accuracy | [Accuracy and explanation quality](#accuracy-and-explanation-quality) |
| Limitations of the measures | [Limitations](#limitations) |

All figures: `python -m explain.figures` writes `figures/task2/`.

### Shared model performance (`python -m explain.performance`)

Where the shared model predicts well and where it fails, investigated as in Task 1 but without changing the model.
Our 7 tuned Task 1 models, retrained on exactly the shared split (`python -m explain.our_models`, 3 seeds each), give
context: they differ from the shared model only in the model.

| Test set (113 molecules) | RMSE | MAE | R² |
|---|---|---|---|
| shared model | 0.934 | 0.698 | 0.81 |
| our AttentiveFP / D-MPNN / GINE (mean over 3 seeds) | 0.807 / 0.846 / 0.867 | 0.627 / 0.654 / 0.676 | 0.86 / 0.84 / 0.83 |
| our 7 models averaged | 0.813 | 0.638 | 0.85 |

![Shared model performance](figures/task2/performance.png)

- Accuracy groups (used throughout Task 2): 54 test molecules accurate (|error| ≤ 0.5), 34 moderate, 25 wrong
  (> 1.0). The measurement noise of ESOL is about 0.6 log S.
- Extremes are pulled towards the mean: very insoluble molecules are predicted too soluble (lowest quartile of
  measured log S: bias +0.43, MAE 0.88), soluble ones too insoluble (error vs measured: r = −0.30).
- With the Task 1 characteristics and grouping (quartiles, see
  [Scores across molecular characteristics](#scores-across-molecular-characteristics-python--m-explainpatterns-gnnexplainer)):
  errors grow for molecules unlike the training set (least similar quartile MAE 0.90, most similar 0.49) and for large
  molecules (22–42 heavy atoms MAE 0.91, 4–16 atoms 0.52), as they did for our own models in Task 1.
- The errors are mostly shared with our models: signed errors correlate at r = 0.86 with our ensemble, and 12 of the
  25 wrong test molecules are also wrong for at least 5 of our 7 models. The largest misses (Kepone, a cage with 10
  chlorines, −3.4; Etomidate +2.7; Etofenprox +2.7) are hard molecules rather than quirks of this one model.

Outputs in `results/shared_model/`: `molecules.csv` (prediction, error, accuracy group, Task 1 characteristics and
functional groups, similarity to the closest training molecule, our models' predictions), `metrics.csv` and
`our_models_test.csv`.

### GNNExplainer (`python -m explain.gnnexplainer configs/gnnexplainer.json`)

GNNExplainer learns a mask between 0 and 1. The atom features are multiplied by the mask and the mask is optimised so
that the masked molecule keeps the model's prediction (squared error, the regression form) while as little as possible
stays switched on (size and entropy penalties). The final mask value is the importance. It has no sign: it says how much
the model needs an atom, not whether the atom raises or lowers log S.

| Setting | Value | Why |
|---|---|---|
| Explanation type | `model` (explain the model's prediction, not the measured value) | The task asks how explanations reflect the model's behaviour; also meaningful for wrong predictions |
| Main mask | one value per atom (`node_mask_type="object"`), no bond mask | One clear score per atom; the most stable variant in the settings check. Feature and bond masks are run as well (below) |
| Optimisation | 1000 epochs, Adam lr 0.01, PyG default penalties (size 1.0 mean, entropy 0.1) | 100–200 epochs gave less stable, less faithful explanations |
| Seeds | 0–4 for every molecule | GNNExplainer starts from random mask values; repeated runs measure stability |
| Molecules | all 1,128 of the shared split | Test is the evaluation set, validation a check, training a reference |

Outputs in `results/gnnexplainer/`: `molecules.csv`, `explanations.csv` (per molecule and seed: prediction with the
soft mask applied and its change), `atom_importance.csv` (per molecule, seed and atom) and `manifest.json` (plan with
the fidelity protocol, checkpoint fingerprint, versions). Row numbers follow the shared model (`row_index` from 0;
`record_id = row_index + 1`).

### Feature and bond masks

The 11 atom features are 9 element flags (C, N, O, F, P, S, Cl, Br, I), the number of attached hydrogens and the formal
charge. Two extra runs over all molecules with 5 seeds (same epochs and penalties):

- `configs/gnnexplainer_features.json`: one mask value per atom feature (`node_mask_type="attributes"`), written to
  `results/gnnexplainer_features/feature_importance.csv`, grouped per atom into **element** (the mask of the atom's own
  element flag), **hydrogens** and **charge**. A mask on a feature whose value is 0 cannot change the input and is
  left empty. **Atom score = mean mask over the atom's non-zero features.**
- `configs/gnnexplainer_bonds.json`: atom mask plus one mask value per bond (`edge_mask_type="object"`, PyG default
  bond penalties), written to `results/gnnexplainer_bonds/bond_importance.csv` (mean of the two directions). A bond
  mask scales the messages sent along a bond; it explains connections, not the bond-type feature.

![Feature and bond masks](figures/task2/features_bonds.png)

Test set:

- Both variants keep the prediction at least as well as the atom mask (median change 0.036 and 0.032 log S, vs 0.068).
- **Element or hydrogens?** For atoms that carry hydrogens, the hydrogen-count mask exceeds the element mask in 61 %
  of atoms. For N–H it is mostly the hydrogens (83 %), for O–H mostly the oxygen (68 %). The few charged atoms (8)
  have near-zero charge masks.
- The feature-based atom score ranks atoms like the main atom mask (median Spearman 0.77 per molecule); the element
  flag alone agrees less (0.47), so part of an atom's importance is its hydrogens.
- **Bond masks are not selective**: 84 % of bonds get a mask above 0.5; aromatic bonds are kept most (median 0.88),
  then double and single bonds. Bond importance does not follow the importance of the two atoms it joins (median
  Spearman −0.23), and adding a bond mask reshuffles the atom mask (Spearman 0.14 with the atom-only mask): the two
  masks share the work, so one cannot be read without the other.

![Atom mask vs bond mask](figures/task2/atom_vs_bond_mask.png)

### Direction of atom effects (`python -m explain.atom_effects gnnexplainer`)

GNNExplainer's importance has no sign. The direction is measured separately on the model: each atom is masked on its
own and `contribution = prediction − prediction without the atom` is recorded (positive: the atom makes the molecule
look more soluble). This is single-atom occlusion, a property of the model rather than of GNNExplainer; it is attached
to the explanation as `signed_importance = importance × sign(zero contribution)` in `atom_effects.csv` and drives the
blue/red atom colours in the figures.

Test molecules with informative explanations (top atoms = top 30 %):

| Atom type | Atoms | Mean importance | Share that are top atoms | Raises predicted log S (zero / delete) |
|---|---|---|---|---|
| O with H (hydroxyl, acids) | 74 | 0.65 | 77 % | 100 % / 100 % |
| O without H (ethers, carbonyls) | 196 | 0.41 | 68 % | 100 % / 73 % |
| N with H | 59 | 0.14 | 31 % | 97 % / 31 % |
| N without H | 102 | 0.15 | 25 % | 84 % / 36 % |
| Cl | 66 | 0.42 | 32 % | 0 % / 0 % |
| C | 1578 | 0.26 | 24 % | 21 % / 11 % |

The model's directions match basic chemistry: oxygen, above all in hydroxyl groups, raises the predicted solubility;
chlorine and carbon lower it. GNNExplainer ranks atoms by how strongly they move the prediction when switched off
(per-molecule Spearman of importance with |zero contribution|: median +0.38, positive in 88 % of molecules), not by
the deletion effect (median −0.27). The important atoms are mixed (55 % raise, 45 % lower the prediction), so the
unsigned importance map alone cannot say which way an atom acts. Zero and delete directions agree for 81 % of atoms;
nitrogen is the main exception, because deletion also shrinks the molecule.

### Fidelity (`python -m explain.fidelity gnnexplainer`)

The explanation of a molecule is its most important atoms (mean importance over the 5 seeds). For each share of atoms
from 10 % to 90 %:

- **Fidelity+** = |prediction − prediction without the selected atoms| (higher: the atoms are **necessary**)
- **Fidelity−** = |prediction − prediction with only the selected atoms| (lower: the atoms are **sufficient**)

Both are absolute changes in predicted log S (0 to ∞), the regression form of the fidelity definitions. Each is
compared with 50 random atom sets of the same size; `plus_beats_random` / `minus_beats_random` give the share of random
sets the explanation beats (0.5 = random level), and the curve average summarises a molecule without depending on one
size.

| Choice | Setting |
|---|---|
| Removing an atom | two variants: `zero` (all 11 features set to 0, what GNNExplainer's mask does) and `delete` (atom and bonds removed) |
| Baseline meaning | `zero` leaves a "blank atom": no element flag, no hydrogens, no charge, but its bonds stay and still pass messages. No real molecule contains such an atom, so the model is asked about an input it never saw (the out-of-distribution problem of masking, Miró-Nicolau 2024; Zheng et al. 2024). `delete` gives a real molecule, but a smaller one, possibly in pieces, and size alone moves the prediction (sum pooling). Neither is a neutral baseline, which is why both are reported |
| Explanation sizes | 10 %, 20 %, …, 90 % of the atoms (at least 1); single-number summaries are curve averages, the value at 30 % is kept as well |
| Random comparison | 50 random atom sets of the same size per molecule and size (fixed random seeds) |
| Robust fidelity | Zheng et al. (ICLR 2024): each explanation atom removed with probability 0.1, or each other atom with probability 0.1; 50 samples. Removes only a few atoms at a time, so the inputs stay closer to real molecules |
| Flat explanations | importance range < 0.05: top atoms are arbitrary, flagged `flat_explanation` (1 test, 1 validation, 61 training molecules) |

| Test molecules (112 informative) | zero masking | delete masking |
|---|---|---|
| Fidelity+ beats random (necessity, median share of random sets beaten) | **97 %** of molecules (0.91) | 23 % (0.30) |
| Fidelity− beats random (sufficiency) | 61 % (0.60) | 32 % (0.27) |
| Robust Fidelity+ better than random | 93 % | 29 % |
| Robust Fidelity− better than random | **81 %** | 26 % |
| Validation check: Fidelity+ / Fidelity− beat random | 86 % / 58 % | 25 % / 29 % |

![Fidelity curves](figures/task2/fidelity_curves.png)
![Fidelity scores per molecule](figures/task2/fidelity_scores.png)

- With atoms switched off (the operation GNNExplainer itself uses), the explanation is clearly **necessary**: removing
  it changes the prediction far more than removing random atoms, at every size.
- **Sufficiency is weaker**: keeping only the top atoms preserves the prediction better than random in 61 % of
  molecules, and the advantage vanishes above 60 % of the atoms. The robust version, which blanks out far fewer atoms,
  is better than random in 81 % of molecules, so much of the weak sufficiency comes from the unrealistic inputs of
  heavy masking rather than from the explanation.
- Necessity and sufficiency are unrelated per molecule (Spearman 0.01, 112 informative test molecules): they are two different properties.
- With atoms deleted the explanation does worse than random: deleting any atom makes the molecule smaller, which the
  model reads as more soluble, and GNNExplainer's choices (more O and N than random) partly cancel that size effect.
  GNNExplainer finds the atoms whose chemical identity the model uses, not the size effect.

Outputs: `fidelity.csv` (one row per molecule, masking and size), `fidelity_summary.csv` (one row per molecule and
masking: curve averages, value at 30 %, flags, accuracy group) and `fidelity_by_seed.csv` (each seed's explanation).

### Stability and sparsity (`python -m explain.stability gnnexplainer`)

**Second criterion: repeated-run stability.** It suits GNNExplainer because the method starts from random mask values
and optimises them, so different seeds can give different explanations (unlike deterministic gradient methods). The 5
seeds are compared pair by pair: `rank_agreement` is the mean Spearman correlation of the atom importances (1 = same
order); `top_overlap` is the mean Jaccard overlap of the top 30 % of atoms, next to `random_top_overlap`, the exact
chance level for random atom sets; `fid_plus_sd` shows whether the Fidelity+ score itself changes with the seed.
Sparsity of the mean explanation: `needed_share` (atoms with importance above 0.5) and `top_mass_share` (share of the
importance in the top 30 %).

![Stability](figures/task2/stability.png)

Test molecules with informative explanations: median rank agreement 0.96 and top-atom overlap 0.84 (chance 0.19); only
1 molecule falls below 0.5. The least stable molecules have many equivalent atoms (ring systems such as
1,7-phenanthroline), where GNNExplainer can pick any of several symmetric atoms. Stable explanations are also more
necessary (rank agreement vs Fidelity+ beating random: Spearman +0.34); stability does not depend on prediction
accuracy (−0.07). About 1 atom in 10 has importance above 0.5 (median).

Limitations: stability shows that the result is reproducible, not that it is right; a method can be stably wrong.
It is measured for one setting (the settings check covers others), and symmetric atoms lower it without the
explanation being worse.

### Settings check (`python -m explain.settings_check gnnexplainer --molecules 100`)

Checks that the conclusions do not hinge on our GNNExplainer settings (the course's "sensitivity to choices").
100 held-out molecules (random sample, seed 0) are explained again with 5 seeds under each variant and scored exactly
like the main run. "Mask keeps prediction" applies the learned soft masks exactly as GNNExplainer does (feature masks
per feature, bond masks on the messages).

| Variant | Mask keeps prediction (median change) | Fid+ beats random (zero) | Fid− beats random (zero) | Fid+ beats random (delete) | Rank agreement | Top overlap |
|---|---|---|---|---|---|---|
| ours: atom mask, 1000 epochs | 0.06 | 0.84 | 0.59 | 0.37 | **0.95** | **0.86** |
| atom mask, 200 epochs | 0.06 | 0.80 | 0.53 | 0.40 | 0.90 | 0.70 |
| atom mask, 100 epochs (PyG default) | 0.08 | 0.78 | 0.49 | 0.44 | 0.79 | 0.60 |
| atom + bond mask, 1000 epochs | 0.03 | 0.61 | 0.44 | 0.66 | 0.81 | 0.59 |
| atom + bond mask, 200 epochs | 0.25 | 0.52 | 0.32 | 0.75 | 0.72 | 0.45 |
| feature mask, 1000 epochs | 0.03 | 0.83 | 0.62 | 0.40 | 0.94 | 0.80 |

All 1000-epoch variants keep the model's prediction closely. Our atom mask is the most stable and best or tied on
zero-masking fidelity; feature masks are close behind. Fewer epochs give less stable, less faithful explanations.
With a bond mask the atom ranking becomes less faithful under zero masking and less stable, yet scores better under
delete masking: removing bonds resembles deleting atoms, so the fidelity verdict depends on how atoms are removed and
both maskings are reported throughout.

### Scores across molecular characteristics (`python -m explain.patterns gnnexplainer`)

Task 2 builds on Task 1: the explanation scores are grouped by exactly the characteristics and groups of the Task 1
dashboard (`dashboard/data.py`: similarity to training, functional groups, halogens, logP, polar surface area, H-bond
donors, aromatic proportion, molecular weight, heavy atoms, rings, rotatable bonds; quartiles or counts), plus
measured log S. `results/gnnexplainer/characteristics.csv` holds, per characteristic and group of test molecules, the
error (RMSE, MAE, bias, share wrong) next to the median explanation scores, and per characteristic the Spearman
correlation of each score with it.

![Errors and scores by characteristic](figures/task2/characteristics.png)

- **Polarity decides explanation quality, size does not.** Explanations are more necessary and more stable for polar
  molecules (polar surface area: necessity +0.40, seed agreement +0.45; H-bond donors +0.20 / +0.31) and weaker for
  lipophilic ones (logP: quality −0.35, seed agreement −0.40). Molecules with 3 or more H-bond donors reach a median
  quality of 0.91. Size hardly matters (heavy atoms: quality −0.14).
- **Familiarity drives the error, not the explanation.** Molecules unlike the training set have the largest errors
  (similarity vs |error|: −0.20) but equally good explanations (quality +0.01): GNNExplainer describes what the model
  does just as faithfully when the model is extrapolating.
- **Weak groups**: esters and ketones/aldehydes have low sufficiency (median 0.36 and 0.34, quality ≈ 0.5); the
  carbonyl oxygen is important, but the rest of the molecule still carries much of the prediction.
- **Delete masking runs the other way** (logP +0.42, polar surface area −0.44): under deletion, explanations of
  lipophilic molecules look better and those of polar molecules worse. Which molecules count as "well explained"
  depends on the masking choice.

### Examples with stronger and weaker scores (`python -m explain.examples gnnexplainer`)

Each test molecule gets **necessity** (Fidelity+ beats random), **sufficiency** (Fidelity− beats random) and
**quality**, their harmonic mean (the characterization-score idea of GraphFramEx, Amara et al. 2022: high only when
both are high). The examples are chosen by a fixed rule, not by eye: the 2 highest- and 2 lowest-quality molecules
among accurate and among wrong predictions, plus the least stable explanation, the largest zero-vs-delete
disagreement and the flat explanation. All scores are in `results/gnnexplainer/examples.csv`.

![Selected examples](figures/task2/examples.png)

| Example | Molecule | Error | Necessity | Sufficiency | What it shows |
|---|---|---|---|---|---|
| strong, accurate | P,P'-DDE | −0.13 | 0.98 | 0.99 | Chlorines and rings, all pushing log S down; the model's insolubility is fully carried by them |
| strong, accurate | Inosine | +0.23 | 0.97 | 0.93 | Hydroxyl oxygens and ring nitrogens raise log S; the explanation is chemically sensible |
| strong, wrong | Raffinose | +1.44 | 0.99 | 0.98 | A faithful explanation of a wrong prediction: 11 hydroxyl groups drive the model to "very soluble" (predicted +1.03, measured −0.41) |
| strong, wrong | Etomidate | +2.68 | 0.97 | 0.84 | The imidazole nitrogens and ester oxygens push the prediction up; the phenyl ring barely counts, which explains why it is predicted far too soluble |
| weak, accurate | Fluvalinate, Methyldymron | ≈ −0.2 / −0.5 | 0.76 / 0.68 | 0.19 / 0.17 | Large, mostly carbon molecules: many atoms matter a little, no small set keeps the prediction |
| weak, wrong | Rotenone, Etofenprox | −1.78 / +2.65 | 0.98 / 0.86 | 0.17 / 0.16 | Same pattern on wrong predictions: necessary atoms exist, but no small set is sufficient |
| least stable | 1,7-phenanthroline | −0.31 | 0.97 | 0.60 | Symmetric rings: seeds pick different equivalent atoms (rank agreement 0.49) |
| zero vs delete disagree | Tubercidin | +0.29 | 0.94 | 0.96 | Excellent under zero masking, poor under deletion (quality 0.95 vs 0.09) |
| flat | Thiophene | +0.05 | 0.51 | 0.37 | 5 atoms, all equally (un)important: no explanation to evaluate |

Pattern: weak scores are almost always weak **sufficiency** on large, carbon-rich, poorly soluble molecules, where the
prediction is spread over many atoms; strong scores come with a few dominant heteroatoms or halogens.

### Accuracy and explanation quality

![Accuracy vs explanation quality](figures/task2/accuracy_vs_quality.png)

Explanation quality hardly differs between accurate and wrong predictions (test, zero masking, medians):

| Accuracy group | Molecules | Necessity | Sufficiency | Quality | Seed agreement |
|---|---|---|---|---|---|
| accurate (≤ 0.5) | 53 | 0.92 | 0.60 | 0.70 | 0.96 |
| moderate | 34 | 0.91 | 0.64 | 0.69 | 0.95 |
| wrong (> 1.0) | 25 | 0.89 | 0.54 | 0.62 | 0.95 |

Spearman of quality with |error|: −0.06. Wrong predictions have slightly lower sufficiency, but the spread within
each group is much larger than the difference. This is expected for `explanation_type="model"`: the explanation
describes what the model does, and a faithful explanation of a wrong prediction (Raffinose, Etomidate) shows *why*
the model is wrong rather than being a worse explanation.

### Dashboard: Explanations page

The dashboard has two pages (`python -m streamlit run app.py`): **Model errors (Task 1)** and **Explanations
(Task 2)**; it opens on the Explanations page. The Explanations page reads only the CSV files in `results/` (no PyTorch), like page 1. Unlike page 1 it
starts with the **test** molecules: for the shared model the 113 test molecules are the agreed evaluation set, and
the model's weights are fixed, so nothing is chosen on them. Validation confirms the results; training molecules are a
reference.

The sidebar picks the molecules (test, validation, training) and the score shown in every chart: quality (harmonic
mean of necessity and sufficiency), necessity, sufficiency or seed agreement. The atom removal used by fidelity
(zeroed or deleted) is under *Advanced*.

The page is built around one linked view, with the details in tabs:

| Part | What it shows | Interaction |
|---|---|---|
| Header | *Necessity above random* and *Sufficiency above random* (share of molecules whose highlighted atoms are needed or enough), median *seed agreement*, and the shared model's RMSE (as in Task 1; MAE in its tooltip) | Recomputed for the active filter; *Clear filter* removes it |
| Score vs prediction error | Every molecule's explanation score against its prediction error, with accurate, moderate and wrong predictions marked | Click a dot to show the molecule next to it; box or lasso filters the whole page; jump to an example chosen by the fixed rule |
| Selected molecule | Measured, predicted, error and the three scores with their rank; the structure coloured by direction, atom mask, feature masks (atom score = mean over the atom's non-zero features, with the rank agreement to the atom mask) or bond masks; the top atoms. Starts on the best explained "strong, accurate" example, so it is never empty | Switch the colouring |
| Tab: selected molecule in detail | Its own Fidelity+ / Fidelity− curves against the 50 random sets; the spread of the 5 seeds, element-vs-hydrogens feature masks or the bond table (following the colouring); our 7 Task 1 models retrained on the same split | |
| Tab: which molecules are explained well? | The score across the Task 1 characteristics (the 4 strongest by Spearman correlation, all on request), functional groups as bars, and one characteristic molecule by molecule | Click a line for its detail; click a bar to filter the page; click a dot to show that molecule |
| Tab: how faithful overall? | Mean fidelity curves vs random atoms, necessity against sufficiency, median scores per accuracy group, and the settings check (atom vs feature vs bond masks, fewer epochs) | Click a dot to show that molecule; box or lasso filters |
| Tab: all molecules | Every molecule (or the filtered ones), lowest score first | Select a row to show it at the top |

The selected molecule is kept in the URL (`?x_molecule=<row_index>`), so a view can be shared.

### Limitations

- **Masking creates unrealistic inputs.** Zero masking leaves "blank atoms"; deletion shrinks the molecule, which this
  sum-pooling model reads as higher solubility. The two give opposite verdicts, so no single fidelity number is
  "the" faithfulness; robust fidelity reduces the problem but does not remove it.
- **Fidelity is relative to random atoms** and depends on the explanation size; curve averages over 10–90 % avoid
  picking one size, and raw changes grow with molecule size (hence the relative scores).
- **No sign.** GNNExplainer's mask says how much an atom is needed, not in which direction; the direction comes from a
  separate occlusion step on the model.
- **Seed dependence and symmetry.** Explanations are stable overall, but symmetric atoms can swap between seeds.
- **Joint masks.** Atom and bond masks share the work when used together, so neither is a complete explanation alone.
- **Model, not chemistry.** All attributions describe the shared model's behaviour; they do not establish chemical
  causes, and the model itself has test RMSE 0.93.
