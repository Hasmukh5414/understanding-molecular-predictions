# Shared model (Task 2 starting point)

For Task 2 every group explains the same trained network, so that explanation and fidelity results can be compared
across groups. This folder holds that model exactly as it was handed out. The Python files, `requirements.txt` and
`reference/` are byte-identical to the supplied package; the original instructions are in `SUPPLIED_README.md`.
`data/delaney-processed.csv` is a link to `../data/raw/delaney-processed.csv`, the same file used in Task 1
(identical SHA-256).

**Do not retrain or change the weights.** All Task 2 work loads `reference/best_model.pt`.

## The model

| | |
|---|---|
| Architecture | `ResGatedGraphConvRegression` (`model.py`): 3 residual gated graph convolution layers, width 32, sum pooling, two linear layers, dropout 0.15; 11,361 parameters |
| Atom features (11) | One-hot element (C, N, O, F, P, S, Cl, Br, I), total hydrogen count, formal charge |
| Bond feature (1) | Bond type as a number: single 1, double 2, triple 3, aromatic 4; each bond in both directions |
| Split | One DeepChem scaffold split (seed 42), 902 / 113 / 113 molecules (`reference/split.json`) |
| Training | Adam, lr 1e-3, batch 128, 500 epochs; the kept checkpoint is epoch 450 (lowest validation RMSE) |
| Row numbers | `row_index` counts from 0. Task 1 files use `record_id`, which counts from 1 (`record_id = row_index + 1`) |

| RMSE (log S) | Train | Validation | Test |
|---|---|---|---|
| Shared model | 0.438 | 0.877 | 0.934 |
| ESOL equation, same molecules | 0.852 | 1.205 | 1.013 |

The shared model is weaker than the tuned Task 1 models (validation RMSE 0.88 here against 0.68 for AttentiveFP on
our scaffold splits; the splits differ, so this is only a rough comparison). That does not matter for Task 2, which
asks how well explanations reflect *this* model's behaviour, not how to improve it.

## Reproduce the supplied results

From this folder, with the project environment (`requirements-training.txt`; DeepChem is only needed to create a new
split, not to evaluate):

```
python train.py --checkpoint reference/best_model.pt --out evaluation
```

`evaluation/` is not tracked. `tests/test_shared_model.py` checks the same thing automatically: the checkpoint loads,
its feature schema and data fingerprint match, and every prediction agrees with `reference/predictions.csv`.
