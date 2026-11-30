# Understanding Molecular Predictions — error dashboard

An interactive Streamlit dashboard that shows where graph neural networks predict ESOL water solubility well and where they make larger errors. It reads trained-model results exported by the sibling `esol-gnn` repository and never trains anything itself.

## Run locally

From this folder, with Python 3.12:

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app looks for a data bundle in `../esol-gnn/results/<experiment>/dashboard/`, preferring `final`, then `tuning`, then `baseline`. Create one in `esol-gnn` with `python -m esol.export <experiment>`, or point to any bundle folder with the `ESOL_DASHBOARD_DATA` environment variable.

## Layout: from the big picture to one molecule

Each block has a plain heading; where a pattern is clear, a bold line under it states the current finding (for example "Error rises most with heavy atoms") and updates with the selection.

| Block | What it shows | Interaction |
|---|---|---|
| Model comparison | RMSE or MAE of every model on random and scaffold splits (mean ± sd over 3 seeds), the ESOL equation as reference, and the selected model's settings and best epochs. With one seed chosen: that run's training and validation curves per split | Switch RMSE/MAE; click a model to investigate it |
| Overall accuracy | RMSE, MAE and share within ±0.5 log S of the selected model, compared with the ESOL equation; largest and smallest error | Recomputed for the active group; the buttons select that molecule |
| Predicted vs measured solubility, error across the solubility range | How close predictions are, whether they are pulled toward the middle, and where the ESOL equation is wrong too | Click a point to select a molecule; box/lasso-select points to make them the group |
| Error by molecular characteristics | RMSE per group (low → high values) for ten characteristics, functional groups as sorted bars, and a detail chart for one characteristic | Click a panel for its detail; click a functional-group bar or box-select points to make a group |
| Individual molecules | Every prediction, largest error first; structure, measured and predicted values, the same molecule in other runs, and the closest training molecule | Select a row |

All blocks share three selections: the model, one prediction and one group of predictions. The sidebar picks which molecules are judged (validation by default; training as reference; test once it is scored), the split type and, under *Run details*, the seed. Split type and seed default to **All**, which pools the matching runs into the overall picture; choosing one narrows every block, the model comparison included. With both split types shown, trend lines are drawn per split (random solid, scaffold dashed), so the split effect is visible in every error chart. The residual plot shades the typical measurement noise (about 0.6 log S).

## Data bundle

| File | Contents |
|---|---|
| `molecules.csv` | One row per molecule: name, SMILES, measured log S, ESOL equation, characteristics |
| `runs.csv` | RMSE and MAE per model, split type, seed and partition |
| `predictions.csv` | Prediction, error and similarity to the closest training molecule, per model, split type, seed and molecule |
| `history.csv` | Training and validation RMSE per epoch, per model, split type and seed |
| `manifest.json` | Source experiment and each model's chosen settings |
