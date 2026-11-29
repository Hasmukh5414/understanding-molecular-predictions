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
| Model comparison | Which model predicts best, on random and scaffold splits? | Click a model to investigate it |
| Headline numbers | How good is the selected model, compared with the ESOL equation? | Recomputed for the active group |
| Parity plot and error vs measured log S | How close are predictions, are they pulled toward the middle, and where is the ESOL equation wrong too? | Click a point to select a molecule; box/lasso-select points to make them the group |
| Which kinds of molecules are hard | Overview of all characteristics (error in the easiest vs hardest group), grouped into familiarity, composition, polarity and size, plus a detail chart for one | Click an overview row for its detail; click a functional-group bar or box-select points to make a group |
| Individual molecules | What do the best and worst predictions look like? | Select a row; the detail shows the structure and the closest training molecule |

All blocks share three selections: the model, one prediction and one group of predictions. The sidebar picks which molecules are judged (validation or test by default), the split type and, under *Run details*, the seed. Split type and seed default to **All**, which pools the matching runs into the overall picture; choosing one narrows every block, the model comparison included. Each chart has one reference line (overall RMSE); the residual plot shades the typical measurement noise (about 0.6 log S).

## Data bundle

| File | Contents |
|---|---|
| `molecules.csv` | One row per molecule: name, SMILES, measured log S, ESOL equation, characteristics |
| `runs.csv` | RMSE and MAE per model, split type, seed and partition |
| `predictions.csv` | Prediction, error and similarity to the closest training molecule, per model, split type, seed and molecule |
| `manifest.json` | Source experiment and each model's chosen settings |
