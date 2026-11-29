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

| Block | Question | Interaction |
|---|---|---|
| ① Model comparison | Which model predicts best, on random and scaffold splits? | Click a model to investigate it |
| ② Headline numbers | How good is the selected model, compared with the ESOL equation? | Recomputed for the active group |
| ③ Parity plot and solubility bands | How close are predictions, at which solubilities do errors grow, and where is the ESOL equation wrong too? | Click a point to select a molecule; click a band to focus on that group |
| ④ Error by characteristic | Which kinds of molecules are hard (similarity to training, functional groups, the four ESOL-equation terms, rings…)? | Pick a characteristic; click a bar to focus on that group |
| ⑤ Individual molecules | What do the best and worst predictions look like? | Select a row; the detail shows the structure and the closest training molecule |

All blocks share three selections: the model, one prediction and one molecule group. The sidebar picks which molecules are judged (validation or test by default), the split type and the seed. Split type and seed default to **All**, which pools the matching runs into the overall picture; choosing one narrows every block, the model comparison included. Bar charts show the overall RMSE and the typical measurement noise (about 0.6 log S) as reference lines, and the mean error direction under each bar.

## Data bundle

| File | Contents |
|---|---|
| `molecules.csv` | One row per molecule: name, SMILES, measured log S, ESOL equation, characteristics |
| `runs.csv` | RMSE and MAE per model, split type, seed and partition |
| `predictions.csv` | Prediction, error and similarity to the closest training molecule, per model, split type, seed and molecule |
| `manifest.json` | Source experiment and each model's chosen settings |
