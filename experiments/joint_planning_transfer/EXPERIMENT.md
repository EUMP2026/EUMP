# Joint LST and TCI planning transfer

The same 2020 joint NDVI and population intervention is evaluated in 292 cities with three predictors per outcome. The EUMP planning targets are 1 K of cooling and a 20% reduction in the traffic congestion index (TCI). Each city receives equal weight. LST change is planned minus baseline mean temperature (K) over city pixels with valid raster inputs and LST target. TCI change is `100 × (planned − baseline) / baseline` using each model's own baseline. Negative values indicate predicted cooling or reduced congestion. [Planning optimization](../planning_exp/EXPERIMENT.md) · [NDVI-only greening comparison](../manipulate_exp/README.md)

| Outcome | Predictors in figure order |
|---|---|
| LST | EUMP MAE-v3, one-stage supervised Swin-L, one-stage ConvNeXt trained from scratch |
| TCI | EUMP with the configured traffic prediction head checkpoint, Swin-UNet reconstruction encoder + Ridge (`Swin-Ridge`, α = 1,000), MAE-adapted SeCo ResNet-18 + Ridge (`SeCo-Ridge`, α = 100) |

## Rebuild the figure

Run all commands from the repository root with `d=experiments/joint_planning_transfer`. Rebuilding the figure requires NumPy, pandas, Matplotlib and `outputs/figure_city_data.csv`. Supply the archived CSV or run `evaluate.py` with its default output path. The CSV contains 1,752 paired predictions. Its `unit` column applies to the change. Baseline and planned TCI use native index units.

```bash
d=experiments/joint_planning_transfer
python "$d/analyze.py"
```

`outputs/figure_summary.csv` gives the mean, median, quartiles, whiskers and city decrease counts/rates for all six models. `outputs/joint_transfer_all_292.jpg` shows the interquartile boxes, medians (line), means (dot), whiskers extending to observations within 1.5 interquartile ranges, and mean plus city-decrease annotations. The reference rendering uses Matplotlib 3.10.1 and Liberation Sans.

## Replay the selected models

[config.json](config.json) records the exact pipelines and checkpoint paths. Supply the 292-city package at `experiments/planning_exp/outputs/joint_gradient_v2_292cities_traffic20pct/planning_data.pkl`, the `data/processed_v2/` Zarr store with its manifests, `model/swin_L/`, and the configured checkpoints. The three experiment-specific assets are `model/joint_planning_transfer/seco/{encoder.pt,Ridge.joblib}` and `model/joint_planning_transfer/swin_unet/Ridge.joblib`. The reference environment used Python 3.12, PyTorch 2.6.0, torchvision 0.21.0 and scikit-learn 1.6.1.

```bash
python "$d/evaluate.py" --output "$d/outputs/replay/figure_city_data.csv"
python "$d/analyze.py" --input "$d/outputs/replay/figure_city_data.csv" --output-dir "$d/outputs/replay"
```

To regenerate the plan with the planning weights, use `cities.csv` in its recorded order. Pass the resulting `planning_data.pkl` to `evaluate.py --planning-data`.

```bash
ids=$(python -c 'import csv,sys; print(",".join(r["city_id"] for r in csv.DictReader(open(sys.argv[1]))))' "$d/cities.csv")
python experiments/planning_exp/run.py --mode joint --gradient-mode joint --cities "$ids" \
  --year 2020 --traffic-delta 20% --no-city-npz --output-dir "$d/outputs/regenerated_plan" data=eump_full/server_v2
```

To train the scratch ConvNeXt one-stage LST predictor (`model/planning_cross_val_exp_convnext_one_stage_scratch/lst/eump_downstream_model.pt`), run:

```bash
python "$d/train_convnext_lst.py" --phase all --nproc 4 --lst-gpus 0,1,2,3
```

Pass `--dry-run` to inspect the training and evaluation commands without launching a job.

## Refit the TCI evaluators

The CPU fit uses `outputs/ridge_training_features.npz`, containing the two frozen embeddings and observed TCI for 774 training and 158 validation city-years from 2017–2020. Each Ridge head uses a training-only scaler and validation RMSE. The fitted heads and validation table go to `outputs/refit/`.

```bash
python "$d/fit_ridge.py"
```

To rebuild from rasters, initialize the frozen SeCo backbone from its pinned public weights. Train its 11-channel adapter with MAE-v3 reconstruction and auxiliary targets on 1,506 training and 161 validation city-years, selecting the best checkpoint on fixed validation masks. Extract embeddings using each encoder's native normalization, fit the two heads and replay the plan with the refitted models.

```bash
url=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["tci"]["SeCo + Ridge"]["source_revision"])' "$d/config.json")
mkdir -p model/joint_planning_transfer/seco
curl -fL "$url" -o "model/joint_planning_transfer/seco/${url##*/}"
python "$d/train_adapter.py"
python "$d/fit_ridge.py" --extract --seco-encoder "$d/outputs/refit/seco/encoder.pt" \
  --features "$d/outputs/refit/ridge_training_features.npz"
python "$d/evaluate.py" --trained-dir "$d/outputs/refit" --output "$d/outputs/refit/figure_city_data.csv"
```
