# Yearly city-level LST and precipitation prediction errors

Compare full EUMP with EUMP trained without building height (BH) and building fraction (BF). Each model predicts the same 162 held-out cities in each year from 2003 through 2020 on the fixed `legacy_compatible_seed42.json` test split. Each city-year contributes one observation and one prediction per model. LST averages the predicted and observed rasters over the same valid, finite city-mask pixels in the 256 × 256 center crop, in kelvin. For precipitation, the observation is the mean of valid precipitation pixels weighted by the city mask in that crop, in mm. Each model predicts that mean directly as a scalar. The ablated model also excludes BH and BF from pretraining supervision. [Ablation protocol](../eump_no_bh_bf/EXPERIMENT.md)

## Rebuild the figures and tables

Place the released `outputs/` directory beside this document. Run from the repository root with NumPy, PyYAML and Matplotlib installed.

```bash
python experiments/yearly_prediction_errors/report.py
```

The inputs are `outputs/test_city_ids.json` and `outputs/{lst,precip}/city_year_predictions.csv`. Each CSV contains `year`, `city_id`, and unit-suffixed columns for the observation and each model's prediction. The full-model precipitation values are the released Fig. 2 predictions matched to city-year keys using the test loader. The other three series are keyed checkpoint predictions.

Each task directory receives `annual_comparison.csv`, `pooled_comparison.csv`, and a PNG/PDF figure. R² is `1 − SSE/SST`, with the target mean computed on the observations in the row. RMSE is the square root of the mean squared residual and MAE is the mean absolute residual. The annual rows weight the 162 cities equally. The pooled row weights all 2,916 city-years equally. `delta_*` is the value for EUMP without BH and BF minus the full EUMP value. Use `--task lst` or `--task precip` to rebuild one comparison.

## Evaluate the checkpoints

Use the repository's PyTorch environment, `model/swin_L/` initialization, and the `data=eump_full/server_v2` processed store with its Zarr scenes, schema, scene manifests, preprocessing statistics and fixed split. Each model group (`model/eump_full_mae_v3/` and `model/eump_no_bh_bf/`) supplies `pretrain/eump_reconstruction_best_checkpoint.pt`, `lst/eump_downstream_model.pt`, and `precip/eump_downstream_model.pt`. Both downstream weights are validation-best. `outputs/provenance.json` identifies the data manifests, weights and released prediction tables by SHA-256.

```bash
python experiments/yearly_prediction_errors/evaluate.py
python experiments/yearly_prediction_errors/report.py \
  --input-dir experiments/yearly_prediction_errors/outputs/replay
```

The evaluator pairs predictions by city and year, checks split coverage and matching observed values, and writes fresh predictions under `outputs/replay/`. The report reads this directory to render a checkpoint replay. CUDA replay can differ slightly from the released tables due to floating-point execution. The released full precipitation series and its reference replay differed by up to 0.00390625 mm per city-year.
