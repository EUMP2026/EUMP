# EUMP without building height or building fraction

This experiment removes building height (BH) and building fraction (BF) together. The Swin-L encoder is pretrained with both sources removed from the raster inputs, masked reconstruction losses and crop-level auxiliary targets. The retained encoder channels are water, DEM, NDVI, NL, POP, air temperature (Ta), background precipitation, wind and the city mask. Ta, background precipitation and wind are city-year scalars broadcast across the crop and used as scalar reconstruction targets during pretraining.

## Train and evaluate

Use the repository requirements, the pretrained Swin-L initialization in `model/swin_L/` and the processed scene store in `data/processed_v2/`, including its schema, scene/year manifests, preprocessing statistics and `manifest/splits/legacy_compatible_seed42.json`. Run from the repository root. The training configuration extends the shared MAE-v3 task recipes. The 200-epoch pretraining run uses seed 42, a 60% patch mask, a global minibatch of 128 and two accumulation steps on four GPUs. LST and precipitation train separate heads with the validation-best encoder frozen. Each TCI and PM2.5 fold fits a 128-unit head on pooled embeddings and selects its epoch by minimum validation MAE in processed units.

```bash
GPU=0,1,2,3 python experiments/eump_no_bh_bf/run.py all
python experiments/yearly_prediction_errors/evaluate.py
python experiments/eump_no_bh_bf/export_cv.py --task traffic
python experiments/eump_no_bh_bf/export_cv.py --task pm25
python experiments/eump_no_bh_bf/collect.py --annual experiments/yearly_prediction_errors/outputs/replay
```

Select a single stage with `run.py pretrain|lst|precip|traffic|pm25`; `--dry-run` prints its command. Ablated-model weights are under `model/eump_no_bh_bf/`, with the full-input reference under `model/eump_full_mae_v3/`. Each model group uses `pretrain/eump_reconstruction_best_checkpoint.pt`, `{lst,precip}/eump_downstream_model.pt`, and `{traffic,pm25}_cv/swin_embed_head_128_d05_fold{0..4}/swin_embedding_scalar_head.pt`. Replay uses each group's own encoder and heads. The CV exporter can reconstruct missing pooled embeddings from the encoder and the processed data. The [annual experiment](../yearly_prediction_errors/EXPERIMENT.md) provides the paired LST and precipitation inference commands and city-year prediction tables.

## Measures and outputs

LST and precipitation use the fixed test split of 162 cities from 2003 through 2020, one observation per city and year at a 256 × 256 center crop. LST averages predictions and observations over valid, finite pixels inside the city mask. Precipitation uses the physical city-mask crop mean as the scalar target. TCI (2017–2020) and PM2.5 (2015–2019) retain finite, valid city-year labels. Their five development folds use the same held-out test cities in both model groups. Label availability determines the reported coverage for each task.

`outputs/comparison.csv` reports R², RMSE and MAE in physical space for the full and ablated models, with deltas defined as ablated minus full. LST and precipitation pool city-years with equal weights. TCI and PM2.5 report arithmetic means of five fold scores and sample SDs over the five fitted heads. Their counts refer to unique held-out observations. `outputs/cv_fold_metrics.csv` contains the ten fold-level comparisons. The two task folders under `outputs/` contain paired city-year predictions, split assignments and the epoch and SHA-256 of every selected head. Rebuild both tables from the released prediction CSVs with `python experiments/eump_no_bh_bf/collect.py`. Render `outputs/ablation_r2.png` and `outputs/ablation_r2.pdf` from the four-task table with `python experiments/eump_no_bh_bf/plot.py`.
