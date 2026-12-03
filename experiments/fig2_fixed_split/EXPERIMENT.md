# Fig. 2 fixed-split TCI and PM2.5 prediction

Fig. 2 uses one fit per model and task on the fixed train, validation and test city assignments in `data/processed_v2/manifest/splits/legacy_compatible_seed42.json`. Each checkpoint is selected by validation loss. The TCI panels cover 183 labeled city-years in 47 test cities (2017–2020). The PM2.5 panels cover 265 in 62 test cities (2015–2019). The separate five-fold protocols used by other experiments repartition the development cities and train one head per fold. [Four-task ablation](../eump_no_bh_bf/EXPERIMENT.md)

| Model | Inputs and fixed-split training |
| --- | --- |
| EUMP (`eump`) | A 128-unit regression head on pooled embeddings from the frozen MAE v3 encoder. TCI uses batch size 128 and learning rate 0.001. PM2.5 uses 64 and 0.0001. |
| Supervised NN (`supervised_nn`) | The pretrained Swin-L encoder and prediction head train jointly on the downstream task. |
| Hand (`hand`) | An MLP trained on processed city-level summary features standardized using the training split. |

## Train or evaluate

Run from the repository root with the dependencies in `requirements.txt`. Training and checkpoint replay use the `data/processed_v2/` store, including its Zarr scenes, manifests, preprocessing statistics and fixed split. The Swin models use the `model/swin_L/` initialization. Producing EUMP embeddings also requires `model/eump_full_mae_v3/pretrain/eump_reconstruction_best_checkpoint.pt`. [Model and task settings](config.yaml)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export EUMP_TORCH_SHARING_STRATEGY=file_system
python experiments/fig2_fixed_split/run.py train --model eump --task traffic
python experiments/fig2_fixed_split/run.py evaluate --model eump --task traffic
```

Use `--model eump|supervised_nn|hand` and `--task traffic|pm25` for the six combinations. Both actions write `outputs/<model>/<task>/test_predictions.csv` with the city ID, year, observation and prediction. The `evaluate` action loads weights from the configured path under `model/fig2_fixed_split/<model>/<task>/`. The checkpoint index lists the selected epochs, paths and SHA-256 hashes for the released fits. [Checkpoint index](checkpoints.csv)

## Rebuild the metrics and figure

The summary checks that all three models have the same city-years and observations within each task. It weights each city-year equally for R², RMSE and MAE. RMSE and MAE are in TCI units or µg/m³ for PM2.5. The figure renderer reads the supplied `main_figs_v2/fig2/fig2_data.npz` archive.

```bash
python experiments/fig2_fixed_split/summarize.py
python main_figs_v2/fig2/fig2_v1.py
```

To refresh the TCI and PM2.5 panels from checkpoints before plotting, run `python main_figs_v2/fig2/collect_data.py --refresh-fixed`. The tabular results are in `outputs/test_metrics.csv` and the figure is in `main_figs_v2/fig2/fig2.png`.
