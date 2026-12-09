# EUMP: From Features to Futures

Official code for the paper **"From Features to Futures: Embedding Cities for Predictive Modeling and Scenario Planning"**.

## Abstract

Developing sustainable, livable cities in the context of climate change and complex urban dynamics is increasingly dependent on accurate urban modeling and agile, data-informed planning. Inspired by large pre-trained AI models, we propose a shift toward embedding-based urban modeling and planning (EUMP) that learns low-dimensional representations from large-scale unlabeled geospatial data, and embeds heterogeneous urban processes within a unified latent space. Across 1,076 cities worldwide, the learned embeddings captured more urban predictive information and transferred more effectively than handcrafted predictors and general-purpose Earth embeddings. Relative to handcrafted predictors, EUMP improved R² by 0.06–0.45 in predicting land surface temperature (LST), precipitation, traffic congestion and PM2.5 concentration. More importantly, EUMP integrates urban representation learning with spatially explicit scenario planning.  For the 292 planning cities, scenarios combining a mean urban Normalized Difference Vegetation Index (NDVI) increase of 0.08 with population redistribution towards peri-urban areas are predicted to achieve a mean reduction of 0.89 K in LST and 13.4% in traffic congestion. A community-in-the-loop extension positions EUMP as an AI-assisted decision-support tool for fine-grained urban planning and management.

## Requirements

- Python 3.12, PyTorch 2.6, CUDA 12.4
- Install dependencies: `pip install -r requirements.txt`
- For a containerized environment, follow the [Docker launch command](docs/README.md#environment).

## Data

The commands below use `data=eump_full/server_v2`, which resolves the
processed scene store to `data/processed_v2/`. See
[`docs/data/data_description.md`](docs/data/data_description.md) for the
store layout, source descriptions, and raw-data processing pipeline
(`script/data/run_eump_full_data_processing.sh`). Reference store metadata
— including `schema.json`, the fixed city split (`splits/legacy_compatible_seed42.json`),
and train-split preprocessing statistics (`stats/preprocessing_v1.json`) —
is provided under [`docs/data/manifest/`](docs/data/manifest/).

## Training, Evaluation, and Planning

In this repository, `mae_v3` is the configuration name for the **EUMP** framework
described in the paper, used as `launch=eump_full/mae_v3` in the commands below.

The workflow has three stages: **EUMP pretraining → downstream adaptation →
scenario planning**. First, EUMP learns urban representations through masked
input reconstruction and auxiliary supervision. Next, the validation-best
encoder is frozen while task-specific prediction heads are trained for LST,
precipitation, PM2.5, and traffic. Finally, planning freezes the encoder and
prediction heads and backpropagates the LST and traffic objectives to update
NDVI and population inputs, producing model-predicted intervention responses.

Run the following commands from the repository root. Training and evaluation
use `script/training/run_eump_full_train.sh` and
`script/training/run_eump_full_eval.sh`, with a launch suite and a task mode.
Adjust `GPU` and `NPROC` to the available hardware.

```bash
# 1. EUMP pretraining
GPU=0,1,2,3,4,5,6,7 NPROC=8 LOG_PROGRESS_BAR=0 \
  bash script/training/run_eump_full_train.sh pretrain \
    launch=eump_full/mae_v3 data=eump_full/server_v2

# 2. Downstream head training (LST; use precip for precipitation)
GPU=0,1,2,3,4,5,6,7 NPROC=8 LOG_PROGRESS_BAR=0 \
  bash script/training/run_eump_full_train.sh lst \
    launch=eump_full/mae_v3 data=eump_full/server_v2

# Fixed-split TCI and PM2.5 downstream head training
GPU=0,1,2,3,4,5,6,7 NPROC=8 LOG_PROGRESS_BAR=0 \
  bash script/training/run_eump_full_train.sh traffic-fixed \
    launch=eump_full/mae_v3 data=eump_full/server_v2
GPU=0,1,2,3,4,5,6,7 NPROC=8 LOG_PROGRESS_BAR=0 \
  bash script/training/run_eump_full_train.sh pm25-fixed \
    launch=eump_full/mae_v3 data=eump_full/server_v2

# Five-fold city-scalar experiments.
bash script/training/run_eump_full_train.sh pm25 \
  launch=eump_full/mae_v3 data=eump_full/server_v2
bash script/training/run_eump_full_train.sh traffic \
  launch=eump_full/mae_v3 data=eump_full/server_v2

# Evaluation
EVAL_GPU=0 EVAL_NPROC=1 EVAL_MASTER_PORT=29501 LOG_PROGRESS_BAR=0 \
  bash script/training/run_eump_full_eval.sh lst \
    launch=eump_full/mae_v3 data=eump_full/server_v2 \
    evaluation.checkpoint_source=best_model

# 3. Five-city joint LST/traffic and NDVI-only cooling scenarios
python experiments/planning_exp/run.py \
  --mode both --gradient-mode joint \
  --cities 782,339,216,475,261 \
  --output-dir experiments/planning_exp/outputs/fig4_both \
  data=eump_full/server_v2
```

Planning loads the base Swin-L model from `model/swin_L/` and three trained
checkpoints from `model/eump_full_mae_v3/`: the validation-best EUMP encoder,
the validation-best LST model, and the configured Traffic prediction head
checkpoint. The pretraining, LST and Traffic commands above generate those
checkpoints. Planning also
requires the processed scenes, preprocessing statistics and split metadata.
The planning command writes `planning_data.pkl` directly to the
specified output directory for Fig. 4 and physical-result summaries. These
outputs describe changes predicted by the frozen models.

See [`docs/config/eump_config_usage.md`](docs/config/eump_config_usage.md) for
all launch suites and modes, and the
[planning experiment document](experiments/planning_exp/EXPERIMENT.md) for
checkpoint paths, 292-city planning commands, per-city summary results,
optimization settings, and output definitions.

## Reproduce the main figures

From the repository root, each renderer reads the figure data stored in its own directory. Fig. 2 uses archived predictions, Figs. 3 and 5 use summary tables and map data, and Fig. 4 uses the five-city planning package.

```bash
python main_figs_v2/fig2/fig2_v1.py
python main_figs_v2/fig3/fig3.py
python main_figs_v2/fig4/fig4.py
python main_figs_v2/fig5/fig5.py
```

To regenerate `main_figs_v2/fig2/fig2_data.npz` from downstream checkpoints, run `python main_figs_v2/fig2/collect_data.py`. To regenerate the Fig. 3 held-out correlation, bootstrap, and urban-typology clustering tables from pooled embeddings (exported on demand from the pretrained EUMP encoder), follow the [embedding analysis experiment](experiments/embedding_analysis/EXPERIMENT.md). For assembling Fig. 4 from fresh planning outputs, see the [Fig. 4 data and rendering instructions](main_figs_v2/fig4/README.md).

## Experiments

| Experiment | Description |
| --- | --- |
| [`experiments/embedding_analysis/`](experiments/embedding_analysis/EXPERIMENT.md) | On-demand pooled embedding export, held-out correlation bootstraps, and urban-environment/urban-form typology clustering (Fig. 3, Supplementary Table 5, Supplementary Fig. 16) |
| [`experiments/eump_no_bh_bf/`](experiments/eump_no_bh_bf/EXPERIMENT.md) | Removal of building height and building fraction from EUMP inputs and pretraining supervision, evaluated on four downstream tasks |
| [`experiments/yearly_prediction_errors/`](experiments/yearly_prediction_errors/EXPERIMENT.md) | Year-by-year city-level LST and precipitation errors with and without building height and building fraction |
| [`experiments/joint_planning_transfer/`](experiments/joint_planning_transfer/EXPERIMENT.md) | Predicted LST and TCI responses to the same joint NDVI and population intervention across 292 cities and three models per task |
| [`experiments/eump_ablation_suite/`](experiments/eump_ablation_suite/EXPERIMENT.md) | Input channel and masking ablations |
| [`experiments/eump_architecture_ablation/`](experiments/eump_architecture_ablation/EXPERIMENT.md) | Swin/ConvNeXt UNet reconstruction and MoCo pretraining comparisons |
| [`experiments/eump_aef_compare/`](experiments/eump_aef_compare/EXPERIMENT.md) | EUMP, one-stage Swin, AEF, and scalar baselines on four prediction tasks |
| [`experiments/eump_channel_drop/`](experiments/eump_channel_drop/EXPERIMENT.md) | Robustness to missing input channels with channel-drop-augmented downstream heads |
| [`experiments/eump_domain_transfer/`](experiments/eump_domain_transfer/EXPERIMENT.md) | Transfer across city classes with global and source-domain MAE pretraining protocols |
| [`experiments/manipulate_exp/`](experiments/manipulate_exp/README.md) | Fixed NDVI interventions evaluated with EUMP, Swin, and scratch ConvNeXt LST models |
| [`experiments/planning_exp/`](experiments/planning_exp/EXPERIMENT.md) | Gradient-based scenario planning via backpropagation through the embedding space |

## Citation

```bibtex
@misc{eump,
  title = {From Features to Futures: Embedding Cities for Predictive Modeling and Scenario Planning}
}
```

## License

Code is released under the [MIT License](LICENSE).
