# EUMP Config Usage

## Config Layers

Run these commands from the repository root with the EUMP environment active.
The training examples select different scopes. The evaluation example loads
the selected LST model.

```bash
bash script/training/run_eump_full_train.sh all   launch=eump_full/mae_v3 data=eump_full/server_v2
bash script/training/run_eump_full_train.sh lst   launch=eump_full/mae_v3 data=eump_full/server_v2
bash script/training/run_eump_full_train.sh pm25  launch=eump_full/mae_v3 data=eump_full/server_v2
EVAL_GPU=0 EVAL_NPROC=1 EVAL_MASTER_PORT=29501 LOG_PROGRESS_BAR=0 \
  bash script/training/run_eump_full_eval.sh lst launch=eump_full/mae_v3 \
    data=eump_full/server_v2 evaluation.checkpoint_source=best_model
```

| Configuration | Purpose | Examples |
| --- | --- | --- |
| `data` | processed scene store, split manifest, preprocessing stats | `eump_full/server_v2`, `eump_full/raw_sample` |
| `launch` | maps a mode to a list of runnable jobs | `eump_full/mae_v3`, `eump_full/scalar_mlp` |
| `pipeline` | the actual Hydra-composed runnable config for a single task | `eump_full/mae_v3/pretrain`, `eump_full/mae_v3/lst` |
| `model` | model architecture and hyperparameters | `eump/swin/reconstruction`, `eump/city_scalar_mlp` |
| `eval` | evaluation options and checkpoint loading | `eump/downstream` |
| `configs/run/` | configuration files read by the standalone CV driver | `eump_full/traffic_cv.yaml`, `eump_full/pm25_cv.yaml` |

The training and evaluation launchers default to `eump_full/mae_v3`.
The default data configuration is `eump_full/server_v2`, whose scene-store
root is `data/processed_v2/`. Its schema, scene/year manifests, Zarr arrays,
fixed split and training-split preprocessing statistics are required for
raster-based runs. [Data preparation and inputs](../data/data_description.md#preparation-and-fixed-splits)

Swin model construction also reads the local Hugging Face-format backbone
directory `model/${experiment.pretrain_model}/`, which is `model/swin_L/` for
the main MAE v3 suite. This directory must contain `config.json`; runs using
the standard pretrained initialization also need its backbone weights
(`pytorch_model.bin` or the corresponding supported safetensors file).
Frozen MAE v3 downstream runs load their selected EUMP encoder checkpoint separately. The
backbone files, trained checkpoints, and data store are external runtime
artifacts and are excluded from Git.

Available train/eval modes per launch suite:

| Launch suite | Train modes | Eval modes |
| --- | --- | --- |
| `eump_full/mae_v3` | `all`, `pretrain`, `lst`, `precip`, `pm25`, `pm25-fixed`, `traffic`, `traffic-fixed` | `all`, `lst`, `precip`, `pm25`, `traffic` |
| `eump_full/mae_v3_one_stage` | `all`, `lst`, `precip`, `pm25`, `traffic` | `all`, `lst`, `precip`, `pm25`, `traffic` |
| `eump_full/scalar_mlp` | `all`, `mlp-cache`, `mlp-lst`, `mlp-precip`, `mlp-pm25`, `mlp-pm25-city`, `mlp-traffic` | `all`, `mlp-lst`, `mlp-precip`, `mlp-pm25`, `mlp-pm25-city`, `mlp-traffic` |
| `eump_full/aef_mlp` | `all`, `aef-mlp-cache`, `aef-mlp-lst`, `aef-mlp-precip`, `aef-mlp-pm25`, `aef-mlp-pm25-city`, `aef-mlp-traffic` | `all`, `aef-mlp-lst`, `aef-mlp-precip`, `aef-mlp-pm25`, `aef-mlp-pm25-city`, `aef-mlp-traffic` |
| `eump_full/architecture_v1` | `all`, `swin-unet`, `convnext-unet`, `pretrain`, `lst`, `precip` | `all`, `swin-unet`, `convnext-unet`, `lst`, `precip` |
| `eump_full/contrastive_v2` | `all`, `pretrain`, `lst`, `precip` | `all`, `lst`, `precip` |

In the `mae_v3` suite, the training wrapper's `pm25` and `traffic` modes run
five-fold city-scalar CV. The CV driver evaluates each selected head on the common test
cities and writes fold metrics. Use `pm25-fixed` and `traffic-fixed` to train
single fixed-split `mae_v3/pm25` and `mae_v3/traffic` downstream models on the
original train/validation/test split (`model/eump_full_mae_v3/{pm25,traffic}/eump_downstream_model.pt`),
which match the evaluation wrapper's `pm25` and `traffic` modes (`main/evaluate_eump.py`).
For the baseline suites, `mae_v3_one_stage` (`pm25`, `traffic`) and `scalar_mlp`
(`mlp-pm25`, `mlp-traffic`) already train on the fixed split directly:

```bash
# Fixed-split TCI and PM2.5 training (EUMP MAE v3 frozen encoder)
GPU=0,1,2,3,4,5,6,7 NPROC=8 LOG_PROGRESS_BAR=0 \
  bash script/training/run_eump_full_train.sh traffic-fixed \
    launch=eump_full/mae_v3 data=eump_full/server_v2
GPU=0,1,2,3,4,5,6,7 NPROC=8 LOG_PROGRESS_BAR=0 \
  bash script/training/run_eump_full_train.sh pm25-fixed \
    launch=eump_full/mae_v3 data=eump_full/server_v2

# Fixed-split TCI and PM2.5 baselines (Supervised NN / Hand scalar MLP)
GPU=0,1,2,3,4,5,6,7 NPROC=8 LOG_PROGRESS_BAR=0 \
  bash script/training/run_eump_full_train.sh traffic \
    launch=eump_full/mae_v3_one_stage data=eump_full/server_v2
GPU=0,1,2,3,4,5,6,7 NPROC=8 LOG_PROGRESS_BAR=0 \
  bash script/training/run_eump_full_train.sh pm25 \
    launch=eump_full/mae_v3_one_stage data=eump_full/server_v2
bash script/training/run_eump_full_train.sh mlp-traffic \
  launch=eump_full/scalar_mlp data=eump_full/server_v2
bash script/training/run_eump_full_train.sh mlp-pm25 \
  launch=eump_full/scalar_mlp data=eump_full/server_v2
```

`mae_v3_one_stage` trains the supervised Swin encoder and prediction head
jointly (`downstream.encoder_source=swin_pretrained`,
`downstream.freeze_encoder=false`), starting from the standard Swin backbone
initialization without an EUMP MAE stage. The `*-pm25-city` modes are aliases
for their respective `*-pm25` jobs.

The shell wrappers read the launch file and choose the runnable jobs. With no
suite or mode argument, each wrapper runs the `all` mode of `eump_full/mae_v3`.
Use `pipeline=` with the underlying Hydra entry points, for example to inspect a
single runnable configuration without starting training.

```bash
python main/train_eump.py pipeline=eump_full/mae_v3/precip --cfg job --resolve
```

## Current Baseline: mae_v3

`eump_full/mae_v3` is the current Swin MAE baseline. Key properties:

- Swin-L backbone with MAE input reconstruction and auxiliary supervision.
- `pipeline.loss.aux_weight = 0.25`
- PM2.5 raster aux and crop-scalar aux are **disabled** as pretrain targets
  (`aux_raster_target_weights.PM25=0.0`, `aux_source_weights.PM25=0.0`).
- PM2.5 uses `pm25` (scalar `PM25_mean`, years 2015–2019).
- `precip` predicts a scalar crop-level precipitation target.

Pipeline configs under `mae_v3/` are self-contained and only inherit shared
profile/target building blocks from `configs/pipeline/eump_full/_shared`.

The [runtime registry](../architecture/codebase_layout.md#runtime-registry)
lists supported pipeline and model pairs.

## Downstream Targets

One prediction target per downstream config:

- **Raster**: `LST`
- **Scalar**: `Traffic` and `PM25_mean`. MAE v3 uses PM2.5 labels for 2015–2019.
- **Crop-scalar**: `precip` for the Swin pipeline, and `LST` and `precip` for the scalar MLP and AEF MLP baselines

MAE v3 pretraining objectives include the following targets.

- Scalar input reconstruction: `Ta`, `precip_bg`, `wind`
- Auxiliary rasters and crop summaries use `LC`, `LCZ`, `GAIA`, `road_density`,
  `Electricity` and `GDP`. The model also predicts crop summaries of the
  raster inputs and city mask. [Source-by-source targets](../data/raw_data_desc.md#persisted-sources)
- PM2.5 aux effective weight is 0 in `mae_v3`

Common loss and mask types:

| Name | Use |
| --- | --- |
| `mae`, `mse`, `huber` | continuous regression |
| `hurdle_mae`, `hurdle_mse`, `hurdle_huber` | zero-inflated continuous raster |
| `bce` | binary/share logits |
| `valid` | source valid mask only |
| `valid_and_masked` | source valid mask and MAE masked patches only |
| `valid_and_city` | source valid mask inside city mask |

## Optional Availability

Two kinds of optional — do not mix:

| Setting | Scope | Behavior when missing |
| --- | --- | --- |
| target `optional: true` | reconstruction aux target only | sample-year kept; target invalid/NaN; no loss contribution |
| `pipeline.inputs.optional_sources` | input source only | sample-year kept; channel zero-filled; valid mask all-false |

Ordinary downstream prediction targets remain required. Missing targets are
never silently filled.

## City-Scalar CV

For the default MAE v3 training launcher, the CV driver partitions the
original train and validation cities into five development folds. All five
heads are evaluated on the original test cities with valid labels. The
default Traffic embedding years are 2017–2020 and the PM2.5 years are
2015–2019.

```bash
bash script/experiments/run_current_traffic_cv.sh --data eump_full/server_v2
bash script/experiments/run_current_pm25_cv.sh --data eump_full/server_v2
```

CV output directories and table prefixes use lowercase `traffic_cv` and
`pm25_cv`. For the main MAE v3 launcher:

```text
log/<experiment.group>/traffic_cv_seed42/traffic_cv_results.jsonl
log/<experiment.group>/pm25_cv_seed42/pm25_cv_results.jsonl
model/<experiment.group>/traffic_cv/swin_embed_head_128_d05_fold<k>/swin_embedding_scalar_head.pt
model/<experiment.group>/pm25_cv/swin_embed_head_128_d05_fold<k>/swin_embedding_scalar_head.pt
```

Here `experiment.group` defaults to `eump_full_mae_v3`. The standalone scripts
above default to groups `eump_traffic_cv` and `eump_pm25_cv`, with log run names
`traffic_cv_mae_v3_seed42` and `pm25_cv_mae_v3_seed42`, respectively. Their
checkpoint subdirectories use the same lowercase names.

The driver writes fold manifests under
`<eump_root>/manifest/splits/{traffic,pm25}_cv_seed42/` and reuses
pooled encoder embeddings under `<eump_root>/manifest/cache/swin_embeddings/`.
The scalar MLP and AEF MLP suites use a separate cache for feature and target
arrays. The first default location is `<eump_root>/manifest/cache/city_scalar_mlp/`.
The Hand baseline builds features from the processed store. The AEF baseline
also needs `data/AEF/AEF_<year>.csv` for its configured feature years.

## Checkpoints And Outputs

Training artifacts:

```text
model/<experiment.group>/<experiment.name>/
log/<experiment.group>/<experiment.name>/<date>/<time>/
```

| File | Contents |
| --- | --- |
| `eump_reconstruction_best_checkpoint.pt` | validation-best MAE checkpoint; encoder selected by the main downstream and planning runs |
| `eump_reconstruction_model.pt` | final MAE model weights |
| `eump_downstream_model.pt` | validation-best downstream model, saved to the configured `save_file` |
| `eump_downstream_checkpoint.pt` | resumable downstream training state |

These filenames apply to the main MAE and downstream training path. The
domain-transfer experiment uses final checkpoints. The architecture comparison
has its own encoder selection. [Domain transfer](../../experiments/eump_domain_transfer/EXPERIMENT.md) ·
[Architecture comparison](../../experiments/eump_architecture_ablation/EXPERIMENT.md)

Evaluation metrics:

```text
model/<experiment.group>/<experiment.name>/evaluation/<split>_metrics.json
```

## Dry Run

```bash
DRY_RUN=1 GPU=0 NPROC=1 LOG_PROGRESS_BAR=0 \
  bash script/training/run_eump_full_train.sh all \
    launch=eump_full/mae_v3 data=eump_full/server_v2
```
