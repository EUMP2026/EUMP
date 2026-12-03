# Codebase Layout

The shared training code selects a runtime from two configuration fields.
`pipeline.kind` describes the inputs and targets, and `model.kind` identifies
the architecture. The [runtime registry](../../urban_embedding/training/eump/registry.py)
maps this pair to the trainer and, for downstream tasks, the evaluator.

## Package Structure

```text
urban_embedding/
  cli/                  # user-facing entry points called from main/ and script/
  core/                 # paths, logging, reproducibility
  data/
    processed/          # scene-store reader, manifests, batch schema, pipeline_spec
  models/
    backbones/swinv2_masked.py
    eump/
      swin/{reconstruction,downstream,heads}.py
      swin_unet/reconstruction.py
      convnext_unet/{encoder,reconstruction}.py
      contrastive/{moco_model,projection}.py
      city_scalar_mlp/model.py
  training/
    runner.py / evaluation.py / loops.py / checkpointing.py
    eump/
      registry.py
      swin_reconstruction/trainer.py
      swin_downstream/{trainer,evaluator}.py
      swin_contrastive/{trainer,loss}.py
      city_scalar_mlp/{trainer,evaluator,features,cache}.py
```

## Entry Points

- `main/train_eump.py` — Hydra training entry, delegates to `urban_embedding.cli.train_eump`
- `main/evaluate_eump.py` — Hydra evaluation entry, delegates to `urban_embedding.cli.evaluate_eump`
- `script/training/run_eump_full_train.sh` — expands a suite and mode into training, cache-building or city-scalar CV jobs
- `script/training/run_eump_full_eval.sh` — evaluates downstream checkpoints on one GPU by default

Paper-specific runs live under `experiments/`. Fig. 2 fixed-split prediction
has its own entry point for TCI and PM2.5. The building-input ablation reuses
the shared training code, and the yearly analysis pairs predictions from its
full and ablated checkpoints. The joint planning transfer evaluation consumes
an existing plan. Each experiment documents its inputs and outputs.
[Fig. 2 fixed split](../../experiments/fig2_fixed_split/EXPERIMENT.md) ·
[Embedding analysis](../../experiments/embedding_analysis/EXPERIMENT.md) ·
[BH/BF ablation](../../experiments/eump_no_bh_bf/EXPERIMENT.md) ·
[Yearly prediction errors](../../experiments/yearly_prediction_errors/EXPERIMENT.md) ·
[Joint planning transfer](../../experiments/joint_planning_transfer/EXPERIMENT.md)

## Runtime Registry

| `pipeline.kind` | `model.kind` | Runtime |
| --- | --- | --- |
| `eump_reconstruction` | `swin_reconstruction` | Swin MAE pretrain |
| `eump_reconstruction` | `swin_unet_reconstruction` | Swin encoder + UNet decoder |
| `eump_reconstruction` | `convnext_unet_reconstruction` | ConvNeXt encoder + UNet decoder |
| `eump_contrastive` | `swin_moco` | Swin MoCo contrastive pretrain |
| `eump_downstream` | `swin_downstream_light` | Downstream head with a frozen or jointly trained Swin or ConvNeXt encoder |
| `eump_city_scalar_downstream` | `city_scalar_mlp` | City-level scalar MLP baseline |

`eump_scalar_mlp_downstream` is a compatibility alias for `eump_city_scalar_downstream`.

## Hydra Config Layout

```text
configs/
  train.yaml / evaluate.yaml
  data/eump_full/
    server_v2.yaml          # full processed scene store (server)
    raw_sample.yaml         # optional sample scene store
  eval/eump/downstream.yaml # checkpoint, split, crop and metric-scale settings
  run/eump_full/            # pm25_cv.yaml and traffic_cv.yaml for the CV driver
  launch/eump_full/
    mae_v3.yaml             # current baseline — maps modes to pipeline list
    mae_v3_one_stage.yaml   # supervised Swin encoder and head trained jointly
    scalar_mlp.yaml
    aef_mlp.yaml
    architecture_v1.yaml
    contrastive_v2.yaml
  pipeline/eump_full/
    _shared/                # shared profile and target building blocks
    mae_v3/                 # pretrain, lst, precip, pm25, traffic
    mae_v3_one_stage/       # lst, precip, pm25, traffic
    scalar_mlp/             # city-level features and task-specific targets
    aef_mlp/                # lst, precip, pm25, traffic
    architecture_v1/        # swin_unet, convnext_unet
    contrastive_v2/         # pretrain, lst, precip
    convnext_one_stage/     # lst, traffic pipelines
  model/eump/
    swin/{reconstruction,downstream_light,swin_moco,swin_unet_reconstruction}.yaml
    convnext/convnext_unet_reconstruction.yaml
    city_scalar_mlp.yaml
```

The shell wrappers accept `launch=` and a mode. The resolver expands the
selected training or evaluation mode to an ordered list of jobs. Each job
that calls a Hydra entry point passes its runnable `pipeline=` configuration.
The city-scalar CV driver fits and evaluates pooled-embedding heads separately.
[Configuration and commands](../config/eump_config_usage.md)
