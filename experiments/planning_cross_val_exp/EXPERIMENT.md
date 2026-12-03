# planning_cross_val_exp

This experiment evaluates fixed planning interventions with two
independently trained LST predictors:

- `one_stage_swin`: `eump_ablation_v2_one_stage_swin_l_unfrozen/lst`
- `convnext_one_stage_scratch`: `planning_cross_val_exp_convnext_one_stage_scratch/lst`

The ConvNeXt encoder and LST head are trained jointly from scratch.
Evaluation uses the validation-best checkpoint.

Both predictors receive the same planning maps. For each city the evaluator
computes mean predicted LST for the baseline (`00`), adjusted NDVI alone
(`10`), adjusted POP alone (`01`), and both adjustments (`11`). It averages
over city pixels with valid raster inputs and LST target. A negative
scenario-minus-baseline difference in kelvin indicates predicted cooling.
The interaction is `11 − 10 − 01 + 00`. Intervention summaries weight cities
equally. Baseline global-pixel accuracy pools valid pixels across these
scenes, including pixels outside the city masks.

The separate [gradient/uniform/hotspot greening experiment](../manipulate_exp/README.md)
evaluates fixed NDVI-only maps with EUMP, Swin, and scratch ConvNeXt. Its
scenario definitions, input maps, and paired city win rates are documented
there. The factorial columns here describe joint-planning contrasts.

## Dependencies

Use the repository's Python dependencies and the `data=eump_full/server_v2`
processed scene store, including preprocessing and split metadata. Swin model
construction also reads the pretrained backbone in `model/swin_L/`. Evaluation
requires both model directories listed above under `model/`, each containing
`eump_downstream_model.pt`, and a package containing the requested intervention.
The default package at
`experiments/planning_exp/outputs/joint_gradient_v2_292cities_traffic20pct/planning_data.pkl`
contains the joint intervention for all 292 cities. The cooling-only command
below reads a separate package for the same cities. See
[the planning experiment](../planning_exp/EXPERIMENT.md) for package details.
[The evaluation configuration](config/cross_model_eval_scratch.yaml)
specifies the model and planning-package paths and the output directory.
The training and evaluation entry points use these scratch configurations by
default.

## Reproduce

Inspect the commands without starting a job:

```bash
python experiments/planning_cross_val_exp/train.py \
  --config-name convnext_one_stage_lst_scratch.yaml --dry-run
python experiments/planning_cross_val_exp/run_cross_model_eval.py \
  --config experiments/planning_cross_val_exp/config/cross_model_eval_scratch.yaml \
  --dry-run
```

Train/evaluate the ConvNeXt LST model:

```bash
python experiments/planning_cross_val_exp/train.py \
  --config-name convnext_one_stage_lst_scratch.yaml --phase all \
  --nproc 4 --lst-gpus 0,1,2,3
```

This model uses `downstream.encoder_source=convnext_scratch` and
`experiment.scratch_backbone=true`; no reconstruction checkpoint is loaded.
Its model path is
`model/planning_cross_val_exp_convnext_one_stage_scratch/lst/`.

Evaluate Swin and scratch ConvNeXt on the v2 joint-gradient package:

```bash
python experiments/planning_cross_val_exp/run_cross_model_eval.py \
  --planning-variant joint \
  --config experiments/planning_cross_val_exp/config/cross_model_eval_scratch.yaml \
  --device cuda --num-workers 0
```

For the 292-city NDVI-only baseline, supply the `cooling_only` package from
the planning robustness sweep. Its NDVI maps were optimized with POP held at
baseline and a 1 K cooling target. In the joint experiment, input `10` uses
the NDVI maps from joint optimization and restores baseline POP at evaluation.

```bash
python experiments/planning_cross_val_exp/run_cross_model_eval.py \
  --planning-variant cooling_only \
  --planning-data experiments/planning_exp/outputs/cooling_only_robustness_sweep/base_lst1p00_lr1e-3_s1000/planning_data.pkl \
  --output-dir experiments/planning_cross_val_exp/outputs/cross_model_evaluation_lst_scratch/cooling_only \
  --device cuda --num-workers 0
```

The commands above write joint results to
`outputs/cross_model_evaluation_lst_scratch/` and cooling-only results to its
`cooling_only/` subdirectory. Each variant contains LST tables and
predictions for the two models:

- `cross_model_city_results.csv`: one row per model and city;
- `cross_model_comparison_summary.{csv,json}`: city-level aggregates;
- `one_stage_swin/` and `convnext_one_stage_scratch/`: model-specific CSV, pickle, and checkpoint
  metadata;
- `cross_model_comparison.png` and `cross_model_report.md`: LST-only visual and
  summary report.

The evaluator and the [NDVI-only comparison](../manipulate_exp/README.md) share
the LST loading and data helpers in `model_utils.py`. Intervention optimization
is implemented by [planning_exp](../planning_exp/EXPERIMENT.md).
