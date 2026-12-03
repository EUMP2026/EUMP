# Scene Data Contract

This document defines the in-memory scene contract and its persisted
backing-store contract for `urban_embedding_v2`.

## Core Principle

The store retains each full scene. The dataset chooses a crop for a given
city, year and epoch at read time. The pipeline controls crop size and the
probability of using a center crop.

## Runtime Structure

### `SceneRecord`

The long-lived in-memory object is a full-scene record:

- `scene_id`
- `time_id`
- `inputs.static_raster`
- `inputs.dynamic_raster`
- `inputs.scalar`
- `inputs.city_mask`
- `targets.reconstruct_raster`
- `targets.aux_raster`
- `targets.aux_scalar`
- `targets.prediction_raster`
- `targets.prediction_scalar`
- `targets.crop_scalar_specs`
- `meta`

All raster arrays use `[C, H, W]`.
All scalar arrays use `[D]`.

Typed interfaces live in:

- [`urban_embedding/data/contracts.py`](../../urban_embedding/data/contracts.py)
- [`urban_embedding/data/crop.py`](../../urban_embedding/data/crop.py)

### `CropSample`

The training-time sample is generated from a full scene plus a runtime crop
box:

- `CropBox(top, left, height, width)`, with derived `bottom` and `right`
  properties; serialized crop metadata uses `(top, left, bottom, right)`
- cropped raster inputs and targets
- unchanged scalar inputs
- copied scene metadata plus crop metadata

Crop helpers live in:

- [`urban_embedding/data/crop.py`](../../urban_embedding/data/crop.py)

### `ProcessedModelBatch`

The processed training batch exposes model inputs, targets, and masks:

- `raster_inputs`
- `raster_valid_mask`
- `scalar_inputs`
- `scalar_valid_mask`
- `city_mask`
- `raster_targets` and `scalar_targets`, dictionaries of `TensorBlock` values
  containing `data`, `valid_mask`, and `names`
- `meta`

`batch.city_mask` provides the separate weighting/masking field. MAE v3
also appends the mask to `raster_inputs` through
`pipeline.include_city_mask_as_input: true`. The scalar MLP and AEF MLP
profiles set that flag to `false`.

Batch helpers live in:

- [`urban_embedding/data/processed/batch.py`](../../urban_embedding/data/processed/batch.py)
- [`urban_embedding/data/processed/dataset.py`](../../urban_embedding/data/processed/dataset.py)
- [`urban_embedding/data/processed/pipeline_spec.py`](../../urban_embedding/data/processed/pipeline_spec.py)

## Persisted Backing Store

The current persisted backing store is `data/processed_v2/`, using local
directory `Zarr v2`.

Layout:

```text
data/processed_v2/
  manifest/
    schema.json
    scenes.jsonl
    scene_years.jsonl
    splits/
      legacy_compatible_seed42.json
    stats/
      normalization_v1.json
      preprocessing_v1.json
  scenes/
    <scene_id>/
      static.zarr/
      years/
        <year>.zarr/
```

Each scene has:

- one `static.zarr`
- zero or more yearly stores at `years/<year>.zarr`

### Per-source storage

Raster sources:

```text
/<source>/data        [C, H, W]
/<source>/valid_mask  [C, H, W]
```

Scalar sources:

```text
/<source>/data        [D]
/<source>/valid_mask  [D]
```

Store facts:

- persisted rasters are aligned to the `BH8_250m` scene grid
- normalized training values are not stored
- source roles such as input or target are not stored
- each manifest row lists the sources present in that scene or scene-year

Stats facts:

- `normalization_v1.json` is a raw-value stats artifact over values that pass
  `valid_mask`, finite checks, and the source schema `nodata` rule
- `preprocessing_v1.json` is the current preprocessing manifest used for
  source-driven normalization, categorical expansion, and inverse restore
- full-data `preprocessing_v1.json` must be generated after the split manifest
  and records `stats_scope` for train-split, configured-year-range fitting;
  loaders reject stale all-data preprocessing stats when a split manifest is
  configured
- `preprocessing_v1.json` stores `zero_excluded_stats` for `log_zscore` and
  `zscore` sources; these stats use the same prepared value space as `stats`
  but exclude restored physical zero values
- `preprocessing_v1.json` can additionally store `city_crop_stats` when
  city-crop sampling is explicitly enabled
- true physical zeros, including `POP=0`, `BH=0`, `BF=0`, and `DEM=0`, are
  valid values and are retained
- extreme float nodata sentinels, especially `Electricity` around
  `-3.402823E+38`, must be excluded before statistics or preprocessing

### Chunking

Raster chunks use a maximum target of `(1, 256, 256)`.
Scalar sources use one full-length chunk.

The final chunk on a spatial axis may be smaller than `256`; zarr does not pad
scene dimensions to a multiple of the chunk size.

## Task Configuration Boundary

The persisted store is task-agnostic.

Task-specific meaning lives outside the store:

- input sources
- optional input sources
- target source
- auxiliary targets
- prediction targets
- normalization policy
- crop policy
- whether a reader chooses to perform any explicit padding

These choices belong to the reading layer and task config, not to
`schema.json`, zarr attrs, or manifest rows.

Current task-config loader:

- [`urban_embedding/data/processed/task_config.py`](../../urban_embedding/data/processed/task_config.py)

Current processed training pipeline config:

- [`urban_embedding/data/processed/pipeline_spec.py`](../../urban_embedding/data/processed/pipeline_spec.py)
- [`configs/pipeline/eump_full/mae_v3/pretrain.yaml`](../../configs/pipeline/eump_full/mae_v3/pretrain.yaml)
- [`configs/pipeline/eump_full/mae_v3/lst.yaml`](../../configs/pipeline/eump_full/mae_v3/lst.yaml)
- [`configs/pipeline/eump_full/scalar_mlp/lst.yaml`](../../configs/pipeline/eump_full/scalar_mlp/lst.yaml)

The schema module describes `Area` (from `city_mask`) and `pop_sum`
(from `POP` and `city_mask`). The store contains their component rasters.
`ProcessedSceneStoreReader.validate_task_config` rejects both derived names.
Crop-level scalar targets use `targets.crop_scalar` with a persisted source.

## Mask Semantics

Keep these masks separate:

- `valid_mask`
  whether a raster or scalar value is present and should participate
- `city_mask`
  semantic or weighting information that identifies the city region within a
  scene or crop

These should not be merged into one mask because they serve different roles in
the training pipeline.

## Availability Semantics

The reader checks `present_sources` for the scene and year. The exporter's
`missing_sources` list covers expected sources only. For example, `GAIA`
falls outside its canonical range in 2019, so a 2019 row omits it from both
lists. A present source can still have an all-false `valid_mask`.

- Missing required inputs and targets exclude a scene-year from the dataset.
  Loading an incompatible scene-year directly raises an error.
- A missing `pipeline.inputs.optional_sources` entry produces a zero-filled
  input block with an all-false mask. The reader records its name in
  `SceneRecord.meta["optional_missing_input_sources"]`.
- A missing optional reconstruction target produces a NaN target with an
  all-false mask in the model batch and contributes no loss.

## Crop Semantics

The MAE v3 pipelines use 256 × 256 crops. After preprocessing the full
scene, the dataset crops its rasters and evaluates the configured crop-scalar
aggregations. The definition of a crop-level target can specify the city mask,
validity requirements and whether to aggregate in physical units.

## Code References

- `urban_embedding/data/contracts.py`
- `urban_embedding/data/crop.py`
- `urban_embedding/data/processed/reader.py`
- `urban_embedding/data/processed/exporter.py`
- `urban_embedding/data/processed/validation.py`
