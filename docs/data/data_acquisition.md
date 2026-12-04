# Data Acquisition and Store Completion

## Scope

The processed scene store released with this repository includes **20 persisted
sources** spanning 2003–2020 across 1,076 global cities, structured as an
**ODbL 1.0 Collective Database**:

- **18 Public Domain / CC0 / EU Open Access / CC BY 4.0 layers**
  (`processed_v2_scenes_part{1..4}.tar`):
  - static raster: `BH`, `BF`, `water`, `LCZ`, `city_mask`
  - yearly raster: `NDVI`, `NL`, `POP`, `LC`, `GAIA`, `Electricity`, `GDP`, `LST`
  - yearly scalar: `Ta`, `precip_bg`, `wind`, `precip` (pre-aggregated `256×256`
    center-crop `city_mask`-weighted physical mean, in mm), `PM25_mean`
- **2 ODbL 1.0 layers** (`processed_v2_odbl_layers.tar`):
  - static raster: `DEM` (MERIT DEM, ODbL 1.0; Yamazaki et al., 2017)
  - yearly raster: `road_density` (Historical OpenStreetMap road networks via
    ohsome API v1, 2008–2020, ODbL 1.0; Raifer et al., 2019; © OpenStreetMap
    contributors)

Only **one** persisted source is excluded from the public archive because its
upstream terms do not permit redistribution:

- `Traffic` (yearly scalar, 2017–2020; TomTom Traffic Index)

The exclusion is limited to the persisted scalar arrays. `manifest/schema.json`
and `manifest/stats/preprocessing_v1.json` retain the definition and
train-split statistics for `Traffic`, so a completed store reproduces the
released normalization exactly once `Traffic` is merged back.

Because all 11 main inputs, all 6 auxiliary pretraining targets, and 3 of the 4
downstream targets (`LST`, `precip`, `PM25_mean`) are included in the Zenodo
archive, MAE-v3 pretraining, LST / precipitation / PM2.5 downstream training
and evaluation, and NDVI-only cooling scenario planning run out of the box
after archive extraction. Merging `Traffic` is required only for the Traffic
(TCI) downstream task and dual-target cooling + traffic scenario planning.

The published archive omits `manifest/cache/`. That directory holds regenerable
derived caches (scalar-MLP feature/target arrays and pooled Swin embeddings)
that the training and analysis entry points rebuild automatically on first use.

The published store contains scene-years 2003–2020, the modeling range used by
the released pipelines. Source canonical ranges outside this window are clipped
in the released store; `manifest/schema.json` retains the full source
definitions, and `manifest/stats/preprocessing_v1.json` records the same
2003–2020 statistics scope.

## Included ODbL 1.0 Layer Provenance

`DEM` and `road_density` are distributed in the separate archive
`processed_v2_odbl_layers.tar` under ODbL 1.0:

| Source | Dataset and upstream access | License | Citation |
| --- | --- | --- | --- |
| `DEM` | MERIT DEM (Multi-Error-Removed Improved-Terrain DEM), 3 arc-second, cropped to 1,076 urban scenes and resampled to the 250 m grid; upstream catalog `MERIT/DEM/v1_0_3` (https://developers.google.com/earth-engine/datasets/catalog/MERIT_DEM_v1_0_3) and https://hydro.iis.u-tokyo.ac.jp/~yamadai/MERIT_DEM/ | ODbL 1.0 (dual-licensed by provider as CC BY-NC 4.0 or ODbL 1.0; redistributed here as a city-cropped 250 m derivative under ODbL 1.0) | Yamazaki, D. et al. (2017). A high-accuracy map of global terrain elevations. *Geophysical Research Letters*, 44(11), 5844–5853. https://doi.org/10.1002/2017GL072874 |
| `road_density` | Historical OpenStreetMap road network extracted through the HeiGIT ohsome API v1 (https://api.ohsome.org/v1) and rasterized to the 250 m grid, 2008–2020 | ODbL 1.0; © OpenStreetMap contributors (attribution and ODbL notice required) | Raifer, M. et al. (2019). OSHDB: a framework for spatio-temporal analysis of OpenStreetMap history data. *Open Geospatial Data, Software and Standards*, 4, 3. https://doi.org/10.1186/s40965-019-0061-3 |

## Excluded Source Provenance

Obtain `Traffic` from its original provider under the applicable license:

| Source | Dataset and access | License | Citation |
| --- | --- | --- | --- |
| `Traffic` | TomTom Traffic Index, annual city-level "Congestion Level (%)"; https://www.tomtom.com/traffic-index/about/ | Proprietary, © TomTom International B.V.; non-commercial use with clear attribution only; no commercial use, compilation, or redistribution without written permission | TomTom. (2025). *About the TomTom Traffic Index*. https://www.tomtom.com/traffic-index/about/ |

Acquisition notes:

- `Traffic`: annual city-level congestion levels from the TomTom Traffic Index,
  expressed as decimal fractions (`27%` is stored as `0.27`). Start from the
  `traffic_template.csv` shipped in the Zenodo archive (columns
  `ID,Traffic_2017,…,Traffic_2020`). Cities or years without TomTom coverage
  stay empty; the merge tool skips missing values.

## Expected Input Layout

Run commands from the repository root. Place the downloaded `Traffic` table at:

```text
data/csv_data/traffic.csv
```

Accepted year-column formats (alongside the `ID` column):

```text
Congestion level %（<year>）    (full-width parentheses, as used by the source)
Congestion level % (<year>)
Traffic_<year>
TCI_<year>
```

*(Optional raw-data rebuild: `script/data/add_eump_store_sources.py` also
retains support for merging custom `DEM` GeoTIFFs at
`data/raw_data/DEM/DEM_250_<scene_id>.tif` and `road_density` GeoTIFFs at
`data/raw_data/road_density/<year>/<year>_<scene_id>_<city>_roads_250m.tif`
when rebuilding from scratch.)*

## Completing the Store

Preview the `Traffic` merge, then apply it:

```bash
python script/data/add_eump_store_sources.py \
  --eump-root data/processed_v2 \
  --sources Traffic

python script/data/add_eump_store_sources.py \
  --eump-root data/processed_v2 \
  --sources Traffic --apply
```

The merge is idempotent: existing source groups are skipped unless
`--overwrite` is passed. `--scene-ids` limits the run to selected scenes for
testing; full Traffic CV training requires all available Traffic cities.

Validate the store and the training pipelines:

```bash
python script/data/validate_eump_scene_store.py --eump-root data/processed_v2

LOG_PROGRESS_BAR=0 bash script/training/run_eump_full_train.sh verify-data \
  launch=eump_full/mae_v3 data=eump_full/server_v2
```

Even before merging `Traffic`, `validate_eump_scene_store.py` and `verify-data`
succeed for pretraining, `lst`, `precip`, and `pm25`. Only the `traffic` task
requires merging `Traffic` first.

## Reproduction Notes

- Do not regenerate `preprocessing_v1.json` after extraction or merging unless
  you intend to refit normalization from scratch; the released statistics
  (including the `precip` `log10(1 + x)` z-score statistics) are part of the
  reproduction contract and ensure exact compatibility with trained weights.
- `manifest/cache/` is intentionally absent from the published archive. It is
  rebuilt automatically: the `mlp-cache` job for scalar-MLP features/targets
  and the CV/Fig. 2 embedding exporters for pooled Swin embeddings.
