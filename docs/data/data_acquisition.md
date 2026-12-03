# Data Acquisition and Store Completion

## Scope

The processed scene store released with this repository excludes three
persisted sources because the underlying datasets are distributed under
non-commercial licenses or terms that do not permit redistribution:

- `DEM` (static raster)
- `road_density` (yearly raster, 2008–2020)
- `Traffic` (yearly scalar, 2017–2020)

The exclusion is limited to the persisted arrays. `manifest/schema.json` and
`manifest/stats/preprocessing_v1.json` retain the definitions and train-split
statistics for all sources, so a completed store reproduces the released
normalization exactly once the three sources are merged back.

All other sources are included in the released store:

- static raster: `BH`, `BF`, `water`, `LCZ`, `city_mask`
- yearly raster: `NDVI`, `NL`, `POP`, `LC`, `GAIA`, `Electricity`,
  `GDP`, `LST`, `precip`
- yearly scalar: `Ta`, `precip_bg`, `wind`, `PM25_mean`

The published archive also omits `manifest/cache/`. That directory holds
regenerable derived caches (scalar-MLP feature/target arrays and pooled Swin
embeddings) that the training and analysis entry points rebuild automatically
on first use.

The published store also omits the `PM25` raster. MAE-v3 disables it as an
auxiliary target (both `aux_source_weights.PM25` and
`aux_raster_target_weights.PM25` are 0), and the downstream PM2.5 task uses the
`PM25_mean` scalar instead. Its definitions and statistics remain in
`manifest/schema.json` and `manifest/stats/preprocessing_v1.json`.

The published store contains scene-years 2003–2020, the modeling range used by
the released pipelines. Source canonical ranges outside this window are
clipped in the released store; `manifest/schema.json` retains the full source
definitions, and `manifest/stats/preprocessing_v1.json` records the same
2003–2020 statistics scope.

## Dataset Provenance

Obtain the three excluded datasets from their original providers under the
applicable licenses.

| Source | Dataset and access | License | Citation |
| --- | --- | --- | --- |
| `DEM` | MERIT DEM (Multi-Error-Removed Improved-Terrain DEM), 3 arc-second, via the Google Earth Engine catalog `MERIT/DEM/v1_0_3` (https://developers.google.com/earth-engine/datasets/catalog/MERIT_DEM_v1_0_3); original site https://hydro.iis.u-tokyo.ac.jp/~yamadai/MERIT_DEM/ | Dual: CC BY-NC 4.0 (non-commercial research) or ODbL 1.0; the complete original package must not be mirrored as-is | Yamazaki, D. et al. (2017). A high-accuracy map of global terrain elevations. *Geophysical Research Letters*, 44(11), 5844–5853. https://doi.org/10.1002/2017GL072874 |
| `road_density` | Historical OpenStreetMap road network extracted through the HeiGIT ohsome API v1 (https://api.ohsome.org/v1) and rasterized to the 250 m grid, 2008–2020 | ODbL 1.0; © OpenStreetMap contributors (attribution and ODbL notice required) | Raifer, M. et al. (2019). OSHDB: a framework for spatio-temporal analysis of OpenStreetMap history data. *Open Geospatial Data, Software and Standards*, 4, 3. https://doi.org/10.1186/s40965-019-0061-3 |
| `Traffic` | TomTom Traffic Index, annual city-level "Congestion Level (%)"; https://www.tomtom.com/traffic-index/about/ | Proprietary, © TomTom International B.V.; non-commercial use with clear attribution only; no commercial use, compilation, or redistribution without written permission | TomTom. (2025). *About the TomTom Traffic Index*. https://www.tomtom.com/traffic-index/about/ |

Acquisition notes:

- `DEM`: export MERIT DEM per scene for the scene's bounding box with
  elevations in meters and save one GeoTIFF per scene (band 1; any CRS and
  resolution). The merge tool reprojects to the stored `BH8_250m` grid with
  nearest-neighbour resampling.
- `road_density`: query ohsome API v1 for road length per 250 m cell for each
  year and rasterize to per-year GeoTIFFs with nodata `-9999` using the layout
  below. The released store spans 2003–2020, so supply the 2008–2020 series;
  the merge tool ignores years outside the store.
- `Traffic`: annual city-level congestion levels from the TomTom Traffic
  Index, expressed as decimal fractions (27% is stored as `0.27`). Start from
  the `traffic_template.csv` shipped in the public data archive
  (columns `ID,Traffic_2017,…,Traffic_2020`).
  Cities or years without TomTom coverage stay empty; the merge tool skips
  missing values.

## Expected Input Layout

Run commands from the repository root. Place the downloaded data as follows.

`DEM` — one GeoTIFF per scene, band 1, any CRS and resolution:

```text
data/raw_data/DEM/DEM_250_<scene_id>.tif
```

As a fallback, the `DEM` band of `data/raw_data/BH8_v1/BH8_250_<scene_id>.tif`
is used when the per-scene file is absent.

`road_density` — yearly presence rasters:

```text
data/raw_data/road_density/<year>/<year>_<scene_id>_<city>_roads_250m.tif
```

`Traffic` — one CSV with an `ID` column and one column per year, accepted in
any of these forms:

```text
data/csv_data/traffic.csv
  Congestion level %（<year>）    (full-width parentheses, as used by the source)
  Congestion level % (<year>)
  Traffic_<year>
  TCI_<year>
```

Rasters are reprojected to the stored `BH8_250m` grid with
nearest-neighbour resampling, matching the exporter. The scene grid is read
from the store's zarr attributes; the raw `BH8` files are not required.

## Completing the Store

Preview the merge, then apply it:

```bash
python script/data/add_eump_store_sources.py \
  --eump-root data/processed_v2 \
  --sources DEM,road_density,Traffic

python script/data/add_eump_store_sources.py \
  --eump-root data/processed_v2 \
  --sources DEM,road_density,Traffic --apply
```

The merge is idempotent: existing source groups are skipped unless
`--overwrite` is passed. `--scene-ids` limits the run to selected scenes for
testing; full training requires every scene.

Validate the completed store and the training pipelines:

```bash
python script/data/validate_eump_scene_store.py --eump-root data/processed_v2

LOG_PROGRESS_BAR=0 bash script/training/run_eump_full_train.sh verify-data \
  launch=eump_full/mae_v3 data=eump_full/server_v2
```

Before the merge, `validate_eump_scene_store.py` succeeds (present sources
match the persisted groups), while `verify-data` reports the missing `DEM`
input; this is expected because every pipeline uses the eleven raster inputs
that include `DEM`. Run the merge before training.

## Reproduction Notes

- The released preprocessing statistics were fitted on the authors' versions
  of the excluded datasets over the training split. Providers that revise or
  re-release a dataset will produce small value differences and therefore
  slightly different merged arrays.
- `DEM` values are stored in meters on the stored grid; keep the source values
  in their native units.
- Do not regenerate `preprocessing_v1.json` after merging unless you intend to
  refit the normalization; the released statistics are part of the
  reproduction contract.
- `manifest/cache/` is intentionally absent from the published archive. It is
  rebuilt automatically: the `mlp-cache` job for scalar-MLP features/targets
  and the CV/Fig. 2 embedding exporters for pooled Swin embeddings.
