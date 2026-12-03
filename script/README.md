# Script Layout

The `script/` directory is grouped by the kind of work each entry point supports:

- `data/` exports and validates the processed store, builds the city split,
  then fits preprocessing statistics. [Data preparation](../docs/data/data_description.md#preparation-and-fixed-splits)
- `training/` expands launch modes into training and evaluation jobs.
  [Configuration and examples](../docs/config/eump_config_usage.md)
- `analysis/`: raw-data inspections and distribution plotting utilities.
- `experiments/` contains the fixed-test CV driver and its Traffic and PM2.5
  wrappers, the embedding exporter and the single-input perturbation script.
  For the fixed train/validation/test TCI and PM2.5 scatter plots, use the
  [Fig. 2 experiment](../experiments/fig2_fixed_split/EXPERIMENT.md).
- `share/`: bundle packaging helpers for Docker-based source sharing, including
  runtime/model bundles and filtered processed-EUMP data subsets.

Examples usually assume the repository root. Path-aware shell wrappers cd back
to the repository root before invoking `main/` entry points.
