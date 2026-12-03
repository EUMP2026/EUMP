# Fig.4: predicted planning responses

`fig4.py` renders the cooling-only and joint NDVI/POP planning responses for
Beijing, Paris, New York, Johannesburg, and Sao Paulo. Install the repository
requirements and run commands from the repository root.

The supplied `planning_data.pkl` contains the two 2020 intervention branches
for these five cities. Render it directly from the repository root:

```bash
python main_figs_v2/fig4/fig4.py
```

This writes `main_figs_v2/fig4/fig4.png`. For new optimization runs, see the
[planning experiment](../../experiments/planning_exp/EXPERIMENT.md).

When the two branches are saved in separate packages, assemble them with:

```bash
python main_figs_v2/fig4/prepare_data.py
```

`--joint`, `--cooling-only`, and `--output-dir` select other input packages
and the destination. Assembly checks both city rosters, the year, original
NDVI/LST arrays, city and invalid-pixel masks, and NDVI/LST means and standard
deviations. It writes
`planning_data.pkl`, `comparable_metrics.csv`, `scenario_summary.csv`, and
`manifest.json` with the input paths and checksums.

For an existing package produced with planning `--mode both`, pass its
directory to `fig4.py --input-dir`. To regenerate the CSVs from that package,
pass its path to both `prepare_data.py --joint` and `--cooling-only`, with a
separate `--output-dir` for the assembled package and tables.

The CSV uses the renderer's raster transformations. LST and NDVI changes are
means of adjusted minus original over `city_mask & ~ocean_mask`, where
`ocean_mask` marks invalid planning pixels. Negative ΔLST in kelvin denotes
predicted cooling. The joint POP percentage uses reconstructed
population totals over the city mask, with the original total as denominator.
The joint `traffic_delta_tci` is adjusted minus original in native TCI units.
The `traffic_reduction_pct` column is positive for a reduction and equals
`100 × (original − adjusted) / original` when the baseline is positive.
Traffic fields are blank for cooling-only. Each scenario summary weights
these five cities equally.
