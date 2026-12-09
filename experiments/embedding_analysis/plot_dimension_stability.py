#!/usr/bin/env python3
"""Render the 2x3 five-fold embedding-dimension stability figure (Supplementary Fig. 16)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import BoundaryNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from map_utils import close_figure


EXP_DIR = Path(__file__).resolve().parent
DEFAULT_ENV_DIR = EXP_DIR / "outputs" / "clusters" / "environment"
DEFAULT_FORM_DIR = EXP_DIR / "outputs" / "clusters" / "form"
DEFAULT_OUTPUT_DIR = EXP_DIR / "outputs" / "clusters" / "dimension_stability"

PANEL_SPECS = [
    ("environment", "NDVI_2020", "NDVI"),
    ("environment", "NL_2020", "Night-time lights"),
    ("environment", "log_POP", "Population density"),
    ("urban form", "BF", "Building fraction"),
    ("urban form", "BH_mean", "Mean building height"),
    ("urban form", "BH_QCD", "Height heterogeneity"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-dir", type=Path, default=DEFAULT_ENV_DIR)
    parser.add_argument("--form-dir", type=Path, default=DEFAULT_FORM_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Write dimension_stability_figure_source.csv only without rendering image files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    env_dir = args.env_dir.expanduser().resolve()
    form_dir = args.form_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env_fold = pd.read_csv(env_dir / "dimension_indices_by_fold_v4.csv")
    env_summary = pd.read_csv(env_dir / "dimension_stability_summary_v4.csv").assign(domain="environment")
    form_fold = pd.read_csv(form_dir / "dimension_indices_by_fold_v1.csv")
    form_summary = pd.read_csv(form_dir / "dimension_stability_summary_v1.csv").assign(domain="urban form")

    env_fold["domain"] = "environment"
    form_fold["domain"] = "urban form"
    fold_data = pd.concat([env_fold, form_fold], ignore_index=True)
    summary = pd.concat([env_summary, form_summary], ignore_index=True)

    expected_variables = {(domain, variable) for domain, variable, _ in PANEL_SPECS}
    observed_variables = set(fold_data[["domain", "index"]].itertuples(index=False, name=None))
    if observed_variables != expected_variables:
        raise ValueError(
            f"Unexpected variable set. Expected {sorted(expected_variables)}, "
            f"found {sorted(observed_variables)}."
        )

    cell_counts = fold_data.groupby(["domain", "index"]).size()
    if not (cell_counts == 50).all():
        raise ValueError("Each variable must contain 5 folds × 10 ranked dimensions = 50 rows.")

    fold_data["dimension_index"] = fold_data["dim"].str.replace("emb_", "", regex=False)
    fold_data["selection_count"] = fold_data.groupby(["domain", "index", "dim"])["dim"].transform("size")
    source_path = out_dir / "dimension_stability_figure_source.csv"
    fold_data.to_csv(source_path, index=False)
    print(f"Saved: {source_path.as_posix()} ({len(fold_data)} rows)")

    if args.skip_plots:
        return 0

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.linewidth": 0.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )

    cmap = mpl.colormaps["Blues"]
    norm = BoundaryNorm(np.arange(0.5, 6.5, 1), cmap.N)

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 7.0), constrained_layout=False)
    for ax, letter, (domain, variable, title) in zip(axes.flat, "abcdef", PANEL_SPECS):
        panel = fold_data[(fold_data["domain"] == domain) & (fold_data["index"] == variable)].sort_values(
            ["fold", "rank"]
        )
        count_grid = np.full((10, 5), np.nan)
        index_grid = np.full((10, 5), "", dtype=object)
        bold_grid = np.zeros((10, 5), dtype=bool)
        for row in panel.itertuples(index=False):
            rank_i = int(row.rank) - 1
            fold_i = int(row.fold) - 1
            count_grid[rank_i, fold_i] = row.selection_count
            index_grid[rank_i, fold_i] = row.dimension_index
            bold_grid[rank_i, fold_i] = bool(row.selected_in_full_training)

        ax.imshow(count_grid, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        for rank_i in range(10):
            for fold_i in range(5):
                count = count_grid[rank_i, fold_i]
                text_color = "white" if count >= 4 else "#17202A"
                ax.text(
                    fold_i,
                    rank_i,
                    index_grid[rank_i, fold_i],
                    ha="center",
                    va="center",
                    fontsize=5.4,
                    fontweight="bold" if bold_grid[rank_i, fold_i] else "normal",
                    color=text_color,
                )

        ax.set_xticks(np.arange(5), labels=[f"F{i}" for i in range(1, 6)])
        ax.set_yticks(np.arange(10), labels=np.arange(1, 11))
        ax.set_xlabel("Fit on four folds (omit one)", labelpad=2)
        if ax in axes[:, 0]:
            ax.set_ylabel("Correlation rank")
        else:
            ax.set_ylabel("")

        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.65)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(axis="both", length=2, width=0.6, pad=1.5)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.6)
            spine.set_color("#7A7A7A")

        stats = summary[(summary["domain"] == domain) & (summary["index"] == variable)].iloc[0]
        ax.set_title(
            f"{title}\noverlap = {stats['mean_overlap']:.1f}/10; J = {stats['mean_jaccard']:.2f}",
            fontsize=7.5,
            fontweight="bold",
            pad=5,
        )
        ax.text(
            -0.13,
            1.11,
            letter,
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="top",
        )

    fig.text(0.012, 0.705, "Urban environment", rotation=90, ha="center", va="center", fontsize=8, fontweight="bold")
    fig.text(0.012, 0.285, "Urban form", rotation=90, ha="center", va="center", fontsize=8, fontweight="bold")

    cbar_ax = fig.add_axes([0.31, 0.045, 0.38, 0.017])
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", ticks=np.arange(1, 6))
    cbar.set_label("Selection count across five folds", fontsize=7, labelpad=2)
    cbar.ax.tick_params(labelsize=6, length=2, pad=1)
    cbar.outline.set_linewidth(0.6)

    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.105, top=0.955, wspace=0.25, hspace=0.38)

    out_stem = out_dir / "dimension_stability_2x3"
    for suffix, extra in ((".jpg", {"dpi": 600}), (".pdf", {}), (".svg", {})):
        target = out_stem.with_suffix(suffix)
        fig.savefig(target, bbox_inches="tight", facecolor="white", **extra)
        print(f"Saved: {target.as_posix()}")
    close_figure(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
