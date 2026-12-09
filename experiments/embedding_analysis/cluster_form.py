#!/usr/bin/env python3
"""Held-out urban-form clustering on EUMP embeddings.
Objective: compare variable-based and embedding-based clusters using overall
agreement only, while retaining five-fold discovery dimension stability.
Workflow: derive BF, mean BH (metres) and BH_QCD; select top-10 correlated
dimensions per variable on discovery cities; fit scalers and k=4 KMeans;
align labels on discovery cities; predict and evaluate held-out cities.
Inputs: pooled embeddings, city variables/split, and optional map coordinates.
Outputs: six CSVs (dimensions, stability, agreement, city labels) and three
PNG figures (two confusion layouts and a map), in outputs/clusters/form/.
Incomplete rows are filtered for fitting, without a separate exclusion analysis.
All fitting and alignment remain discovery-only.
Figure contract: quantitative grids showing held-out agreement and its spatial
pattern. Counts and row-normalized confusion panels use the same fixed labels.
The two confusion layouts are alternative presentations, not separate experiments.
"""

from __future__ import annotations

# %% Runtime and imports

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")
os.environ.setdefault("USE_PYGEOS", "0")

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from map_utils import (
    DEFAULT_CITY_COORDS_CSV,
    DEFAULT_WORLD_SHP,
    REPO_ROOT,
    close_figure,
    draw_world_axes,
)


EXP_DIR = Path(__file__).resolve().parent
DEFAULT_EMBEDDINGS = EXP_DIR / "outputs" / "embeddings_2003-2020_pooled.npz"
DEFAULT_CITY_CSV = REPO_ROOT / "data" / "csv_data" / "zonal_merged_2020.csv"
DEFAULT_OUTPUT_DIR = EXP_DIR / "outputs" / "clusters" / "form"

EMB_YEAR = 2012
K = 4
SEED = 42
TOP_N = 10
N_STABILITY_FOLDS = 5

INDICES = ["BF", "BH_mean", "BH_QCD"]

CUSTOM_TYPE_NAMES = {
    0: "C1: Sprawling Low-rise",
    1: "C2: Compact Low-rise",
    2: "C3: Moderate Mid-rise",
    3: "C4: Heterogeneous High-rise",
}
PALETTE = ["#1976D2", "#43A047", "#FB8C00", "#C62828"]
# %% Command-line interface (retain the existing CLI workflow)
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--city-csv", type=Path, default=DEFAULT_CITY_CSV)
    parser.add_argument("--form-csv", type=Path, default=None,
                        help="Optional ID, BF, BH_mean (metres), BH_QCD table.")
    parser.add_argument("--coords-csv", type=Path, default=DEFAULT_CITY_COORDS_CSV)
    parser.add_argument("--world-shp", type=Path, default=DEFAULT_WORLD_SHP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-plots", action="store_true",
                        help="Generate numerical CSV outputs only.")
    return parser.parse_args(argv)


# %% Input preparation and correlation helpers
def load_form_source(city_csv: Path, form_csv: Path | None) -> pd.DataFrame:
    """Load or derive per-city BF, BH_mean (m), BH_QCD, and canonical split."""
    if form_csv is not None:
        src = pd.read_csv(form_csv, usecols=["ID"] + INDICES).copy()
        src["ID"] = src["ID"].astype("int64")
        split_df = pd.read_csv(city_csv, usecols=["ID", "split"]).drop_duplicates("ID")
        split_df["ID"] = split_df["ID"].astype("int64")
        return src.merge(split_df, on="ID", how="left", validate="one_to_one")

    zonal = pd.read_csv(
        city_csv,
        usecols=["ID", "split", "BF", "BH_mean", "BH_p25", "BH_p75"],
    ).copy()
    zonal["ID"] = zonal["ID"].astype("int64")
    p25 = pd.to_numeric(zonal["BH_p25"], errors="coerce")
    p75 = pd.to_numeric(zonal["BH_p75"], errors="coerce")
    denom = p75 + p25
    src = pd.DataFrame(
        {
            "ID": zonal["ID"],
            "split": zonal["split"],
            "BF": pd.to_numeric(zonal["BF"], errors="coerce"),
            # zonal_merged_2020.csv stores BH_mean in decimeters; convert to meters.
            "BH_mean": pd.to_numeric(zonal["BH_mean"], errors="coerce") / 10.0,
            "BH_QCD": np.where(denom > 0, (p75 - p25) / denom, np.nan),
        }
    )
    return src


def correlation_matrix(frame: pd.DataFrame, emb_cols: list[str]) -> pd.DataFrame:
    """Pearson correlations between embedding dimensions and urban-form indices."""
    E = frame[emb_cols].to_numpy(dtype="float64")
    M = frame[INDICES].to_numpy(dtype="float64")
    e_sd = E.std(axis=0, ddof=0)
    m_sd = M.std(axis=0, ddof=0)
    E_z = np.divide(E - E.mean(axis=0), e_sd, out=np.zeros_like(E), where=e_sd > 0)
    M_z = np.divide(M - M.mean(axis=0), m_sd, out=np.zeros_like(M), where=m_sd > 0)
    return pd.DataFrame((E_z.T @ M_z) / len(frame), index=emb_cols, columns=INDICES)


def agreement_row(split_name: str, frame: pd.DataFrame) -> dict[str, object]:
    """Fraction of cities with equal variable and discovery-aligned labels."""
    n = len(frame)
    n_agree = int(frame["cluster"].eq(frame["emb_cluster"]).sum())
    return {"split": split_name, "n": n, "n_agree": n_agree,
            "overall_agreement": n_agree / n}


# %% Figures: overall agreement only
def save_confusion_figures(
    cm: np.ndarray,
    cm_norm: np.ndarray,
    centers_df: pd.DataFrame,
    n_selected: int,
    acc: float,
    out_dir: Path,
) -> None:
    tick_short = [centers_df.loc[i, "type"].split(": ", 1)[1] for i in range(K)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, mat, title, fmt in [
        (axes[0], cm, "Counts", "d"),
        (axes[1], cm_norm, "Row-normalised", ".2f"),
    ]:
        im = ax.imshow(mat, cmap="Blues", aspect="auto")
        ax.set_xticks(range(K))
        ax.set_xticklabels([f"E{i + 1}" for i in range(K)], fontsize=9)
        ax.set_yticks(range(K))
        ax.set_yticklabels(tick_short, fontsize=8)
        ax.set_xlabel("Emb cluster (aligned)", fontsize=10)
        ax.set_ylabel("Index cluster (true)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        plt.colorbar(im, ax=ax, shrink=0.8)
        for i in range(K):
            for j in range(K):
                value = mat[i, j]
                ax.text(
                    j,
                    i,
                    f"{value:{fmt}}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if value > mat.max() * 0.6 else "black",
                )
    plt.suptitle(
        f"Urban-form held-out evaluation ({n_selected} discovery-selected dims): "
        f"Index vs Embedding KMeans (k={K})\n"
        f"Overall agreement (OA) = {acc:.3f}",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_dir / "form_confusion.png", dpi=150, bbox_inches="tight")
    close_figure(fig)

    fig_pub, axes_pub = plt.subplots(1, 2, figsize=(13.5, 5.0))
    panels = [
        (axes_pub[0], cm, f"Counts (OA = {acc:.3f})", "d"),
        (axes_pub[1], cm_norm, "Row-normalised", ".2f"),
    ]
    for panel_idx, (ax, mat, panel_title, fmt) in enumerate(panels):
        im = ax.imshow(mat, cmap="Blues", aspect="auto")
        ax.set_xticks(range(K))
        ax.set_xticklabels([f"E{i + 1}" for i in range(K)], fontsize=10)
        ax.set_yticks(range(K))
        ax.set_title(panel_title, fontsize=12, fontweight="bold", pad=8)
        plt.colorbar(im, ax=ax, shrink=0.82)
        for i in range(K):
            for j in range(K):
                value = mat[i, j]
                ax.text(
                    j,
                    i,
                    f"{value:{fmt}}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if value > mat.max() * 0.6 else "black",
                )
        if panel_idx == 0:
            ax.set_yticklabels(tick_short, fontsize=10, fontweight="bold")
            ax.set_ylabel("Variable cluster", fontsize=13, fontweight="bold", labelpad=10)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", which="both", left=False, labelleft=False)
            ax.set_ylabel("")
    fig_pub.supxlabel("Embedding cluster (aligned)", fontsize=13, fontweight="bold", y=0.025)
    fig_pub.subplots_adjust(left=0.24, right=0.96, bottom=0.19, top=0.88, wspace=0.18)
    fig_pub.savefig(out_dir / "form_confusion_publication.png", dpi=300, bbox_inches="tight")
    close_figure(fig_pub)


def save_global_map(
    df_heldout: pd.DataFrame,
    centers_df: pd.DataFrame,
    coords_csv: Path,
    world_shp: Path,
    n_selected: int,
    acc: float,
    out_dir: Path,
) -> None:
    if not coords_csv.is_file():
        print(f"Skipping global map: coordinates file not found at {coords_csv}")
        return
    coords = pd.read_csv(coords_csv, usecols=["ID", "GCPNT_LON", "GCPNT_LAT"])
    coords["ID"] = coords["ID"].astype("int64")
    df_map = df_heldout.merge(coords, on="ID", how="left").dropna(subset=["GCPNT_LON"])

    fig = plt.figure(figsize=(18, 6), facecolor="white")
    gs = gridspec.GridSpec(1, 2, wspace=0.06)
    panels = [
        ("cluster", "Index cluster (BF, BH_mean, BH_QCD)", "a"),
        (
            "emb_cluster",
            f"Embedding cluster — 10 dims/var ({n_selected} dims, yr {EMB_YEAR})\n"
            f"Overall agreement (OA) = {acc:.3f}",
            "b",
        ),
    ]
    for i, (col, title, panel_label) in enumerate(panels):
        ax, data_crs = draw_world_axes(fig, gs[0, i], world_shp)
        scatter_kwargs = {"transform": data_crs} if data_crs is not None else {}
        n_plotted = 0
        for cid in range(K):
            mask = df_map[col] == cid
            if mask.sum() == 0:
                continue
            ax.scatter(
                df_map.loc[mask, "GCPNT_LON"],
                df_map.loc[mask, "GCPNT_LAT"],
                s=14,
                alpha=0.85,
                color=PALETTE[cid],
                edgecolors="none",
                zorder=5,
                **scatter_kwargs,
            )
            n_plotted += int(mask.sum())
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6, linespacing=1.4)
        ax.text(
            0.01,
            0.97,
            panel_label,
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, ec="none"),
        )
        if i == 0:
            handles = [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=PALETTE[cid],
                    markersize=8,
                    label=centers_df.loc[cid, "type"],
                )
                for cid in range(K)
            ]
            ax.legend(
                handles=handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.02),
                fontsize=8,
                framealpha=0.85,
                ncol=2,
                borderpad=0.5,
                handletextpad=0.4,
                labelspacing=0.3,
                columnspacing=0.9,
            )
        ax.text(
            0.99,
            0.02,
            f"n = {n_plotted}",
            transform=ax.transAxes,
            fontsize=8,
            ha="right",
            va="bottom",
            color="#555",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6, ec="none"),
        )
    plt.suptitle("Urban-form clustering — held-out cities only", fontsize=13, fontweight="bold", y=1.04)
    fig.savefig(out_dir / "form_global_map.png", dpi=150, bbox_inches="tight", facecolor="white")
    close_figure(fig)


# %% Discovery-only clustering, stability, and held-out evaluation
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    embed_path = args.embeddings.expanduser().resolve()
    city_csv = args.city_csv.expanduser().resolve()
    form_csv = args.form_csv.expanduser().resolve() if args.form_csv is not None else None
    coords_csv = args.coords_csv.expanduser().resolve()
    world_shp = args.world_shp.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    generate_figures = not args.skip_plots

    src = load_form_source(city_csv, form_csv)

    with np.load(embed_path, allow_pickle=False) as f:
        emb = f["embeddings"].astype("float32", copy=False)
        sid = f["scene_ids"].astype(str).astype("int64")
        yrs = f["years"].astype("int32", copy=False)
    mask = yrs == EMB_YEAR
    emb_cols = [f"emb_{i:04d}" for i in range(emb.shape[1])]
    emb_df = pd.DataFrame(emb[mask], columns=emb_cols)
    emb_df.insert(0, "ID", sid[mask])

    merged_all = src.merge(emb_df, on="ID", how="left", validate="one_to_one").copy()
    merged_all["evaluation_split"] = merged_all["split"].replace({"train": "train", "val": "train", "test": "test"})
    if merged_all["evaluation_split"].isna().any():
        raise ValueError("Missing or unexpected split values after merging form data and embeddings.")

    canonical_counts = merged_all["evaluation_split"].value_counts().to_dict()
    if canonical_counts.get("train") != 914 or canonical_counts.get("test") != 162:
        raise ValueError(f"Expected the canonical 914/162 city assignment; found {canonical_counts}.")

    merged_all["has_complete_form"] = merged_all[INDICES].notna().all(axis=1)
    merged_all["has_2012_embedding"] = merged_all[emb_cols].notna().all(axis=1)
    merged_all["analysis_eligible"] = merged_all["has_complete_form"] & merged_all["has_2012_embedding"]
    df_all = merged_all.loc[merged_all["analysis_eligible"]].copy()
    df_train = df_all[df_all["evaluation_split"] == "train"].copy()
    df_test = df_all[df_all["evaluation_split"] == "test"].copy()
    if (len(df_train), len(df_test)) != (913, 161):
        raise ValueError(f"Expected 913/161 complete urban-form cases; found {len(df_train)} and {len(df_test)}.")
    print(f"Urban-form complete split: {len(df_train)} discovery | {len(df_test)} held-out")

    corr_df = correlation_matrix(df_train, emb_cols)
    ranked_per_index = {
        idx: corr_df[idx].abs().sort_values(ascending=False).index.tolist()
        for idx in INDICES
    }
    top_dims_per_index = {idx: ranked_per_index[idx][:TOP_N] for idx in INDICES}

    selected, sel_rows = [], []
    for idx in INDICES:
        for rank, dim in enumerate(top_dims_per_index[idx]):
            r = corr_df.loc[dim, idx]
            sel_rows.append(
                {
                    "index": idx,
                    "rank": rank + 1,
                    "dim": dim,
                    "R": round(float(r), 4),
                    "in_final_set": dim not in selected,
                }
            )
            if dim not in selected:
                selected.append(dim)
    pd.DataFrame(sel_rows).to_csv(out_dir / "selected_dims_v1.csv", index=False)
    print(f"Selected {len(selected)} unique discovery dimensions across {len(INDICES)} variables.")

    # Five-fold discovery-set dimension-selection stability
    reference_sets = {idx: set(ranked_per_index[idx][:TOP_N]) for idx in INDICES}
    selection_counts = {idx: {d: 0 for d in emb_cols} for idx in INDICES}
    stability_rows, fold_dimension_rows = [], []
    kfold = KFold(n_splits=N_STABILITY_FOLDS, shuffle=True, random_state=SEED)

    for fold, (fit_positions, omitted_positions) in enumerate(kfold.split(df_train), start=1):
        fold_train = df_train.iloc[fit_positions]
        corr_sub = correlation_matrix(fold_train, emb_cols)
        for idx in INDICES:
            ranked_sub = corr_sub[idx].abs().nlargest(TOP_N).index.tolist()
            dims_sub = set(ranked_sub)
            for rank, dim in enumerate(ranked_sub, start=1):
                selection_counts[idx][dim] += 1
                fold_dimension_rows.append(
                    {
                        "fold": fold,
                        "index": idx,
                        "rank": rank,
                        "dim": dim,
                        "R_fold_training": corr_sub.loc[dim, idx],
                        "selected_in_full_training": dim in reference_sets[idx],
                        "n_fold_training": len(fit_positions),
                        "n_fold_omitted": len(omitted_positions),
                    }
                )
            overlap = len(dims_sub & reference_sets[idx])
            stability_rows.append(
                {
                    "fold": fold,
                    "index": idx,
                    "n_fold_training": len(fit_positions),
                    "n_fold_omitted": len(omitted_positions),
                    "overlap_with_full_top10": overlap,
                    "jaccard_with_full_top10": overlap / len(dims_sub | reference_sets[idx]),
                }
            )

    pd.DataFrame(fold_dimension_rows).to_csv(out_dir / "dimension_indices_by_fold_v1.csv", index=False)
    stability_long = pd.DataFrame(
        [
            {
                "index": idx,
                "dim": dim,
                "selection_count": count,
                "selection_frequency": count / N_STABILITY_FOLDS,
                "selected_in_full_training": dim in reference_sets[idx],
                "R_full_training": corr_df.loc[dim, idx],
            }
            for idx in INDICES
            for dim, count in selection_counts[idx].items()
            if count > 0 or dim in reference_sets[idx]
        ]
    ).sort_values(["index", "selection_frequency", "dim"], ascending=[True, False, True])
    stability_long.to_csv(out_dir / "dimension_stability_v1.csv", index=False)

    stability_summary = (
        pd.DataFrame(stability_rows)
        .groupby("index")
        .agg(
            mean_overlap=("overlap_with_full_top10", "mean"),
            sd_overlap=("overlap_with_full_top10", "std"),
            mean_jaccard=("jaccard_with_full_top10", "mean"),
            sd_jaccard=("jaccard_with_full_top10", "std"),
            min_jaccard=("jaccard_with_full_top10", "min"),
            max_jaccard=("jaccard_with_full_top10", "max"),
        )
        .reset_index()
    )
    stability_summary.insert(1, "n_folds", N_STABILITY_FOLDS)
    stability_summary.insert(2, "selection_fraction_per_fold", (N_STABILITY_FOLDS - 1) / N_STABILITY_FOLDS)
    stability_summary.to_csv(out_dir / "dimension_stability_summary_v1.csv", index=False)
    print("\nFive-fold dimension stability (urban form):")
    print(stability_summary.round(3).to_string(index=False))

    # Discovery-only physical KMeans clustering (k=4)
    idx_scaler = StandardScaler()
    Xi_train = idx_scaler.fit_transform(df_train[INDICES].values)
    km_idx = KMeans(n_clusters=K, n_init=50, random_state=SEED).fit(Xi_train)

    centers_raw = idx_scaler.inverse_transform(km_idx.cluster_centers_)
    sort_order = np.lexsort((centers_raw[:, 0], centers_raw[:, 1])).copy()
    sort_order[[0, 1]] = sort_order[[1, 0]]
    remap_idx = {int(old): int(new) for new, old in enumerate(sort_order)}
    df_train["cluster"] = [remap_idx[int(label)] for label in km_idx.labels_]
    df_test["cluster"] = [
        remap_idx[int(label)] for label in km_idx.predict(idx_scaler.transform(df_test[INDICES].values))
    ]

    centers_df = pd.DataFrame(centers_raw[sort_order], columns=INDICES)
    centers_df.index = range(K)
    centers_df["n_cities"] = [int((df_train["cluster"] == i).sum()) for i in range(K)]
    centers_df["type"] = [CUSTOM_TYPE_NAMES[i] for i in range(K)]

    # Discovery-only embedding KMeans clustering + frozen Hungarian alignment
    emb_scaler = StandardScaler()
    Xe_train = emb_scaler.fit_transform(df_train[selected].values)
    Xe_test = emb_scaler.transform(df_test[selected].values)
    km_emb = KMeans(n_clusters=K, n_init=50, random_state=SEED).fit(Xe_train)

    cm_raw = confusion_matrix(df_train["cluster"].values, km_emb.labels_, labels=list(range(K)))
    _, col_ind = linear_sum_assignment(-cm_raw)
    remap_emb = {int(raw): int(idx) for idx, raw in enumerate(col_ind)}
    df_train["emb_cluster"] = [remap_emb[int(label)] for label in km_emb.labels_]
    df_test["emb_cluster"] = [remap_emb[int(label)] for label in km_emb.predict(Xe_test)]

    consistency_df = pd.DataFrame(
        [
            agreement_row("discovery", df_train),
            agreement_row("held_out", df_test),
        ]
    )
    consistency_df.to_csv(out_dir / "train_test_consistency_v1.csv", index=False)
    print("\nDiscovery vs held-out consistency (urban form):")
    print(consistency_df.round(4).to_string(index=False))

    # Held-out confusion counts and overall agreement
    df_heldout = df_test.copy()
    y_idx = df_heldout["cluster"].values
    y_emb = df_heldout["emb_cluster"].values
    cm = confusion_matrix(y_idx, y_emb, labels=list(range(K)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    acc = float(np.trace(cm) / cm.sum())
    print(f"Held-out overall agreement ({len(selected)} dims): {np.trace(cm)}/{cm.sum()} = {acc:.4f}")

    type_map = dict(zip(range(K), centers_df["type"]))
    pred_all = pd.concat([df_train, df_test], ignore_index=True)
    pred_labels = pred_all[["ID", "cluster", "emb_cluster"]].copy()
    out = (
        merged_all[
            ["ID", "split", "evaluation_split"]
            + INDICES
            + ["analysis_eligible", "has_complete_form", "has_2012_embedding"]
        ]
        .merge(pred_labels, on="ID", how="left", validate="one_to_one")
        .sort_values("ID")
    )
    out["cluster_type"] = out["cluster"].map(type_map)
    out["emb_cluster_type"] = out["emb_cluster"].map(type_map)
    out.to_csv(out_dir / "urban_form_clusters_v1.csv", index=False)

    if generate_figures:
        save_confusion_figures(cm, cm_norm, centers_df, len(selected), acc, out_dir)
        save_global_map(df_heldout, centers_df, coords_csv, world_shp, len(selected), acc, out_dir)

    print(f"Outputs written to: {out_dir.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


