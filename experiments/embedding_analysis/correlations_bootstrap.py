#!/usr/bin/env python3
"""Held-out embedding-variable correlations and separate city bootstraps.

Workflow:
1. Retain the fixed city split (train + val = 914 selection cities; test = 162 held-out cities).
2. For each variable and available year, select the embedding dimension with the largest
   absolute Pearson correlation |r| on the selection cities.
3. Evaluate that fixed dimension on the held-out test cities and run 1,000 paired city
   bootstrap resamples on the test set to estimate a 95% confidence interval.
4. Independently run 1,000 paired city bootstrap resamples on the selection set, re-selecting
   the winning dimension over all 1,536 dimensions in each replicate to measure selection stability.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import time
import zlib

import numpy as np
import pandas as pd

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    def threadpool_limits(*_args, **_kwargs):
        return nullcontext()


REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
DEFAULT_EMBEDDINGS = EXP_DIR / "outputs" / "embeddings_2003-2020_pooled.npz"
DEFAULT_CITY_CSV = REPO_ROOT / "data" / "csv_data" / "zonal_merged_2020.csv"
DEFAULT_VARIABLES_CSV = REPO_ROOT / "main_figs_v2" / "fig3" / "data" / "correlations" / "rmax_summary.csv"
DEFAULT_OUTPUT_DIR = EXP_DIR / "outputs" / "correlations"

STATIC_YEARS = {"zone_area_km2": 2020, "BF": 2012, "BH_mean": 2012, "DEM": 2020}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--city-csv", type=Path, default=DEFAULT_CITY_CSV)
    parser.add_argument("--variables-csv", type=Path, default=DEFAULT_VARIABLES_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--base-seed", type=int, default=20261016)
    parser.add_argument("--min-cities", type=int, default=30)
    parser.add_argument("--blas-threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument(
        "--skip-replicates",
        action="store_true",
        help="Skip saving per-pair bootstrap_replicates/*.npz archives.",
    )
    return parser.parse_args(argv)


def standardize(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0)
    scale = np.sqrt(np.mean(centered ** 2, axis=0))
    return np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 0)


def weighted_correlations(X: np.ndarray, y: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Pearson r for each weight row and X column; undefined columns return NaN."""
    weights = counts / counts.sum(axis=1, keepdims=True)
    mx, my = weights @ X, weights @ y
    cov = (weights * y[None, :]) @ X - my[:, None] * mx
    vx = np.maximum(weights @ (X * X) - mx * mx, 0)
    vy = np.maximum(weights @ (y * y) - my * my, 0)
    denominator = np.sqrt(vx * vy[:, None])
    r = np.divide(cov, denominator, out=np.full_like(cov, np.nan), where=denominator > 1e-14)
    return np.clip(r, -1, 1)


def correlations(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return weighted_correlations(X, y, np.ones((1, len(y))))[0]


def bootstrap_correlations(
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    *,
    n_boot: int,
    batch_size: int,
) -> np.ndarray:
    results = np.empty((n_boot, X.shape[1]), dtype=np.float64)
    for start in range(0, n_boot, batch_size):
        end = min(start + batch_size, n_boot)
        counts = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=end - start)
        results[start:end] = weighted_correlations(X, y, counts)
    return results


def finite_quantiles(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [0.025, 0.5, 0.975]) if len(finite) else np.full(3, np.nan)


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def run_self_checks() -> dict[str, str]:
    rng_check = np.random.default_rng(123)
    check_X = rng_check.normal(size=(35, 7))
    check_X[:, -1] = 1
    check_y = rng_check.normal(size=35)
    sample = rng_check.integers(0, 35, 35)
    counts = np.bincount(sample, minlength=35)[None, :]
    weighted = weighted_correlations(standardize(check_X), standardize(check_y), counts)[0]
    direct = np.array([np.corrcoef(check_X[sample, j], check_y[sample])[0, 1] for j in range(6)])
    np.testing.assert_allclose(weighted[:6], direct, atol=1e-12, rtol=1e-12)
    assert np.isnan(weighted[-1])
    return {"weighted_vs_explicit_resampling": "PASS", "constant_dimension_excluded": "PASS"}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    embed_path = args.embeddings.expanduser().resolve()
    city_path = args.city_csv.expanduser().resolve()
    variable_path = args.variables_csv.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_replicates:
        (out_dir / "bootstrap_replicates").mkdir(exist_ok=True)

    started = time.perf_counter()
    unit_checks = run_self_checks()

    city = pd.read_csv(city_path, low_memory=False)
    city["ID"] = city["ID"].astype("int64")
    assert city["ID"].is_unique, "Duplicate city IDs"
    assert not city["split"].isna().any()
    assert set(city["split"]) == {"train", "val", "test"}
    city = city.sort_values("ID").reset_index(drop=True)
    city["analysis_partition"] = np.where(city["split"].eq("test"), "test", "selection")
    split_counts = city["analysis_partition"].value_counts().to_dict()
    assert split_counts == {"selection": 914, "test": 162}, split_counts
    city[["ID", "split", "analysis_partition"]].to_csv(out_dir / "city_split_manifest.csv", index=False)

    variables = pd.read_csv(variable_path)[["csv_var", "variable", "kind"]]
    assert len(variables) == 16 and variables["csv_var"].is_unique
    with np.load(embed_path, allow_pickle=False) as source:
        embeddings = source["embeddings"].astype(np.float64)
        ids = source["scene_ids"].astype(str).astype(np.int64)
        years = source["years"].astype(int)
        embedding_metadata = json.loads(str(source["metadata_json"].item()))
    assert embeddings.shape[1] == 1536
    assert not pd.MultiIndex.from_arrays([ids, years]).has_duplicates
    embedding_by_year = {
        int(year): pd.DataFrame(embeddings[years == year], index=ids[years == year])
        for year in np.unique(years)
    }

    tasks = []
    for var in variables.itertuples(index=False):
        if var.kind == "static":
            tasks.append((var.csv_var, var.variable, var.kind, STATIC_YEARS[var.csv_var], var.csv_var))
        else:
            for col in city.columns:
                match = re.fullmatch(re.escape(var.csv_var) + r"_(\d{4})", col)
                if match and int(match[1]) in embedding_by_year:
                    tasks.append((var.csv_var, var.variable, var.kind, int(match[1]), col))
    tasks.sort(key=lambda row: (row[0], row[3]))
    print(f"{len(tasks)} variable-year pairs; split={split_counts}; B={args.n_boot}", flush=True)

    summary_rows, frequency_rows, eligibility_rows, skipped_rows = [], [], [], []
    with threadpool_limits(limits=args.blas_threads, user_api="blas"):
        for task_index, (var, label, kind, year, target_col) in enumerate(tasks, 1):
            pair_start = time.perf_counter()
            frame = embedding_by_year[year].reindex(city["ID"])
            X = frame.to_numpy()
            y = pd.to_numeric(city[target_col], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
            train_mask = valid & city["analysis_partition"].eq("selection").to_numpy()
            test_mask = valid & city["analysis_partition"].eq("test").to_numpy()
            n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
            eligibility_rows.extend(
                {
                    "csv_var": var,
                    "year": year,
                    "ID": int(cid),
                    "partition": part,
                    "eligible": bool(ok),
                }
                for cid, part, ok in zip(city["ID"], city["analysis_partition"], valid)
            )
            if min(n_train, n_test) < args.min_cities:
                skipped_rows.append(
                    {
                        "csv_var": var,
                        "year": year,
                        "reason": "insufficient valid cities",
                        "n_train": n_train,
                        "n_test": n_test,
                    }
                )
                continue

            X_train, y_train = standardize(X[train_mask]), standardize(y[train_mask])
            train_r = correlations(X_train, y_train)
            if not np.isfinite(train_r).any():
                skipped_rows.append(
                    {
                        "csv_var": var,
                        "year": year,
                        "reason": "undefined training correlations",
                        "n_train": n_train,
                        "n_test": n_test,
                    }
                )
                continue
            selected_dim = int(np.nanargmax(np.abs(train_r)))
            train_selected_r = float(train_r[selected_dim])
            train_sign = float(np.sign(train_selected_r))
            X_test = standardize(X[test_mask, selected_dim][:, None])
            y_test = standardize(y[test_mask])
            test_r = float(correlations(X_test, y_test)[0])

            pair_seed = zlib.crc32(f"{var}:{year}".encode())
            seed_sequence = np.random.SeedSequence([args.base_seed, pair_seed])
            test_seed, train_seed = seed_sequence.spawn(2)
            test_boot = bootstrap_correlations(
                X_test,
                y_test,
                np.random.default_rng(test_seed),
                n_boot=args.n_boot,
                batch_size=args.batch_size,
            )[:, 0]
            test_low, test_median, test_high = finite_quantiles(test_boot)
            oriented_low, _, oriented_high = finite_quantiles(train_sign * test_boot)

            training_boot = bootstrap_correlations(
                X_train,
                y_train,
                np.random.default_rng(train_seed),
                n_boot=args.n_boot,
                batch_size=args.batch_size,
            )
            valid_replicates = np.isfinite(training_boot).any(axis=1)
            winners = np.full(args.n_boot, -1, dtype=int)
            winners[valid_replicates] = np.nanargmax(np.abs(training_boot[valid_replicates]), axis=1)
            winner_r = np.full(args.n_boot, np.nan)
            winner_r[valid_replicates] = training_boot[
                np.flatnonzero(valid_replicates), winners[valid_replicates]
            ]
            winner_counts = Counter(winners[valid_replicates])
            ordered_counts = sorted(winner_counts.items(), key=lambda pair: (-pair[1], pair[0]))
            mode_dim, mode_count = ordered_counts[0]
            n_valid_training = int(valid_replicates.sum())
            for dim, count in ordered_counts:
                frequency_rows.append(
                    {
                        "csv_var": var,
                        "year": year,
                        "dimension_zero_based": int(dim),
                        "count": int(count),
                        "fraction_valid": count / n_valid_training,
                        "is_original_winner": int(dim) == selected_dim,
                    }
                )
            summary_rows.append(
                {
                    "csv_var": var,
                    "label": label,
                    "kind": kind,
                    "year": year,
                    "n_train": n_train,
                    "n_test": n_test,
                    "selected_dimension_zero_based": selected_dim,
                    "r_train": train_selected_r,
                    "abs_r_train": abs(train_selected_r),
                    "r_test": test_r,
                    "abs_r_test": abs(test_r),
                    "r_test_oriented": train_sign * test_r,
                    "test_boot_ci95_low": float(test_low),
                    "test_boot_ci95_high": float(test_high),
                    "test_boot_median": float(test_median),
                    "test_boot_sd": float(np.nanstd(test_boot, ddof=1)),
                    "oriented_ci95_low": float(oriented_low),
                    "oriented_ci95_high": float(oriented_high),
                    "test_boot_valid": int(np.isfinite(test_boot).sum()),
                    "test_boot_same_sign_fraction": float(
                        np.mean(train_sign * test_boot[np.isfinite(test_boot)] > 0)
                    ),
                    "train_boot_valid": n_valid_training,
                    "original_winner_selection_fraction": winner_counts.get(selected_dim, 0) / n_valid_training,
                    "modal_dimension_zero_based": int(mode_dim),
                    "modal_selection_fraction": mode_count / n_valid_training,
                    "n_distinct_bootstrap_winners": len(winner_counts),
                    "top3_selection_fraction": sum(count for _, count in ordered_counts[:3]) / n_valid_training,
                    "pair_seed_crc32": pair_seed,
                }
            )
            if not args.skip_replicates:
                np.savez_compressed(
                    out_dir / "bootstrap_replicates" / f"{var}_{year}.npz",
                    test_r_fixed_dimension=test_boot,
                    training_selected_dimension=winners,
                    training_selected_r=winner_r,
                    fixed_selected_dimension=selected_dim,
                    training_city_ids=city["ID"].to_numpy()[train_mask],
                    test_city_ids=city["ID"].to_numpy()[test_mask],
                )
            pd.DataFrame(summary_rows).to_csv(out_dir / "heldout_correlations.csv", index=False)
            print(
                f"[{task_index}/{len(tasks)}] {var} {year}: n={n_train}/{n_test}, "
                f"D{selected_dim}, train={train_selected_r:.3f}, test={test_r:.3f}, "
                f"CI=[{test_low:.3f}, {test_high:.3f}], "
                f"selection={winner_counts.get(selected_dim, 0)/n_valid_training:.1%}, "
                f"{time.perf_counter()-pair_start:.1f}s",
                flush=True,
            )

    summary = pd.DataFrame(summary_rows)
    frequencies = pd.DataFrame(frequency_rows)
    eligibility = pd.DataFrame(eligibility_rows)
    summary.to_csv(out_dir / "heldout_correlations.csv", index=False)
    frequencies.to_csv(out_dir / "training_dimension_selection_frequencies.csv", index=False)
    eligibility.to_csv(out_dir / "city_pair_eligibility.csv.gz", index=False, compression="gzip")
    pd.DataFrame(skipped_rows, columns=["csv_var", "year", "reason", "n_train", "n_test"]).to_csv(
        out_dir / "skipped_pairs.csv", index=False
    )
    variable_summary = (
        summary.groupby(["csv_var", "label", "kind"], sort=False)
        .agg(
            n_years=("year", "size"),
            mean_abs_r_train=("abs_r_train", "mean"),
            mean_abs_r_test=("abs_r_test", "mean"),
            mean_oriented_r_test=("r_test_oriented", "mean"),
            mean_original_selection_fraction=("original_winner_selection_fraction", "mean"),
            min_original_selection_fraction=("original_winner_selection_fraction", "min"),
            max_original_selection_fraction=("original_winner_selection_fraction", "max"),
        )
        .reset_index()
    )
    variable_summary.to_csv(out_dir / "variable_descriptive_summary.csv", index=False)
    assert not summary.duplicated(["csv_var", "year"]).any()
    assert summary["test_boot_valid"].eq(args.n_boot).all(), "Inspect degenerate test replicates"
    assert summary["train_boot_valid"].eq(args.n_boot).all(), "Inspect degenerate training replicates"
    assert np.allclose(frequencies.groupby(["csv_var", "year"])["fraction_valid"].sum(), 1)
    assert len(summary) + len(skipped_rows) == len(tasks)

    inputs = {}
    for path in (city_path, embed_path, variable_path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        inputs[_display_path(path)] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}

    metadata = {
        "status": "complete",
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "n_boot_per_partition_per_pair": args.n_boot,
        "base_seed": args.base_seed,
        "n_pairs": len(summary),
        "n_skipped": len(skipped_rows),
        "city_split": split_counts,
        "selection_partition": ["train", "val"],
        "static_years": STATIC_YEARS,
        "test_interval": "pointwise 95% percentile bootstrap of signed r, coordinate fixed",
        "training_bootstrap": "reselect largest absolute correlation over all 1536 dimensions",
        "sampling_unit": "paired cities within each fixed partition, independently per variable-year",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "validation": unit_checks,
        "inputs": inputs,
        "embedding_metadata": embedding_metadata,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(variable_summary.round(4).to_string(index=False), flush=True)
    print(f"COMPLETE: {len(summary)} pairs in {metadata['elapsed_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
