#!/usr/bin/env python3
"""Build the 16-variable latest-year held-out correlation summary table.

Reads heldout_correlations.csv, selects the latest available year for each
dynamic variable and the prescribed year for each static variable, and writes
heldout_correlations_latest_year.csv. Signed held-out r and its fixed-dimension
95% bootstrap CI are exported alongside oriented magnitude columns matching
Supplementary Table 5.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = EXP_DIR / "outputs" / "correlations" / "heldout_correlations.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source_path = args.input.expanduser().resolve()
    output_path = (
        source_path.with_name("heldout_correlations_latest_year.csv")
        if args.output is None
        else args.output.expanduser().resolve()
    )
    source = pd.read_csv(source_path)
    assert not source.duplicated(["csv_var", "year"]).any()
    assert source.loc[source["kind"].eq("static")].groupby("csv_var").size().eq(1).all()
    latest = source.loc[source.groupby("csv_var", sort=False)["year"].idxmax()].copy()
    assert len(latest) == 16 and latest["csv_var"].is_unique

    result = latest[
        [
            "csv_var",
            "year",
            "selected_dimension_zero_based",
            "r_test",
            "abs_r_test",
            "original_winner_selection_fraction",
        ]
    ].rename(
        columns={
            "csv_var": "variable_name",
            "selected_dimension_zero_based": "selected_dimension",
        }
    )
    result.insert(
        4,
        "confidence_interval_95",
        [
            f"[{low:.4f}, {high:.4f}]"
            for low, high in zip(latest["test_boot_ci95_low"], latest["test_boot_ci95_high"])
        ],
    )
    result.insert(
        6,
        "oriented_confidence_interval_95",
        [
            f"[{low:.4f}, {high:.4f}]"
            for low, high in zip(
                latest["oriented_ci95_low"],
                latest["oriented_ci95_high"],
            )
        ],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(result.to_string(index=False))
    print(f"Saved: {output_path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
