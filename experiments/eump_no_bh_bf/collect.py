"""Rebuild the four-task held-out comparison from paired city-year predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANNUAL = HERE.parent / "yearly_prediction_errors/outputs"
OUT = HERE / "outputs"
METRICS = ("r2", "rmse", "mae")


def scores(task, unit, frame, *, fold=None):
    if frame.duplicated(["city_id", "year"]).any():
        raise ValueError(f"Duplicate city-year for {task} fold {fold}")
    y = frame.observed.to_numpy(dtype=np.float64)
    row = dict(task=task, unit=unit, cities=frame.city_id.nunique(), city_years=len(y))
    if fold is not None:
        row["fold"] = int(fold)
    for route in ("full", "no_bh_bf"):
        error = frame[f"{route}_predicted"].to_numpy(dtype=np.float64) - y
        if not np.isfinite(error).all() or not np.isfinite(y).all() or y.var() <= 0:
            raise ValueError(f"Invalid observations or predictions in {task} fold {fold}")
        mse = np.mean(error**2)
        for key, value in zip(METRICS, (1 - mse / y.var(), np.sqrt(mse), np.abs(error).mean()), strict=True):
            row[f"{route}_{key}"] = value
    for metric in METRICS:
        row[f"delta_{metric}"] = row[f"no_bh_bf_{metric}"] - row[f"full_{metric}"]
    return row


def collect(annual, output):
    summary, details = [], []
    for task, unit in (("lst", "K"), ("precip", "mm")):
        table = pd.read_csv(annual / task / "city_year_predictions.csv")
        table.columns = table.columns.str.removesuffix(f"_{unit}")
        summary.append(dict(protocol="fixed_city_test", fits=1, **scores(task, unit, table)))

    for task, unit in (("traffic", "TCI"), ("pm25", "ug/m3")):
        table = pd.read_csv(output / task / "cv_test_predictions.csv")
        splits = pd.read_csv(output / task / "cv_city_splits.csv")
        folds = []
        first = None
        for fold, frame in table.groupby("fold", sort=True):
            keys = frame.set_index(["city_id", "year"]).observed.sort_index()
            if first is None:
                first = keys
            elif not keys.equals(first):
                raise ValueError(f"Test observations differ across {task} folds")
            assigned = splits.loc[(splits.fold == fold) & (splits.split == "test"), "city_id"]
            if not set(frame.city_id).issubset(assigned):
                raise ValueError(f"Unexpected test city for {task} fold {fold}")
            folds.append(scores(task, unit, frame, fold=fold))
        if [row["fold"] for row in folds] != list(range(5)):
            raise ValueError(f"Incomplete five-fold comparison for {task}")
        details.extend(folds)
        row = dict(protocol="five_fold_common_test", fits=5, task=task, unit=unit,
                   cities=folds[0]["cities"], city_years=folds[0]["city_years"])
        for route in ("full", "no_bh_bf", "delta"):
            for metric in METRICS:
                key = f"{route}_{metric}"
                values = [f[key] for f in folds]
                row[key] = np.mean(values)
                row[f"{key}_fold_sd"] = np.std(values, ddof=1)
        summary.append(row)
    pd.DataFrame(details).to_csv(output / "cv_fold_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annual", type=Path, default=ANNUAL, help="Directory containing lst/ and precip/ city-year CSVs")
    parser.add_argument("--output", type=Path, default=OUT, help="Directory containing the exported CV inputs")
    args = parser.parse_args()
    collect(args.annual, args.output)
