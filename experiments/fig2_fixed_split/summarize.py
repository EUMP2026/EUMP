"""Summarize the six fixed-split test prediction tables without loading models."""
from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT = Path(__file__).resolve().parent / "outputs"
MODELS = {"eump": "EUMP", "supervised_nn": "Supervised NN", "hand": "Hand"}


def main():
    rows = []
    for task, label in (("traffic", "TCI"), ("pm25", "PM2.5")):
        reference = None
        for directory, model in MODELS.items():
            data = pd.read_csv(OUTPUT / directory / task / "test_predictions.csv")
            data = data.set_index(["scene_id", "year"], verify_integrity=True).sort_index()
            if data.empty or not np.isfinite(data[["observed", "predicted"]]).all().all():
                raise ValueError(f"Missing or invalid test predictions for {model} / {label}")
            if reference is None:
                reference = data.observed
            else:
                pd.testing.assert_index_equal(data.index, reference.index)
                np.testing.assert_allclose(data.observed, reference, rtol=1e-6, atol=1e-5)
            error = data.predicted - data.observed
            total = ((data.observed - data.observed.mean()) ** 2).sum()
            rows.append({
                "task": label, "model": model, "cities": data.index.unique("scene_id").size,
                "city_years": len(data), "r2": 1 - (error ** 2).sum() / total if total else np.nan,
                "rmse": np.sqrt((error ** 2).mean()), "mae": error.abs().mean(),
            })
    pd.DataFrame(rows).to_csv(OUTPUT / "test_metrics.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
