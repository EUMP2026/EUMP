"""Summarize paired city-year predictions and render the annual comparisons."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / "outputs"
CONFIG = yaml.safe_load((HERE / "config.yaml").read_text())
FIRST_YEAR, LAST_YEAR = CONFIG["years"]
YEARS = range(FIRST_YEAR, LAST_YEAR + 1)
MODELS = tuple(CONFIG["models"])


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".csv.part").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".csv.part").replace(path)


def summarize(path, task, cities):
    unit = CONFIG["tasks"][task]["unit"]
    with path.open(newline="") as stream:
        cases = list(csv.DictReader(stream))
    expected_keys = {(year, city) for year in YEARS for city in cities}
    keys = [(int(r["year"]), int(r["city_id"])) for r in cases]
    if len(keys) != len(expected_keys) or set(keys) != expected_keys:
        raise ValueError(f"Incomplete or duplicate test city-years in {path}")
    years = np.array([key[0] for key in keys])
    observed = np.array([float(r[f"observed_{unit}"]) for r in cases])
    predictions = {model: np.array([float(r[f"{model}_predicted_{unit}"]) for r in cases]) for model in MODELS}
    if not np.all(np.isfinite([observed, *predictions.values()])):
        raise ValueError(f"Non-finite observations or predictions in {path}")
    rows = []
    for year in (*YEARS, "pooled"):
        select = np.ones(years.size, dtype=bool) if year == "pooled" else years == year
        target = observed[select]
        sst = np.sum((target - target.mean()) ** 2)
        if sst == 0:
            raise ValueError(f"Constant observations for {task} {year}")
        row = {"year": year, "n": len(target)}
        for model, values in predictions.items():
            error = values[select] - target
            row[f"{model}_r2"] = 1 - np.sum(error**2) / sst
            row[f"{model}_rmse_{unit}"] = np.sqrt(np.mean(error**2))
            row[f"{model}_mae_{unit}"] = np.mean(np.abs(error))
        for metric in ("r2", f"rmse_{unit}", f"mae_{unit}"):
            row[f"delta_{metric}"] = row[f"no_bh_bf_{metric}"] - row[f"full_{metric}"]
        rows.append(row)
    return rows[:-1], rows[-1:]


def plot(rows, task, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    unit = CONFIG["tasks"][task]["unit"]
    title = "LST" if task == "lst" else "Precipitation"
    styles = {"full": ("Full EUMP", "#00658a", "o", "-"),
              "no_bh_bf": ("EUMP without BH and BF", "#b54b25", "s", "--")}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.linewidth": .7, "axes.labelcolor": "#25373b", "text.color": "#25373b"})
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 6.6), sharex=True)
    fig.subplots_adjust(left=.115, right=.975, top=.805, bottom=.09, hspace=.27)
    fig.text(.115, .97, f"{title} prediction by year", fontsize=18, weight="bold", va="top")
    subtitle = f"{rows[0]['n']} matched test cities per year, {FIRST_YEAR}–{LAST_YEAR}"
    if task == "lst":
        subtitle += ", city-mean LST"
    fig.text(.115, .918, subtitle, fontsize=10, va="top")
    metrics = [("r2", "R²"), (f"rmse_{unit}", f"RMSE ({unit})"), (f"mae_{unit}", f"MAE ({unit})")]
    for ax, (metric, label) in zip(axes, metrics):
        for model, (name, color, marker, line) in styles.items():
            ax.plot(YEARS, [r[f"{model}_{metric}"] for r in rows], label=name, color=color,
                    marker=marker, markerfacecolor="white", markersize=4, markeredgewidth=.9,
                    linewidth=1.55, linestyle=line)
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#dce3e3", linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#879393")
        ax.tick_params(length=3, width=.65)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.margins(y=.13)
    axes[-1].set_xticks([*range(FIRST_YEAR, LAST_YEAR - 1, 2), LAST_YEAR])
    axes[-1].set_xticks(list(YEARS), minor=True)
    axes[-1].set_xlabel("Observation year")
    axes[-1].set_xlim(FIRST_YEAR - .3, LAST_YEAR + .3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.115, .882),
               borderaxespad=0, ncol=2, frameon=False, columnspacing=2.1)
    for extension in ("png", "pdf"):
        path = output_dir / f"{task}_by_year_full_vs_no_bh_bf.{extension}"
        meta = {"CreationDate": None} if extension == "pdf" else None
        fig.savefig(path, dpi=250, facecolor="white", metadata=meta)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=OUTPUTS)
    parser.add_argument("--output-dir", type=Path, help="defaults to --input-dir")
    parser.add_argument("--task", choices=tuple(CONFIG["tasks"]))
    args = parser.parse_args()
    cities = json.loads((args.input_dir / "test_city_ids.json").read_text())
    if len(cities) != len(set(cities)) or len(cities) != CONFIG["test_cities"]:
        raise ValueError("Test city list does not match the configured split size")
    for task in ([args.task] if args.task else CONFIG["tasks"]):
        destination = (args.output_dir or args.input_dir) / task
        annual, pooled = summarize(args.input_dir / task / "city_year_predictions.csv", task, cities)
        write_rows(destination / "annual_comparison.csv", annual)
        write_rows(destination / "pooled_comparison.csv", pooled)
        plot(annual, task, destination)
        print(f"{task}: {len(annual)} years, {pooled[0]['n']} city-years, {destination}")


if __name__ == "__main__":
    main()
