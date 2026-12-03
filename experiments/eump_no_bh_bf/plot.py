"""Plot the paired physical-space R² scores in the released four-task comparison."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

OUT = Path(__file__).resolve().parent / "outputs"
LABELS = {"lst": "LST", "precip": "Precipitation", "traffic": "TCI", "pm25": "PM₂.₅"}
FULL, ABLATED = "#276171", "#AB5036"
INK, MUTED = "#213039", "#53616A"


def plot(directory):
    with (directory / "comparison.csv").open(newline="") as stream:
        rows = {r["task"]: r for r in csv.DictReader(stream)}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig, (ax, numbers) = plt.subplots(1, 2, figsize=(7.65, 3.25), gridspec_kw={"width_ratios": [2, 1.2]})
    fig.subplots_adjust(left=0.21, right=0.97, top=0.75, bottom=0.18, wspace=0.09)
    fig.text(0.027, 0.936, "Prediction accuracy with and without BH and BF", weight="bold",
             color=INK, fontsize=13, ha="left", va="top")
    markers = [Line2D([], [], linestyle="none", marker=shape, markersize=6, color=color, label=label)
               for shape, color, label in (("o", FULL, "Full inputs"), ("s", ABLATED, "Without BH/BF"))]
    ax.legend(handles=markers, loc="lower left", bbox_to_anchor=(-0.03, 1.03), frameon=False,
              ncol=2, handlelength=1, columnspacing=1.5, borderaxespad=0, labelcolor=INK)
    for a in (ax, numbers):
        a.set_ylim(-0.6, 3.6)
        a.spines[["top", "left", "right"]].set_visible(False)
        a.set_yticks([])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E2E6E8", linewidth=0.6)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.tick_params(axis="x", labelsize=9, colors=MUTED, length=3)
    ax.spines["bottom"].set_color("#B5BEC1")
    ax.set_xlabel("Test R²", color=INK)
    numbers.set_axis_off()
    columns = (0.13, 0.53, 0.93)
    for x, title in zip(columns, ("Full", "Without BH/BF", "Δ R²"), strict=True):
        numbers.text(x, 3.68, title, color=MUTED, fontsize=8, ha="center", va="bottom")
    for idx, (task, label) in enumerate(LABELS.items()):
        row = rows[task]
        y = 3 - idx
        full, ablated = float(row["full_r2"]), float(row["no_bh_bf_r2"])
        protocol = row["protocol"]
        kind = {"fixed_city_test": "Fixed test", "five_fold_common_test": "5-fold mean"}[protocol]
        ax.text(-0.04, y+0.1, label, ha="right", va="center", transform=ax.get_yaxis_transform(),
                weight="bold", color=INK)
        ax.text(-0.04, y-0.19, kind, ha="right", va="center", transform=ax.get_yaxis_transform(),
                fontsize=7.8, color=MUTED)
        ax.plot([full, ablated], [y+0.10, y-0.10], color="#8F9CA0", lw=1.2, zorder=2)
        for x, offset, marker, color in ((full, 0.10, "o", FULL), (ablated, -0.10, "s", ABLATED)):
            ax.scatter(x, y+offset, s=40, marker=marker, color=color, edgecolors="white", linewidths=0.5, zorder=3)
        for x, value, color in zip(columns, (f"{full:.3f}", f"{ablated:.3f}", f"{ablated-full:+.3f}"),
                                   (FULL, ABLATED, INK), strict=True):
            numbers.text(x, y, value.replace("-", "−"), ha="center", va="center", color=color)
    ax.margins(x=0.12)
    fig.text(0.027, 0.018, "Δ R² = without BH/BF − full inputs. Each CV head is scored on the same held-out cities.",
             color=MUTED, fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(directory / f"ablation_r2.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    plot(parser.parse_args().output)
