"""Summarize and plot paired LST and TCI predictions for all 292 cities."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cbook, ticker
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'config.json').read_text())
OUTPUTS = HERE / 'outputs'
EDGE, INK = '#4f5458', '#233438'


def validate(frame):
    """Require identical, complete, finite pairs and check the signed response in both units."""
    keys = ['city_id', 'task', 'model']
    numeric = ['city_id', 'year', 'baseline', 'planned']
    if not np.isfinite(frame[numeric].to_numpy()).all() or frame.duplicated(keys).any():
        raise ValueError('Expected one finite paired prediction per city, task and model')
    if not frame.year.eq(CONFIG['year']).all() or not frame.city_id.eq(frame.city_id.astype(int)).all():
        raise ValueError('Unexpected year or invalid city ID')
    ids = sorted(frame.city_id.unique().astype(int))
    digest = hashlib.sha256(','.join(map(str, ids)).encode()).hexdigest()
    if len(ids) != CONFIG['city_count'] or digest != CONFIG['sorted_city_ids_sha256']:
        raise ValueError('City IDs differ from the 292-city planning package')
    if frame.city_name.isna().any() or frame.groupby('city_id').city_name.nunique().ne(1).any():
        raise ValueError('Missing or inconsistent city name')
    groups = frame.groupby(['task', 'model']).size().to_dict()
    expected = {(task, model): len(ids) for task in ('LST', 'TCI') for model in CONFIG[task.lower()]}
    if groups != expected:
        raise ValueError(f'Incomplete task/model coverage: {groups}')
    tci = frame.task.eq('TCI')
    if not frame.loc[tci, 'baseline'].gt(0).all():
        raise ValueError('TCI percentages require positive baseline predictions')
    if not frame.unit.eq(np.where(tci, '%', 'K')).all():
        raise ValueError('Unexpected unit')
    change = frame.planned - frame.baseline
    change.loc[tci] = 100 * change[tci] / frame.loc[tci, 'baseline']
    if 'change' in frame:
        np.testing.assert_allclose(frame.change, change, rtol=0, atol=1e-9)
    frame = frame.assign(change=change)
    return frame.sort_values(['task', 'model', 'city_id'])


def plot(frame, out):
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
                         'font.size': 10, 'axes.unicode_minus': True, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.linewidth': .9, 'axes.axisbelow': True})
    fig, axes = plt.subplots(1, 2, figsize=(8.95, 3.75))
    fig.subplots_adjust(left=.085, right=.983, bottom=.14, top=.885, wspace=.30)
    summary = []
    tci_labels = {'EUMP': 'EUMP', 'Swin-UNet + Ridge': 'Swin-Ridge', 'SeCo + Ridge': 'SeCo-Ridge'}
    for letter, task, ax, ylabel in zip('ab', ('LST', 'TCI'), axes,
            ('Predicted ΔLST (K)', 'Predicted ΔTCI (% of baseline)'), strict=True):
        models = list(tci_labels if task == 'TCI' else CONFIG['lst'])
        boxes = []
        annotations = []
        for model in models:
            vals = frame.loc[frame.task.eq(task) & frame.model.eq(model), 'change'].to_numpy()
            box = cbook.boxplot_stats(vals, whis=1.5)[0]
            boxes.append(box)
            decreased = int((vals < 0).sum())
            decreased_pct = 100 * decreased / len(vals)
            mean = f"{box['mean']:.2f}".replace('-', '−')
            annotations.append(f'mean = {mean}\n{decreased}/{len(vals)} ({decreased_pct:.0f}%)')
            summary.append(dict(task=task, model=model, n=len(vals), unit='K' if task == 'LST' else '%',
                    mean=box['mean'], median=box['med'], q25=box['q1'], q75=box['q3'],
                    whisker_low=box['whislo'], whisker_high=box['whishi'], decreased=decreased,
                    decreased_pct=decreased_pct))
        marks = ax.bxp(boxes, positions=[1, 2, 3], widths=.52, patch_artist=True, showfliers=False, showmeans=True,
                boxprops=dict(edgecolor=EDGE, lw=1), medianprops=dict(color=INK, lw=1.6),
                whiskerprops=dict(color=EDGE, lw=1), capprops=dict(color=EDGE, lw=1),
                meanprops=dict(marker='o', markersize=4.5, markeredgecolor=INK, markerfacecolor=INK))
        for box, color in zip(marks['boxes'], ['#c0ddfd', '#ecc091', '#ecc091'], strict=True):
            box.set_facecolor(color)
        lo = min(0., *(min(b['whislo'], b['mean']) for b in boxes))
        hi = max(0., *(max(b['whishi'], b['mean']) for b in boxes))
        span = hi - lo
        ax.set_ylim(lo - .34 * span, hi + .11 * span)
        ax.set_xlim(.48, 3.52)
        ax.grid(axis='y', color='#e4e4e4', linewidth=.7)
        ax.axhline(0, color='#768583', linestyle='--', lw=.9, zorder=1.8)
        for spine in ax.spines.values():
            spine.set_edgecolor(EDGE)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6, min_n_ticks=4))
        ax.tick_params(length=4.5, width=1)
        ax.set_xticks([1, 2, 3], [tci_labels[name] for name in models] if task == 'TCI' else models)
        ax.set_ylabel(ylabel, labelpad=6)
        ax.set_title(f"{task} (n={CONFIG['city_count']})", fontweight='bold', fontsize=12, pad=9)
        ax.text(-.145, 1.045, letter, transform=ax.transAxes, fontweight='bold', fontsize=14)
        trans = blended_transform_factory(ax.transData, ax.transAxes)
        for x, annotation in enumerate(annotations, 1):
            ax.text(x, .032, annotation, ha='center', va='bottom', transform=trans, color=EDGE,
                    fontsize=10, linespacing=1.55,
                    bbox=dict(facecolor='white', edgecolor='none', pad=.8))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'joint_transfer_all_292.jpg', dpi=450, facecolor='white',
                pil_kwargs={'quality': 95, 'subsampling': 0})
    plt.close(fig)
    pd.DataFrame(summary).to_csv(out / 'figure_summary.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=OUTPUTS / 'figure_city_data.csv')
    parser.add_argument('--output-dir', type=Path, default=OUTPUTS)
    args = parser.parse_args()
    plot(validate(pd.read_csv(args.input, float_precision='round_trip')), args.output_dir)
    print(f'Wrote the six-row summary and JPG to {args.output_dir}')


if __name__ == '__main__':
    main()
