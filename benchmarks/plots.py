"""Draw the plots of BENCHMARKS.md from the numbers in results/.

    python benchmarks/plots.py      (needs matplotlib)
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

from problems import KNOWN

matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / 'results'
INK, MUTED, GRID = '#191919', '#666666', '#e7e7e7'
COLORS = {'Python': MUTED, 'R (DecoFlex)': '#f47230', 'Go': '#00b894',
          'Rust': '#257de0'}
LABELS = {'medium_zeros': 'medium, 30% zeros',
          'medium_x_y_z': 'medium, X + Y + Z', 'tumors_x_y': 'tumors, X + Y'}

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 11,
    'font.sans-serif': ['Helvetica Neue', 'Arial', 'DejaVu Sans'],
    'text.color': INK, 'axes.labelcolor': MUTED, 'axes.edgecolor': '#c2c2c2',
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.grid': True,
    'axes.axisbelow': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'lines.solid_capstyle': 'round', 'svg.fonttype': 'none'})


def save(figure, name, title, subtitle):
    figure.suptitle(title, x=0.02, y=0.985, ha='left', va='top', fontsize=14,
                    fontweight='bold')
    height = figure.get_size_inches()[1]
    figure.text(0.02, 0.985 - 0.32 / height, subtitle, ha='left', va='top',
                color=MUTED)
    figure.savefig(RESULTS / name, dpi=160, facecolor='white')
    plt.close(figure)


def speedup(speed):
    seconds = speed['seconds']
    names = list(seconds['Python'])
    figure, axes = plt.subplots(figsize=(9, 4.9))
    rows = np.arange(len(names))[::-1]
    axes.axvline(1, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=1)
    axes.text(1, len(names) - 0.4, 'Python = 1x', color=MUTED, ha='center')
    for version in ('R (DecoFlex)', 'Go', 'Rust'):
        if version not in seconds:
            continue
        ratio = [seconds['Python'][n] / seconds[version][n] for n in names]
        axes.scatter(ratio, rows, s=110, color=COLORS[version], label=version,
                     edgecolor='white', linewidth=2, zorder=3)
        if version == 'Rust':
            for x, y in zip(ratio, rows):
                axes.annotate(f'{x:.1f}x', (x, y), (9, 0), va='center',
                              textcoords='offset points')
    axes.set_xscale('log')
    ticks = [0.5, 1, 2, 5, 10, 20, 40]
    axes.set_xticks(ticks, [f'{t:g}x' for t in ticks])
    axes.minorticks_off()
    axes.set_xlim(0.5, 45)
    axes.set_ylim(-0.6, len(names) - 0.5)
    axes.set_yticks(rows, [LABELS.get(n, n) for n in names], color=INK)
    axes.grid(axis='y', visible=False)
    axes.set_xlabel('Times faster than Python (log scale)')
    figure.legend(loc='lower right', ncols=3, frameon=False,
                  bbox_to_anchor=(0.985, 0.0), handletextpad=0.2)
    figure.subplots_adjust(left=0.18, right=0.97, top=0.8, bottom=0.17)
    save(figure, 'speedup.png', 'How much faster each version is than Python',
         'Median time of one call on all threads. Same problems, '
         'same results.')


def time_to_answer(accuracy):
    figure, axes = plt.subplots(figsize=(9, 5))
    for version, color in COLORS.items():
        runs = accuracy['exact'].get(version)
        if not runs:
            continue
        axes.plot([r['seconds'] for r in runs],
                  [r['mean_error'] for r in runs], color=color, linewidth=2,
                  marker='o', markersize=8, markeredgecolor='white',
                  markeredgewidth=1.5, label=version)
    axes.set_xscale('log')
    axes.set_yscale('log')
    axes.set_xticks([0.01, 0.1, 1, 10], ['0.01', '0.1', '1', '10'])
    axes.set_yticks([0.1, 0.01, 0.001], ['0.1', '0.01', '0.001'])
    axes.set_xlabel('Seconds (log scale)')
    axes.set_ylabel('Mean error of H (log scale)')
    axes.minorticks_off()
    axes.legend(frameon=False, loc='lower left')
    figure.subplots_adjust(left=0.1, right=0.97, top=0.84, bottom=0.12)
    steps = ', '.join(str(r['iterations']) for r in accuracy['exact']['Python'])
    save(figure, 'time_to_answer.png',
         'Every version reaches the same answer, at a different time',
         f'Error against the known H after {steps} iterations.')


def full_model(accuracy):
    shown = accuracy['full']['shown']
    figure, axes = plt.subplots(1, 4, figsize=(11, 3.7), sharex=True,
                                sharey=True)
    for panel, name in zip(axes, 'whab'):
        panel.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, dashes=(6, 4))
        panel.scatter(np.ravel(shown['known'][name]),
                      np.ravel(shown['found'][name]), s=18,
                      color=COLORS['Rust'], alpha=0.5, linewidth=0, zorder=3)
        panel.set_title(name.upper(), fontsize=11, color=INK)
        panel.set_aspect('equal')
        panel.set_xlabel('True value')
    axes[0].set_ylabel('Value found')
    figure.subplots_adjust(left=0.06, right=0.985, top=0.75, bottom=0.14,
                           wspace=0.12)
    save(figure, 'full_model.png',
         'All four factors are recovered from X, Y and Z',
         f'Simulated data with up to {shown["noise"]:.0%} noise on every '
         f'value, random start, nothing given. The dashed line is a perfect '
         f'result.')


def partial(accuracy):
    figure, panels = plt.subplots(1, 2, figsize=(10.5, 4.9), sharey=True)
    rows = np.arange(len(KNOWN))[::-1]
    titles = {'simulated': 'Simulated mixtures of four cell types',
              'lab': 'Rat tissues mixed in a lab'}
    scalings = {
        'no_scaling': ('W not scaled (default)', COLORS['Rust'], -9, 'right'),
        'partial_scaling': ('W scaled with "partial"', MUTED, 9, 'left')}
    for axes, (name, title) in zip(panels, titles.items()):
        for scaling, (label, color, shift, side) in scalings.items():
            shown = [(accuracy['partial'][name][case][scaling]['Python'], row)
                     for case, row in zip(KNOWN, rows)
                     if scaling in accuracy['partial'][name][case]]
            axes.scatter([e['h']['mean_error'] for e, _ in shown],
                         [row for _, row in shown], s=110, color=color,
                         edgecolor='white', linewidth=2, label=label,
                         zorder=3)
            for e, row in shown:
                axes.annotate(f'{e["h"]["mean_error"]:.3f}',
                              (e['h']['mean_error'], row), (shift, 0),
                              va='center', ha=side,
                              textcoords='offset points')
        axes.set_xscale('log')
        ticks = [0.001, 0.01, 0.1, 1]
        axes.set_xticks(ticks, [f'{t:g}' for t in ticks])
        axes.minorticks_off()
        axes.set_xlim(0.0003, 2.5)
        axes.set_ylim(-0.6, len(KNOWN) - 0.4)
        axes.set_yticks(rows, KNOWN.values(), color=INK)
        axes.grid(axis='y', visible=False)
        axes.set_title(title, fontsize=11, color=INK)
        axes.set_xlabel('Mean error of the unknown part of H (log scale)')
    panels[0].legend(*panels[0].get_legend_handles_labels(), frameon=False,
                     loc='upper left', bbox_to_anchor=(-0.02, -0.14), ncols=2,
                     handletextpad=0.2)
    figure.subplots_adjust(left=0.2, right=0.985, top=0.77, bottom=0.2,
                           wspace=0.08)
    save(figure, 'partial.png',
         'What it helps to know beforehand',
         'X, Y and Z are factorized together, with part of W or H given. '
         'Best of 12 random starts.')


def lab(accuracy):
    shown = accuracy['lab']['shown']
    figure, axes = plt.subplots(1, 3, figsize=(9, 4), sharex=True,
                                sharey=True)
    for panel, tissue, known, found in zip(axes, shown['tissues'],
                                           shown['known'], shown['found']):
        panel.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, dashes=(6, 4))
        panel.scatter(known, found, s=70, color=COLORS['Rust'], alpha=0.6,
                      edgecolor='white', linewidth=1, zorder=3)
        panel.set_title(tissue, fontsize=11, color=INK)
        panel.set_aspect('equal')
        panel.set_xlabel('Proportion mixed in the lab')
    axes[0].set_ylabel('Proportion found')
    figure.subplots_adjust(left=0.08, right=0.985, top=0.76, bottom=0.13,
                           wspace=0.12)
    save(figure, 'lab_mixtures.png',
         'Real mixtures: close to the known proportions',
         '33 lab mixtures of rat liver, brain and lung (GSE19830). The '
         'dashed line is a perfect result.')


if __name__ == '__main__':
    speedup(json.loads((RESULTS / 'speed.json').read_text()))
    accuracy = json.loads((RESULTS / 'accuracy.json').read_text())
    time_to_answer(accuracy)
    full_model(accuracy)
    partial(accuracy)
    lab(accuracy)
