# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Standard plots of a Result1D. Needs matplotlib."""
from __future__ import annotations

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError as e:
    raise ImportError('plotting needs matplotlib: pip install "a-settlement[plot]"') from e

_BLUE, _ORANGE, _GREY = "#257de0", "#d8590f", "#666666"


def _tidy(ax):
    ax.grid(color="#e4e4e4", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_settlement(result, first_day):
    if not 0 < first_day < result.times[-1]:
        raise ValueError("first_day must be positive and before the end of the calculation")
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(8, 7), height_ratios=[1, 1.8], layout="constrained")

    # Fill height on the left and load on the right, with their zeros at the same height. The two often have the same
    # shape, so the height is an area with some more headroom; otherwise the lines would cover each other.
    right = top.twinx()
    area = top.fill_between(result.times, result.fill_height, color=_BLUE, alpha=0.2, linewidth=0)
    height, = top.plot(result.times, result.fill_height, color=_BLUE, linewidth=2)
    load, = right.plot(result.times, result.surface_load, color=_ORANGE, linewidth=2)
    low, high = min(0.0, result.surface_load.min()), max(0.0, result.surface_load.max()) or 1.0
    room = 1.3 * (result.fill_height.max() or 1.0)
    right.set_ylim(1.05 * low, 1.05 * high)
    top.set_ylim(low / high * room, room)
    top.set_ylabel("Fill height [m]")
    right.set_ylabel("Load at ground level [kPa]")
    top.legend([(area, height), load], ["fill height (left)", "load at ground level (right)"], loc="lower center",
               bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)

    bottom.plot(result.times, result.settlement, color=_BLUE, linewidth=2)
    bottom.set_ylabel("Settlement [m]")
    bottom.invert_yaxis()
    if result.settlement.min() > -0.005 * abs(result.settlement).max():  # 0 at the top, unless the ground really heaves
        bottom.set_ylim(top=0)
    bottom.set_xscale("log")
    bottom.set_xlim(first_day, result.times[-1])
    bottom.xaxis.set_major_formatter(lambda t, _: f"{t:g}")
    bottom.set_xlabel("Time [days]")
    for ax in (top, bottom):
        _tidy(ax)
        ax.grid(which="minor", axis="x", color="#efefef", linewidth=0.6)
    right.spines[["top", "left"]].set_visible(False)

    # The time axis lies on top of the settlement, at ground level
    bottom.xaxis.tick_top()
    bottom.xaxis.set_label_position("top")
    bottom.spines["top"].set_visible(True)
    bottom.spines["bottom"].set_visible(False)
    fig.align_ylabels([top, bottom])
    return fig


def _per_layer(result, values):
    """Extends the outer cells of a layer to its edges, so that the strain jumps at a boundary instead of sloping."""
    layer, half = np.array(result.cell_layers), result.cell_sizes / 2
    first, last = np.r_[True, np.diff(layer) > 0], np.r_[np.diff(layer) > 0, True]
    levels = np.r_[result.levels[first] + half[first], result.levels, result.levels[last] - half[last]]
    order = np.lexsort((np.r_[np.zeros(first.sum()), np.ones(len(layer)), 2 * np.ones(last.sum())],
                        np.r_[layer[first], layer, layer[last]]))
    return np.r_[values[first], values, values[last]][order], levels[order]


def plot_depth(result, times):
    ground = result.levels[0] + result.cell_sizes[0] / 2
    last = np.r_[np.diff(result.cell_layers) > 0, True]  # lowest cell of every layer
    bottoms = (result.levels - result.cell_sizes / 2)[last]
    names = [result.layers[i].soil.name for i in np.array(result.cell_layers)[last]]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 6), layout="constrained")
    axes[1].plot(result.initial_stress, result.levels, color=_GREY, linewidth=1.5, linestyle="--", label="initial")
    colors = plt.get_cmap("Blues")(np.linspace(0.4, 1, len(times))) if len(times) > 1 else [_BLUE]  # later is darker
    for ax, values, label in zip(axes, (result.excess_pressure, result.effective_stress, 100 * result.strain),
                                 ("Excess pore pressure [kPa]", "Effective stress [kPa]", "Strain [%]")):
        rows = np.array([result._at(values, time) for time in times])
        for time, row, color in zip(times, rows, colors):
            x, levels = _per_layer(result, row) if ax is axes[2] else (row, result.levels)
            ax.plot(x, levels, color=color, linewidth=2, label=f"day {time:g}")
        for bottom in bottoms[:-1]:
            ax.axhline(bottom, color=_GREY, linewidth=0.8)
        ax.set_xlabel(label)
        if rows.min() > -0.005 * abs(rows).max():  # start at 0, unless there are real negative values
            ax.set_xlim(left=0)
        _tidy(ax)
    axes[0].set_ylabel("Level [m]")
    axes[0].set_ylim(bottoms[-1], ground)
    for top, bottom, name in zip([ground, *bottoms], bottoms, names):
        if top - bottom > 0.03 * (ground - bottoms[-1]):  # no room for the name of a thin layer
            axes[2].annotate(name, (1.02, (top + bottom) / 2), xycoords=("axes fraction", "data"),
                             va="center", color=_GREY)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=min(6, len(labels)), frameon=False)
    return fig
