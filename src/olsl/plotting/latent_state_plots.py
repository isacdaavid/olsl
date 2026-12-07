"""General-purpose plots for latent-state learning models.

The module deliberately exposes only three public plotting functions:

``plot_quantity``
    Overlay all vector components (for example, cue-specific associative
    strengths) as lines. If a latent-state axis is supplied, create one
    vertically stacked subplot per state.

``plot_beliefs_heatmap``
    Plot posterior beliefs with latent states on the y-axis and trials on
    the x-axis. A stack of conditions/cases can be supplied as well.

``plot_cue_schedule``
    Plot cue presence as a categorical grid, using the Selenized regular
    accent palette in a fixed cue order.

Input arrays are intentionally passed directly rather than extracting
specific keys from a simulation ``results`` dictionary. This keeps the
plotting functions reusable for associative strengths, expected reward,
prediction error, and future model quantities alike.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from .style import (
    SELENIZED,
    LINE_ALPHA,
    LINE_W,
    FONT_SIZE_LABEL,
    pretty_axes,
    save,
)


# The requested order is deliberate and is used for both cue-schedule rows
# and cue/vector-component trajectories. It differs from style.CUE_COLORS.
CUE_PALETTE = (
    SELENIZED['blue'],
    SELENIZED['red'],
    SELENIZED['green'],
    SELENIZED['yellow'],
    SELENIZED['magenta'],
    SELENIZED['cyan'],
    SELENIZED['orange'],
    SELENIZED['violet'],
)
BELIEF_COLOR = SELENIZED['fg_1']


def _save(fig, output_path):
    """Create the destination directory, save the figure, and return its path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save(fig, path)
    return path


def _palette_colors(n_items):
    """Return colors in the requested cue order, cycling after eight items."""
    return [CUE_PALETTE[i % len(CUE_PALETTE)] for i in range(n_items)]


def _normalise_axis(axis, ndim, name):
    """Resolve a possibly negative array axis and validate its range."""
    axis = int(axis)
    if axis < 0:
        axis += ndim
    if not 0 <= axis < ndim:
        raise ValueError(f'{name}={axis} is out of bounds for an array with {ndim} dimensions')
    return axis


def _normalise_quantity(data, time_axis=0, state_axis=None):
    """Return quantity data as ``(time, states, components)``.

    All dimensions other than time and (optionally) state are flattened into
    vector components. ``time_axis`` and ``state_axis`` refer to axes in the
    input array, before any axis movement.
    """
    values = np.asarray(data)
    if values.ndim == 0:
        raise ValueError('data must contain a time dimension')

    time_axis = _normalise_axis(time_axis, values.ndim, 'time_axis')
    if state_axis is None:
        moved = np.moveaxis(values, time_axis, 0)
        return moved.reshape(moved.shape[0], 1, -1)

    state_axis = _normalise_axis(state_axis, values.ndim, 'state_axis')
    if state_axis == time_axis:
        raise ValueError('time_axis and state_axis must refer to different axes')

    moved = np.moveaxis(values, (time_axis, state_axis), (0, 1))
    return moved.reshape(moved.shape[0], moved.shape[1], -1)


def plot_quantity(
    data,
    output_path,
    *,
    component_labels=None,
    state_labels=None,
    time_axis=0,
    state_axis=None,
    x=None,
    xlabel='Trial',
    ylabel='Value',
    title=None,
    xlim=None,
    ylim=None,
    xticks=None,
    legend=True,
    legend_columns=None,
    sharey=True,
    width=9,
    state_height=2.5,
):
    """Plot all vector components as lines, with one subplot per latent state.

    Parameters
    ----------
    data : array-like
        Time series. With no state axis, shape is ``(time, components...)``.
        With a state axis, the state dimension is separated and every other
        non-time dimension is flattened into plotted components. The common
        latent-state layout is ``(time, states, cues)``.
    output_path : path-like
        Filename for the saved figure.
    component_labels : sequence of str, optional
        One label per plotted component. These are commonly cue names. If
        omitted, generic ``Component N`` labels are generated.
    state_labels : sequence of str, optional
        One subplot label per latent state. Defaults to ``State N``.
    time_axis, state_axis : int
        Axes in the original ``data`` array. ``state_axis=None`` means that
        all non-time dimensions are plotted together in a single subplot.
    x : array-like, optional
        X coordinates. Defaults to trials numbered from 1.
    sharey : bool
        Share the y-axis scale across state subplots for direct comparison.

    Notes
    -----
    If a model quantity is stored in flattened columns, reshape it to
    ``(time, states, components)`` using the model's actual storage order
    before passing it here. The plotting function does not assume how the
    model interleaves state and cue dimensions.

    Colors follow ``CUE_PALETTE`` in component order and are reused
    consistently across all state subplots. Line transparency is taken
    directly from ``style.LINE_ALPHA`` to make overlapping curves legible.
    """
    values = _normalise_quantity(data, time_axis=time_axis,
                                 state_axis=state_axis)
    n_time, n_states, n_components = values.shape

    if n_time == 0 or n_components == 0 or n_states == 0:
        raise ValueError('data must have non-empty time, state, and component dimensions')

    has_component_labels = component_labels is not None
    if component_labels is None:
        component_labels = [f'Component {i + 1}' for i in range(n_components)]
    else:
        component_labels = list(component_labels)
    if len(component_labels) != n_components:
        raise ValueError(
            f'expected {n_components} component_labels, got {len(component_labels)}'
        )

    show_state_labels = state_axis is not None or state_labels is not None
    if state_labels is None:
        state_labels = [f'State {i + 1}' for i in range(n_states)]
    else:
        state_labels = list(state_labels)
    if len(state_labels) != n_states:
        raise ValueError(f'expected {n_states} state_labels, got {len(state_labels)}')

    if x is None:
        x_values = np.arange(1, n_time + 1)
    else:
        x_values = np.asarray(x)
        if x_values.ndim != 1 or len(x_values) != n_time:
            raise ValueError(f'x must be one-dimensional with {n_time} values')

    colors = _palette_colors(n_components)
    fig, axes = plt.subplots(
        n_states, 1,
        figsize=(width, max(2.6, state_height * n_states)),
        sharex=True,
        sharey=sharey,
        squeeze=False,
    )
    axes = axes[:, 0]

    for state_idx, ax in enumerate(axes):
        for component_idx, (label, color) in enumerate(zip(component_labels, colors)):
            ax.plot(
                x_values,
                values[:, state_idx, component_idx],
                color=color,
                linewidth=LINE_W,
                alpha=LINE_ALPHA,
                label=label,
            )
        pretty_axes(ax, xlim=xlim, ylim=ylim, xticks=xticks)
        if show_state_labels:
            ax.set_title(state_labels[state_idx], loc='left', fontsize=FONT_SIZE_LABEL)

    axes[-1].set_xlabel(xlabel, fontweight='bold', fontsize=FONT_SIZE_LABEL)
    fig.supylabel(ylabel, fontweight='bold', fontsize=FONT_SIZE_LABEL)

    if title:
        fig.suptitle(title, fontsize=FONT_SIZE_LABEL, fontweight='bold', y=0.995)

    show_legend = legend and (n_components > 1 or component_labels is not None)
    if show_legend:
        handles = [
            Line2D([], [], color=color, linewidth=LINE_W, alpha=LINE_ALPHA,
                   label=label)
            for label, color in zip(component_labels, colors)
        ]
        ncols = legend_columns or min(n_components, 4)
        fig.legend(
            handles=handles,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.965 if title else 0.995),
            ncol=ncols,
            frameon=False,
            fontsize=10,
        )
        top = 0.88 if title else 0.91
    else:
        top = 0.93 if title else 1.0

    fig.tight_layout(rect=(0.04, 0.02, 1.0, top))
    return _save(fig, output_path)


def _belief_arrays(beliefs, drop_initial):
    """Convert a belief matrix or stack to a list of two-dimensional panels."""
    values = np.asarray(beliefs, dtype=float)
    if values.ndim == 2:
        arrays = [values]
    elif values.ndim == 3:
        arrays = [values[i] for i in range(values.shape[0])]
    else:
        raise ValueError('beliefs must have shape (time, states) or (panels, time, states)')

    for i, panel in enumerate(arrays):
        if panel.shape[0] == 0 or panel.shape[1] == 0:
            raise ValueError(f'belief panel {i} must not be empty')
        if drop_initial:
            if panel.shape[0] < 2:
                raise ValueError('cannot drop the initial row from a one-row belief array')
            arrays[i] = panel[1:, :]
    return arrays


def _count_used_states(panels, threshold):
    """Keep the prefix through the highest state active above ``threshold``."""
    n_columns = min(panel.shape[1] for panel in panels)
    active = np.zeros(n_columns, dtype=bool)
    for panel in panels:
        # A state is active if any finite belief value exceeds the threshold.
        active |= np.any(np.isfinite(panel[:, :n_columns]) &
                         (panel[:, :n_columns] > threshold), axis=0)
    active_indices = np.flatnonzero(active)
    return int(active_indices[-1] + 1) if active_indices.size else 1


def _draw_belief_panel(ax, beliefs, cmap, *, split_at=None, gap_width=20,
                       xlim=None, xticks=None, xticklabels=None,
                       show_xlabel=True):
    """Draw one belief matrix and return its image handle for the colorbar."""
    n_states, n_trials = beliefs.shape[1], beliefs.shape[0]
    extent_y = (0.5, n_states + 0.5)

    if split_at is None:
        image = ax.imshow(
            beliefs.T,
            aspect='auto',
            origin='lower',
            extent=(0.5, n_trials + 0.5, *extent_y),
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            interpolation='nearest',
        )
        default_xlim = (0.5, n_trials + 0.5)
    else:
        if not 0 < split_at < n_trials:
            raise ValueError('split_at must be between 1 and the number of trials - 1')
        left = beliefs[:split_at].T
        right = beliefs[split_at:].T
        image = ax.imshow(
            left,
            aspect='auto',
            origin='lower',
            extent=(0.5, split_at + 0.5, *extent_y),
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            interpolation='nearest',
        )
        if right.shape[1]:
            right_start = split_at + gap_width + 0.5
            ax.imshow(
                right,
                aspect='auto',
                origin='lower',
                extent=(right_start, right_start + right.shape[1], *extent_y),
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                interpolation='nearest',
            )
        default_xlim = (0.0, n_trials + gap_width + 0.5)

    ax.set_yticks(np.arange(1, n_states + 1))
    ax.set_yticklabels([str(i) for i in range(1, n_states + 1)])
    pretty_axes(ax, xlim=default_xlim if xlim is None else xlim, xticks=xticks)

    if xticklabels is not None and xticks is not None:
        ax.set_xticklabels(xticklabels)
    if show_xlabel:
        ax.set_xlabel('Trial', fontweight='bold', fontsize=FONT_SIZE_LABEL)
    else:
        ax.tick_params(labelbottom=False)
    return image


def plot_beliefs_heatmap(
    beliefs,
    output_path,
    *,
    panel_labels=None,
    drop_initial=True,
    used_only=True,
    threshold=1e-3,
    split_at=None,
    gap_width=20,
    xlim=None,
    xticks=None,
    xticklabels=None,
    title=None,
    width=9,
    row_height=2.0,
    colorbar_label='Belief',
):
    """Plot posterior beliefs as one or more vertically stacked heatmaps.

    Parameters
    ----------
    beliefs : array-like or sequence of arrays
        A single ``(time, states)`` matrix, a stacked
        ``(panels, time, states)`` array, or a sequence of such matrices.
        The default ``drop_initial=True`` omits row zero, matching the
        ``LSB[1:, :]`` convention in the existing simulation plots.
    panel_labels : sequence of str, optional
        Labels for stacked conditions/cases. A single matrix may have one
        label; otherwise labels default to ``Panel N``.
    used_only : bool
        If True, omit trailing state columns that never exceed ``threshold``.
        State columns are kept as a prefix, so intermediate unused states
        do not cause later state indices to be hidden.
    split_at, gap_width : int
        Optionally insert a visual x-axis gap after ``split_at`` trials.
        For spontaneous-recovery-style plots, ``split_at=40`` and
        ``gap_width=20`` reproduce the former 40-trial / 20-unit gap.
    """
    panels = _belief_arrays(beliefs, drop_initial=drop_initial)
    n_trials = {panel.shape[0] for panel in panels}
    if len(n_trials) != 1:
        raise ValueError('all belief panels must have the same number of trials')
    n_state_dims = {panel.shape[1] for panel in panels}
    if len(n_state_dims) != 1:
        raise ValueError('all belief panels must have the same number of state columns')

    if panel_labels is None:
        panel_labels = [f'Panel {i + 1}' for i in range(len(panels))]
    else:
        panel_labels = list(panel_labels)
    if len(panel_labels) != len(panels):
        raise ValueError(f'expected {len(panels)} panel_labels, got {len(panel_labels)}')

    n_states = _count_used_states(panels, threshold) if used_only else panels[0].shape[1]
    panels = [panel[:, :n_states] for panel in panels]

    cmap = LinearSegmentedColormap.from_list(
        'belief_fg1', ['white', BELIEF_COLOR]
    )
    n_panels = len(panels)
    fig = plt.figure(figsize=(width, max(2.5, row_height * n_panels)))
    grid = fig.add_gridspec(
        n_panels, 2,
        width_ratios=(1, 0.035),
        left=0.10,
        right=0.91,
        bottom=0.12,
        top=0.89 if title else 0.95,
        hspace=0.32,
        wspace=0.08,
    )
    axes = []
    image = None
    for i, (panel, label) in enumerate(zip(panels, panel_labels)):
        ax = fig.add_subplot(grid[i, 0], sharex=axes[0] if axes else None)
        axes.append(ax)
        image = _draw_belief_panel(
            ax, panel, cmap,
            split_at=split_at,
            gap_width=gap_width,
            xlim=xlim,
            xticks=xticks,
            xticklabels=xticklabels,
            show_xlabel=(i == n_panels - 1),
        )
        ax.set_title(label, loc='left', fontsize=FONT_SIZE_LABEL)

    # A single shared colorbar is appropriate because every panel uses the
    # same neutral colormap and the same probability range [0, 1].
    colorbar_ax = fig.add_subplot(grid[:, 1])
    cbar = fig.colorbar(image, cax=colorbar_ax)
    cbar.set_label(colorbar_label, fontweight='bold', fontsize=FONT_SIZE_LABEL)
    cbar.ax.tick_params(labelsize=14)
    fig.text(
        0.025, 0.5, 'Latent state', rotation=90, va='center', ha='center',
        fontweight='bold', fontsize=FONT_SIZE_LABEL,
    )
    if title:
        fig.suptitle(title, fontsize=FONT_SIZE_LABEL, fontweight='bold', y=0.98)
    return _save(fig, output_path)


def plot_cue_schedule(
    schedule,
    cue_labels,
    output_path,
    *,
    trial_order=None,
    title=None,
    xticks=None,
    xlabel='Trial',
    alpha=0.75,
    width=12,
    height=3.2,
):
    """Plot cue presence as a row-by-trial heatmap.

    Parameters
    ----------
    schedule : array-like, shape (trials, cues) or (patterns, cues)
        Nonzero values indicate cue presence. When ``trial_order`` is
        supplied, ``schedule`` is interpreted as a table of cue patterns;
        each one-based entry in ``trial_order`` selects the pattern for that
        trial. Without ``trial_order``, rows are already in trial order.
    cue_labels : sequence of str
        Cue names, in the same order as the schedule columns. Cue colors are
        assigned automatically using blue, red, green, yellow, magenta, cyan,
        orange, and violet.
    output_path : path-like
        Filename for the saved figure.
    """
    values = np.asarray(schedule)
    labels = list(cue_labels)
    if values.ndim != 2:
        raise ValueError('schedule must be a two-dimensional (patterns/trials, cues) array')
    if values.shape[1] < len(labels):
        raise ValueError(
            f'schedule has {values.shape[1]} cue columns, but {len(labels)} labels were given'
        )
    values = values[:, :len(labels)]

    if trial_order is not None:
        order = np.asarray(trial_order, dtype=int)
        if order.ndim != 1:
            raise ValueError('trial_order must be one-dimensional')
        if order.size and (order.min() < 1 or order.max() > values.shape[0]):
            raise ValueError('trial_order contains an invalid one-based pattern index')
        values = values[order - 1]

    n_trials, n_cues = values.shape
    if n_trials == 0 or n_cues == 0:
        raise ValueError('schedule must contain at least one trial and one cue')

    colors = _palette_colors(n_cues)
    patches = []
    patch_colors = []
    for cue_idx, color in enumerate(colors):
        present_trials = np.flatnonzero(values[:, cue_idx] > 0)
        for trial_idx in present_trials:
            patches.append(Rectangle((trial_idx + 0.5, cue_idx + 0.5), 1, 1))
            patch_colors.append(color)

    fig, ax = plt.subplots(figsize=(width, height))
    if patches:
        collection = PatchCollection(
            patches,
            facecolor=patch_colors,
            edgecolor='none',
            alpha=alpha,
        )
        ax.add_collection(collection)

    ax.set_xlim(0.5, n_trials + 0.5)
    ax.set_ylim(0.5, n_cues + 0.5)
    ax.set_yticks(np.arange(1, n_cues + 1))
    ax.set_yticklabels(labels)
    if xticks is None:
        xticks = [tick for tick in (20, 40, 60) if tick <= n_trials]
    ax.set_xticks(xticks)
    ax.set_xlabel(xlabel, fontweight='bold', fontsize=FONT_SIZE_LABEL)
    ax.tick_params(labelsize=14)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=FONT_SIZE_LABEL, y=0.99)

    legend_handles = [
        Patch(facecolor=color, edgecolor='none', alpha=alpha, label=label)
        for label, color in zip(labels, colors)
    ]
    fig.legend(
        handles=legend_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.94 if title else 0.98),
        ncol=min(n_cues, 8),
        fontsize=10,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.08, right=0.99, bottom=0.18,
        top=0.80 if title else 0.84,
    )
    return _save(fig, output_path)


__all__ = [
    'CUE_PALETTE',
    'BELIEF_COLOR',
    'plot_quantity',
    'plot_beliefs_heatmap',
    'plot_cue_schedule',
]
