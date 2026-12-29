"""Generic plotting functions for olsl tasks and models.

Core functions take plottable numpy arrays; model/task classes own the
extraction and reshaping via their own frontend methods.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from olsl.plotting.style import (
    SELENIZED,
    LINE_W,
    LINE_ALPHA,
    FONT_SIZE_LABEL,
    pretty_axes,
)


CUE_PALETTE = (
    SELENIZED["blue"],
    SELENIZED["red"],
    SELENIZED["green"],
    SELENIZED["yellow"],
    SELENIZED["magenta"],
    SELENIZED["cyan"],
    SELENIZED["orange"],
    SELENIZED["violet"],
)
BELIEF_COLOR = SELENIZED["fg_1"]


def _palette(n: int) -> list[str]:
    """Return ``n`` colors from :data:`CUE_PALETTE`, cycling if needed."""
    return [CUE_PALETTE[i % len(CUE_PALETTE)] for i in range(n)]


def _maybe_save(fig, path) -> None:
    """Save ``fig`` to ``path`` when given, creating parent directories."""
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight")


def pad_ragged(values, *, fill=np.nan) -> np.ndarray:
    """Stack a list of arrays into a dense array, padding the last axis.

    Each entry is converted with ``np.asarray``.  All entries must agree
    on every axis except the last, which is padded to the maximum size
    across entries using ``fill``.  A list of scalars is returned as a
    1-D array without padding.

    Args:
        values: Non-empty list of arrays (or scalars) sharing all axes
            except the last.
        fill: Padding value.  Defaults to ``np.nan``; use ``0.0`` for
            belief vectors whose padding must preserve a sum-to-1 row.

    Returns:
        Dense array of shape ``(len(values), *prefix, max_last)``, or a
        1-D array if ``values`` is a list of scalars.

    Raises:
        ValueError: If ``values`` is empty, if entries disagree on
            non-padding axes, or if they have mixed ranks.
    """
    if not values:
        raise ValueError("pad_ragged requires a non-empty list")
    arrays = [np.asarray(v) for v in values]

    if all(a.ndim == 0 for a in arrays):
        return np.array([float(a) for a in arrays], dtype=float)

    ndims = {a.ndim for a in arrays}
    if len(ndims) != 1:
        raise ValueError(f"inconsistent ndim across entries: {sorted(ndims)}")
    ndim = ndims.pop()

    prefix = arrays[0].shape[:-1]
    for i, a in enumerate(arrays):
        if a.shape[:-1] != prefix:
            raise ValueError(
                f"entry {i} has shape {a.shape}; non-padding axes must "
                f"match {prefix}"
            )

    max_last = max(a.shape[-1] for a in arrays)
    out = np.full((len(arrays), *prefix, max_last), fill, dtype=float)
    for i, a in enumerate(arrays):
        out[i, ..., : a.shape[-1]] = a
    return out


def belief_cmap() -> LinearSegmentedColormap:
    """Return the white-to-fg_1 colormap used for belief heatmaps."""
    return LinearSegmentedColormap.from_list(
        "belief", ["white", BELIEF_COLOR]
    )


def _draw_lines(ax, values, x_vals, labels, colors, drawstyle,
                shade_ranges):
    """Draw one panel of lines on ``ax`` (atomic; no figure/legend/labels)."""
    if shade_ranges:
        for start, end in shade_ranges:
            ax.axvspan(start, end, alpha=0.15, color="gray", zorder=0)
    for i, (label, color) in enumerate(zip(labels, colors)):
        ax.plot(
            x_vals,
            values[:, i],
            color=color,
            linewidth=LINE_W,
            alpha=LINE_ALPHA,
            label=label,
            drawstyle=drawstyle,
        )


def lines(
    data,
    *,
    labels=None,
    x=None,
    xlabel="Trial",
    ylabel="Value",
    title=None,
    xlim=None,
    ylim=None,
    xticks=None,
    legend=True,
    legend_columns=None,
    drawstyle="default",
    shade_ranges=None,
    path=None,
    width=9,
    height=3,
):
    """Plot a 2-D time series as lines in a single panel.

    Args:
        data: ``(n_time, n_components)`` or ``(n_time,)`` array.
        labels: Names for each component. Defaults to
            ``Component N``.
        x: Optional 1-D x-coordinates; defaults to ``1..n_time``.
        xlabel, ylabel: Axis labels.
        title: Optional panel title.
        xlim, ylim: Axis limits.
        xticks: Explicit x-axis ticks.
        legend: Show a legend when ``n_components > 1``.
        legend_columns: Number of legend columns.
        drawstyle: Matplotlib line draw style. Use ``'steps-post'`` for
            step-function data such as cue presence.
        shade_ranges: Optional list of ``(start, end)`` x-coordinate
            spans to shade (e.g. context-change epochs).
        path: If given, save the figure here.
        width, height: Figure size in inches.

    Returns:
        The matplotlib ``Figure``.
    """
    values = np.asarray(data, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError(f"data must be 1-D or 2-D; got shape {values.shape}")
    n_time, n_components = values.shape
    if n_time == 0 or n_components == 0:
        raise ValueError("data has empty time or component axis")

    if labels is None:
        labels = [f"Component {i + 1}" for i in range(n_components)]
    else:
        labels = list(labels)
        if len(labels) != n_components:
            raise ValueError(
                f"labels has {len(labels)} entries; "
                f"expected {n_components}"
            )

    if x is None:
        x_vals = np.arange(1, n_time + 1, dtype=float)
    else:
        x_vals = np.asarray(x, dtype=float)
        if x_vals.ndim != 1 or len(x_vals) != n_time:
            raise ValueError(
                f"x must be 1-D with {n_time} entries; got shape "
                f"{x_vals.shape}"
            )

    colors = _palette(n_components)
    fig, ax = plt.subplots(figsize=(width, height))

    _draw_lines(
        ax, values, x_vals, labels, colors, drawstyle, shade_ranges
    )

    pretty_axes(ax, xlim=xlim, ylim=ylim, xticks=xticks)
    ax.set_xlabel(xlabel, fontweight="bold", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(ylabel, fontweight="bold", fontsize=FONT_SIZE_LABEL)
    if title:
        ax.set_title(title, fontweight="bold", fontsize=FONT_SIZE_LABEL)

    if legend and n_components > 1:
        ax.legend(
            loc="best",
            frameon=False,
            fontsize=10,
            ncol=legend_columns or min(n_components, 4),
        )

    fig.tight_layout()
    _maybe_save(fig, path)
    return fig


def panel_lines(
    data,
    *,
    panel_labels=None,
    sharey=True,
    legend=True,
    legend_columns=None,
    title=None,
    path=None,
    width=9,
    panel_height=2.5,
    **line_kwargs,
):
    """Plot a 3-D array as N paneled line panels sharing time.

    Each panel is rendered with the same drawing rules as :func:`lines`.
    A single figure-level legend, x-label (bottom panel only) and
    y-label (left edge only) keep the figure readable.

    Args:
        data: ``(n_panels, n_time, n_components)`` array.
        panel_labels: One label per panel. Defaults to ``Panel N``.
        sharey: Share the y-axis across panels.
        legend: Draw a single figure-level legend.
        legend_columns: Number of legend columns.
        title: Figure-level suptitle.
        path: If given, save the figure here.
        width: Figure width in inches.
        panel_height: Height of each panel in inches.
        **line_kwargs: Forwarded to the per-panel draw: ``labels``,
            ``x``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``, ``xticks``,
            ``drawstyle``, ``shade_ranges``.

    Returns:
        The matplotlib ``Figure``.
    """
    values = np.asarray(data, dtype=float)
    if values.ndim != 3:
        raise ValueError(
            f"data must be 3-D (panels, time, components); got "
            f"{values.shape}"
        )
    n_panels, n_time, n_components = values.shape
    if n_panels == 0 or n_time == 0 or n_components == 0:
        raise ValueError("data has empty panel, time, or component axis")

    if panel_labels is None:
        panel_labels = [f"Panel {i + 1}" for i in range(n_panels)]
    else:
        panel_labels = list(panel_labels)
        if len(panel_labels) != n_panels:
            raise ValueError(
                f"panel_labels has {len(panel_labels)} entries; expected "
                f"{n_panels}"
            )

    x = line_kwargs.pop("x", None)
    xlabel = line_kwargs.pop("xlabel", "Trial")
    ylabel = line_kwargs.pop("ylabel", "Value")
    xlim = line_kwargs.pop("xlim", None)
    ylim = line_kwargs.pop("ylim", None)
    xticks = line_kwargs.pop("xticks", None)
    drawstyle = line_kwargs.pop("drawstyle", "default")
    shade_ranges = line_kwargs.pop("shade_ranges", None)
    labels = line_kwargs.pop("labels", None)

    if labels is None:
        labels = [f"Component {i + 1}" for i in range(n_components)]
    else:
        labels = list(labels)
        if len(labels) != n_components:
            raise ValueError(
                f"labels has {len(labels)} entries; "
                f"expected {n_components}"
            )

    if x is None:
        x_vals = np.arange(1, n_time + 1, dtype=float)
    else:
        x_vals = np.asarray(x, dtype=float)

    colors = _palette(n_components)
    fig, axes = plt.subplots(
        n_panels, 1,
        figsize=(width, panel_height * n_panels),
        sharex=True,
        sharey=sharey,
        squeeze=False,
    )
    axes = axes[:, 0]

    for i, ax in enumerate(axes):
        _draw_lines(
            ax, values[i], x_vals, labels, colors,
            drawstyle, shade_ranges,
        )
        pretty_axes(ax, xlim=xlim, ylim=ylim, xticks=xticks)
        ax.set_title(
            panel_labels[i], loc="left",
            fontweight="bold", fontsize=FONT_SIZE_LABEL * 0.7,
        )

    axes[-1].set_xlabel(xlabel, fontweight="bold", fontsize=FONT_SIZE_LABEL)
    fig.supylabel(ylabel, fontweight="bold", fontsize=FONT_SIZE_LABEL)

    if title:
        fig.suptitle(
            title, fontweight="bold", fontsize=FONT_SIZE_LABEL, y=0.995
        )

    if legend and n_components > 1:
        handles = [
            Line2D([], [], color=c, linewidth=LINE_W, alpha=LINE_ALPHA,
                   label=lab)
            for lab, c in zip(labels, colors)
        ]
        ncol = legend_columns or min(n_components, 4)
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.965 if title else 0.995),
            ncol=ncol,
            frameon=False,
            fontsize=10,
        )
        top = 0.88 if title else 0.91
    else:
        top = 0.93 if title else 1.0

    fig.tight_layout(rect=(0.04, 0.02, 1.0, top))
    _maybe_save(fig, path)
    return fig


def _draw_heatmap(ax, values, *, labels, cmap, vmin, vmax, xticks,
                  shade_ranges):
    """Draw one heatmap panel on ``ax``; return the ``AxesImage``."""
    n_time, n_rows = values.shape
    im = ax.imshow(
        values.T,
        aspect="auto",
        origin="lower",
        extent=(0.5, n_time + 0.5, 0.5, n_rows + 0.5),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    if shade_ranges:
        for start, end in shade_ranges:
            ax.axvspan(start, end, alpha=0.15, color="gray", zorder=2)
    ax.set_yticks(np.arange(1, n_rows + 1))
    ax.set_yticklabels(labels)
    pretty_axes(ax, xticks=xticks)
    return im


def heatmap(
    data,
    *,
    labels=None,
    xlabel="Trial",
    ylabel=None,
    title=None,
    cmap=None,
    vmin=None,
    vmax=None,
    colorbar=True,
    colorbar_label="Value",
    xticks=None,
    shade_ranges=None,
    path=None,
    width=9,
    height=4,
):
    """Plot a 2-D array as a heatmap (time on x, rows on y).

    Args:
        data: ``(n_time, n_rows)`` array.
        labels: Names for each row. Defaults to ``1..n_rows``.
        xlabel, ylabel: Axis labels.
        title: Optional panel title.
        cmap: Matplotlib colormap. If ``None``, uses ``'Blues'`` for
            binary (0/1) data and ``'viridis'`` otherwise.
        vmin, vmax: Color scale limits.
        colorbar: Draw a colorbar.
        colorbar_label: Colorbar label.
        xticks: Explicit x-axis ticks.
        shade_ranges: Optional list of ``(start, end)`` x-coordinate
            spans to shade.
        path: If given, save the figure here.
        width, height: Figure size in inches.

    Returns:
        The matplotlib ``Figure``.
    """
    values = np.asarray(data, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"data must be 2-D (time, rows); got {values.shape}")
    n_time, n_rows = values.shape
    if n_time == 0 or n_rows == 0:
        raise ValueError("data has empty time or row axis")

    if labels is None:
        labels = [str(i + 1) for i in range(n_rows)]
    else:
        labels = list(labels)
        if len(labels) != n_rows:
            raise ValueError(
                f"labels has {len(labels)} entries; expected "
                f"{n_rows}"
            )

    if cmap is None:
        cmap = "Blues" if np.all(np.isin(values, [0.0, 1.0])) else "viridis"

    fig, ax = plt.subplots(figsize=(width, height))
    im = _draw_heatmap(
        ax, values,
        labels=labels, cmap=cmap, vmin=vmin, vmax=vmax,
        xticks=xticks, shade_ranges=shade_ranges,
    )
    ax.set_xlabel(xlabel, fontweight="bold", fontsize=FONT_SIZE_LABEL)
    if ylabel:
        ax.set_ylabel(ylabel, fontweight="bold", fontsize=FONT_SIZE_LABEL)
    if title:
        ax.set_title(title, fontweight="bold", fontsize=FONT_SIZE_LABEL)

    if colorbar:
        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label(
            colorbar_label, fontweight="bold", fontsize=FONT_SIZE_LABEL
        )

    fig.tight_layout()
    _maybe_save(fig, path)
    return fig


def panel_heatmap(
    data,
    *,
    panel_labels=None,
    title=None,
    colorbar=True,
    colorbar_label="Value",
    path=None,
    width=9,
    panel_height=2.5,
    **heatmap_kwargs,
):
    """Plot a 3-D array as N paneled heatmap panels sharing time.

    Panels occupy a left column; when ``colorbar=True`` a narrow second
    gridspec column holds the shared colorbar, so the colorbar can never
    overlap the panels.  Layout margins are set explicitly rather than
    via ``tight_layout`` for that reason.

    Args:
        data: ``(n_panels, n_time, n_rows)`` array.
        panel_labels: One label per panel. Defaults to ``Panel N``.
        title: Figure-level suptitle.
        colorbar: Draw a single figure-level colorbar.
        colorbar_label: Colorbar label.
        path: If given, save the figure here.
        width: Figure width in inches.
        panel_height: Height of each panel in inches.
        **heatmap_kwargs: Forwarded to :func:`heatmap` (except
            ``title``, ``colorbar``, ``colorbar_label``, ``path``, ``width``,
            ``height``).

    Returns:
        The matplotlib ``Figure``.
    """
    values = np.asarray(data, dtype=float)
    if values.ndim != 3:
        raise ValueError(
            f"data must be 3-D (panels, time, rows); got {values.shape}"
        )
    n_panels, n_time, n_rows = values.shape
    if n_panels == 0 or n_time == 0 or n_rows == 0:
        raise ValueError("data has empty panel, time, or row axis")

    if panel_labels is None:
        panel_labels = [f"Panel {i + 1}" for i in range(n_panels)]
    else:
        panel_labels = list(panel_labels)
        if len(panel_labels) != n_panels:
            raise ValueError(
                f"panel_labels has {len(panel_labels)} entries; expected "
                f"{n_panels}"
            )

    labels = heatmap_kwargs.pop("labels", None)
    xlabel = heatmap_kwargs.pop("xlabel", "Trial")
    ylabel = heatmap_kwargs.pop("ylabel", None)
    cmap = heatmap_kwargs.pop("cmap", None)
    vmin = heatmap_kwargs.pop("vmin", None)
    vmax = heatmap_kwargs.pop("vmax", None)
    xticks = heatmap_kwargs.pop("xticks", None)
    shade_ranges = heatmap_kwargs.pop("shade_ranges", None)

    if labels is None:
        labels = [str(i + 1) for i in range(n_rows)]
    else:
        labels = list(labels)
        if len(labels) != n_rows:
            raise ValueError(
                f"labels has {len(labels)} entries; expected "
                f"{n_rows}"
            )

    if cmap is None:
        cmap = (
            "Blues"
            if np.all(np.isin(values, [0.0, 1.0]))
            else "viridis"
        )

    fig = plt.figure(figsize=(width, panel_height * n_panels))
    ncols = 2 if colorbar else 1
    width_ratios = (1, 0.035) if colorbar else (1,)
    grid = fig.add_gridspec(
        n_panels, ncols,
        width_ratios=width_ratios,
        left=0.10,
        right=0.91 if colorbar else 0.98,
        bottom=0.12,
        top=0.88 if title else 0.96,
        hspace=0.32,
        wspace=0.08,
    )

    axes = []
    im = None
    for i in range(n_panels):
        ax = fig.add_subplot(grid[i, 0], sharex=axes[0] if axes else None)
        axes.append(ax)
        im = _draw_heatmap(
            ax, values[i],
            labels=labels, cmap=cmap, vmin=vmin, vmax=vmax,
            xticks=xticks, shade_ranges=shade_ranges,
        )
        ax.set_title(
            panel_labels[i], loc="left",
            fontweight="bold", fontsize=FONT_SIZE_LABEL * 0.7,
        )
        if i < n_panels - 1:
            ax.tick_params(labelbottom=False)

    axes[-1].set_xlabel(xlabel, fontweight="bold", fontsize=FONT_SIZE_LABEL)
    if ylabel:
        fig.supylabel(ylabel, fontweight="bold", fontsize=FONT_SIZE_LABEL)
    if title:
        fig.suptitle(
            title, fontweight="bold", fontsize=FONT_SIZE_LABEL, y=0.98
        )

    if colorbar and im is not None:
        cbar_ax = fig.add_subplot(grid[:, 1])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label(
            colorbar_label, fontweight="bold", fontsize=FONT_SIZE_LABEL
        )
        cbar.ax.tick_params(labelsize=FONT_SIZE_LABEL * 0.7)

    _maybe_save(fig, path)
    return fig


def stacked(
    data,
    *,
    labels=None,
    x=None,
    xlabel="Trial",
    ylabel="Value",
    title=None,
    xlim=None,
    ylim=None,
    xticks=None,
    legend=True,
    legend_columns=None,
    shade_ranges=None,
    alpha=0.85,
    path=None,
    width=9,
    height=4,
):
    """Plot a non-negative time series as stacked areas.

    Each component is drawn as a filled band from the cumulative sum of
    the components below it.  Intended for probability distributions
    (e.g. belief over latent states, where band thickness = probability)
    or any quantity whose components sum meaningfully.

    Args:
        data: ``(n_time, n_components)`` non-negative array.
        labels: Names for each component. Defaults to
            ``Component N``.
        x: Optional 1-D x-coordinates; defaults to ``1..n_time``.
        xlabel, ylabel: Axis labels.
        title: Optional panel title.
        xlim, ylim: Axis limits.
        xticks: Explicit x-axis ticks.
        legend: Show a legend with one entry per component.
        legend_columns: Number of legend columns.
        shade_ranges: Optional list of ``(start, end)`` x-coordinate
            spans to shade behind the bands (e.g. context-change epochs).
        alpha: Band opacity in ``(0, 1]``. Defaults to ``0.85`` so the
            background shading remains faintly visible through the bands.
        path: If given, save the figure here.
        width, height: Figure size in inches.

    Returns:
        The matplotlib ``Figure``.

    Raises:
        ValueError: If ``data`` is not 2-D, has an empty axis, or
            contains negative values.
    """
    values = np.asarray(data, dtype=float)
    if values.ndim != 2:
        raise ValueError(
            f"data must be 2-D (time, components); got {values.shape}"
        )
    n_time, n_components = values.shape
    if n_time == 0 or n_components == 0:
        raise ValueError("data has empty time or component axis")
    if np.any(values < 0):
        raise ValueError("stack plot requires non-negative data")

    if labels is None:
        labels = [f"Component {i + 1}" for i in range(n_components)]
    else:
        labels = list(labels)
        if len(labels) != n_components:
            raise ValueError(
                f"labels has {len(labels)} entries; "
                f"expected {n_components}"
            )

    if x is None:
        x_vals = np.arange(1, n_time + 1, dtype=float)
    else:
        x_vals = np.asarray(x, dtype=float)
        if x_vals.ndim != 1 or len(x_vals) != n_time:
            raise ValueError(
                f"x must be 1-D with {n_time} entries; got shape "
                f"{x_vals.shape}"
            )

    colors = _palette(n_components)
    fig, ax = plt.subplots(figsize=(width, height))

    if shade_ranges:
        for start, end in shade_ranges:
            ax.axvspan(start, end, alpha=0.15, color="gray", zorder=0)

    # values.T has shape (n_components, n_time); stackplot accepts a 2-D
    # array whose rows are the individual bands, in bottom-to-top order.
    ax.stackplot(
        x_vals,
        values.T,
        labels=labels,
        colors=colors,
        alpha=alpha,
    )

    pretty_axes(ax, xlim=xlim, ylim=ylim, xticks=xticks)
    ax.set_xlabel(xlabel, fontweight="bold", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(ylabel, fontweight="bold", fontsize=FONT_SIZE_LABEL)
    if title:
        ax.set_title(title, fontweight="bold", fontsize=FONT_SIZE_LABEL)

    if legend and n_components > 1:
        ax.legend(
            loc="best",
            frameon=False,
            fontsize=10,
            ncol=legend_columns or min(n_components, 4),
        )

    fig.tight_layout()
    _maybe_save(fig, path)
    return fig

__all__ = [
    "lines",
    "heatmap",
    "stacked",
    "panel_lines",
    "panel_heatmap",
    "pad_ragged",
    "belief_cmap",
    "CUE_PALETTE",
    "BELIEF_COLOR",
]
