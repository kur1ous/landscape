from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from . import style
from .interpolate import Curve


def plot_curve(curves, labels=None, ax=None, logy=False):
    """Draw curves with optional metrics on a right axis. Returns the loss Axes."""
    curves = [curves] if isinstance(curves, Curve) else list(curves)
    with style.context():
        if ax is None:
            _, ax = plt.subplots(figsize=(4.6, 3.0))
        metric_ax = None
        for i, c in enumerate(curves):
            (line,) = ax.plot(c.alphas, c.losses, label=labels[i] if labels else None)
            if c.metric is not None:
                if metric_ax is None:
                    metric_ax = ax.twinx()
                    metric_ax.set_ylabel("metric", color=style.MUTED)
                    metric_ax.tick_params(axis="y", colors=style.MUTED)
                    metric_ax.spines["right"].set_visible(True)
                    metric_ax.spines["right"].set_color(style.MUTED)
                    metric_ax.spines["right"].set_linewidth(style.RC["axes.linewidth"])
                metric_ax.plot(
                    c.alphas, c.metric, "--", color=style.MUTED,
                    label=f"{labels[i]} metric" if labels else "metric",
                )
            if c.marks:
                alphas, losses = c.alphas, c.losses
                # Reversed slice spans still need ascending interpolation samples.
                if alphas[0] > alphas[-1]:
                    alphas, losses = alphas[::-1], losses[::-1]
                ys = np.interp(c.marks, alphas, losses)
                ax.plot(c.marks, ys, "o", ms=4.5, mfc=style.PAPER, mec=line.get_color(), mew=1.3, zorder=3)
                for x, y, text in zip(c.marks, ys, c.mark_labels):
                    ax.annotate(
                        text, (x, y), (0, 8), textcoords="offset points",
                        ha="center", fontsize=7.5, color=style.MUTED,
                    )
        ax.set_xlabel(curves[0].xlabel)
        ax.set_ylabel("loss")
        if logy:
            ax.set_yscale("log")
        else:
            bottom, top = ax.get_ylim()
            ax.set_ylim(min(bottom, -0.03 * top), top)  # keep zero minima off the axis line
        ax.margins(x=0.02)
        if labels:
            handles, legend_labels = ax.get_legend_handles_labels()
            if metric_ax is not None:
                metric_handles, metric_labels = metric_ax.get_legend_handles_labels()
                handles += metric_handles
                legend_labels += metric_labels
            ax.legend(handles, legend_labels, loc="upper center")
    return ax


def plot_curve_band(curves, ax=None, logy=False):
    """Mean loss and min-max band on a shared alpha grid; metrics show their mean."""
    curves = list(curves)
    if not curves:
        raise ValueError("curves must not be empty")
    first = curves[0]
    for curve in curves:
        if np.ndim(curve.alphas) != 1 or np.size(curve.alphas) == 0:
            raise ValueError("curves need a nonempty one-dimensional alpha grid")
        if not np.array_equal(curve.alphas, first.alphas):
            raise ValueError("curves must share the same alpha grid")
        if np.shape(curve.losses) != np.shape(first.alphas):
            raise ValueError("curve losses must match the alpha grid")
        if (curve.metric is None) != (first.metric is None):
            raise ValueError("curves must all have metrics or none")
        if curve.metric is not None and np.shape(curve.metric) != np.shape(first.alphas):
            raise ValueError("curve metrics must match the alpha grid")
    if len(curves) == 1:
        return plot_curve(first, ax=ax, logy=logy)
    losses = np.stack([curve.losses for curve in curves])
    mean = replace(
        first, losses=losses.mean(axis=0),
        metric=None if first.metric is None else np.mean([c.metric for c in curves], axis=0),
    )
    with style.context():
        if ax is None:
            _, ax = plt.subplots(figsize=(4.6, 3.0))
        band = ax.fill_between(
            first.alphas, losses.min(axis=0), losses.max(axis=0),
            color=style.INK, alpha=style.BAND_ALPHA, linewidth=0,
        )
        line_index = len(ax.lines)
        plot_curve(mean, ax=ax, logy=logy)
        band.set_facecolor(ax.lines[line_index].get_color())
    return ax


def _nice_levels(vmin, vmax, n):
    # log-spaced above the minimum: basins are steep, so linear levels
    # would put one line at the bottom and a crowd at the rim
    raw = vmin + (vmax - vmin) * np.geomspace(0.01, 1, n)
    # Round labels, not levels: narrow ranges can round below the minimum.
    return np.unique(np.concatenate([[vmin], raw]))


def _label_colors(levels, cmap, vmin, vmax):
    rgb = cmap((np.asarray(levels) - vmin) / (vmax - vmin))[:, :3]
    dark = rgb @ np.array([0.2126, 0.7152, 0.0722]) < 0.45
    return [style.PAPER if d else style.INK for d in dark]


def plot_surface(surface, levels=10, vmax=None, ax=None):
    """Filled contours with thin labelled lines. Returns the Axes.

    Colour is clipped at `vmax` (default: the 97th percentile of the grid) so
    a few huge losses at the border do not flatten the basin.
    If that percentile equals the minimum, use the full range instead.
    Constant surfaces get a padded colour range and no contour lines.
    """
    z = surface.losses
    zmin = vmin = float(z.min())
    zmax = float(z.max())
    if vmax is None:
        vmax = float(np.percentile(z, 97))
        if vmax == vmin:
            vmax = zmax
    if vmax == vmin:
        padding = 0.05 * max(abs(vmin), 1.0)
        vmin, vmax = vmin - padding, vmax + padding
    lv = _nice_levels(vmin, vmax, levels)
    with style.context():
        if ax is None:
            _, ax = plt.subplots(figsize=(4.6, 4.0))
        ax.contourf(surface.alphas, surface.betas, z, levels=lv, cmap=style.CMAP, extend="max")
        if zmax > zmin:
            line_levels = lv[1:]  # no line at the exact minimum
            lines = ax.contour(
                surface.alphas, surface.betas, z, levels=line_levels,
                colors=style.INK, linewidths=0.45, alpha=0.7,
            )
            ax.clabel(
                lines, fmt="%g", fontsize=6.5, inline_spacing=3,
                colors=_label_colors(line_levels, style.CMAP, vmin, vmax),
            )
        ax.plot(0, 0, "o", ms=5, mfc=style.ACCENT, mec=style.PAPER, mew=1.0, zorder=4)
        ax.set_xlabel("α")
        ax.set_ylabel("β")
        ax.set_aspect("equal")
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_linewidth(0.7)
    return ax


def plot_trajectory(coords, ax, explained=None):
    """Overlay (steps, 2) projected coordinates on an Axes and return it.

    Optional explained ratios in [0, 1] label the two principal components.
    The hollow marker is the first snapshot; the accent marks the final one.
    """
    coords = np.asarray(coords)
    if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) == 0:
        raise ValueError("coords must have nonempty shape (steps, 2)")
    if coords.dtype.kind not in "iuf" or not np.isfinite(coords).all():
        raise ValueError("coords must contain finite real numbers")
    labels = ["PC1", "PC2"]
    if explained is not None:
        explained = np.asarray(explained)
        if (explained.shape != (2,) or explained.dtype.kind not in "iuf"
                or not np.isfinite(explained).all()
                or np.any((explained < 0) | (explained > 1))):
            raise ValueError("explained must contain two finite ratios in [0, 1]")
        labels = [f"{label} ({ratio:.0%})" for label, ratio in zip(labels, explained)]
    with style.context():
        ax.plot(coords[:, 0], coords[:, 1], "-o", color=style.INK,
                lw=1.0, ms=2.5, zorder=5)
        ax.plot(*coords[0], "o", ms=6, mfc=style.PAPER,
                mec=style.INK, mew=1.0, zorder=6)
        ax.plot(*coords[-1], "o", ms=5, mfc=style.ACCENT,
                mec=style.PAPER, mew=1.0, zorder=7)
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
    return ax
