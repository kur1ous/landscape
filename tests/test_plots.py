import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

from landscape import (
    Curve, Surface, plot_curve, plot_curve_band, plot_surface, plot_trajectory, style,
)


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("band", [False, True])
def test_curve_marks_follow_losses_on_reversed_spans(descending, band):
    alphas = np.array([0.0, 0.5, 1.0])
    losses = np.array([1.0, 2.0, 5.0])
    if descending:
        alphas, losses = alphas[::-1], losses[::-1]
    curve = Curve(alphas.copy(), losses.copy(), marks=(0.0, 0.75, 1.0),
                  mark_labels=("start", "middle", "end"))
    ax = plot_curve_band([curve, curve]) if band else plot_curve(curve)
    try:
        line, markers = ax.lines
        np.testing.assert_array_equal(line.get_xdata(), alphas)
        np.testing.assert_array_equal(line.get_ydata(), losses)
        np.testing.assert_array_equal(markers.get_xdata(), curve.marks)
        np.testing.assert_allclose(markers.get_ydata(), [1.0, 3.5, 5.0])
        assert [text.xy for text in ax.texts] == [(0.0, 1.0), (0.75, 3.5), (1.0, 5.0)]
        np.testing.assert_array_equal(curve.alphas, alphas)
        np.testing.assert_array_equal(curve.losses, losses)
        ax.figure.canvas.draw()
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("losses", [
    [-4.0, -2.0], [-4.0, 2.0], [0.0, 0.0], [0.0, 2.0], [1.0, 2.0],
])
@pytest.mark.parametrize("multiple", [False, True])
def test_curve_limits_include_every_loss(losses, multiple):
    alphas = np.array([0.0, 1.0])
    curve = Curve(alphas, np.array(losses), marks=())
    curves = [Curve(alphas, np.array([1.0, 3.0]), marks=()), curve] if multiple else curve
    ax = plot_curve(curves)
    try:
        bottom, top = ax.get_ylim()
        assert bottom < top
        for line in ax.lines:
            assert bottom < min(line.get_ydata())
            assert top > max(line.get_ydata())
        if min(losses) >= 0:
            assert bottom < 0
        ax.figure.canvas.draw()
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("base", [1.0, 1.001, -1.004, 1000.001])
@pytest.mark.parametrize("clip", [False, True])
def test_surface_with_narrow_loss_range_draws_and_saves(base, clip, tmp_path):
    losses = base + np.array([[0.0, 0.001], [0.002, 0.003]])
    surface = Surface(np.arange(2), np.arange(2), losses)
    vmax = base + 0.002 if clip else None
    expected_max = vmax if clip else np.percentile(losses, 97)
    fig, ax = plt.subplots()
    try:
        assert plot_surface(surface, vmax=vmax, ax=ax) is ax
        filled, lines = ax.collections[:2]
        assert np.all(np.diff(filled.levels) > 0)
        assert filled.levels[0] == losses.min()
        assert filled.levels[-1] == pytest.approx(expected_max)
        assert np.any((lines.levels > losses.min()) & (lines.levels < expected_max))
        assert any(path.vertices.size for path in lines.get_paths())
        output = tmp_path / "narrow-surface.png"
        fig.savefig(output)
        assert output.stat().st_size > 1000
    finally:
        plt.close(fig)


@pytest.mark.parametrize("base", [0.0, 2.0, -3.0])
@pytest.mark.parametrize("clip", [None, 0.0, 1.0])
def test_constant_surface_draws_and_saves(base, clip, tmp_path):
    losses = np.full((3, 3), base)
    surface = Surface(np.arange(3), np.arange(3), losses)
    fig, ax = plt.subplots()
    try:
        vmax = None if clip is None else base + clip
        assert plot_surface(surface, vmax=vmax, ax=ax) is ax
        filled, = ax.collections
        assert np.all(np.diff(filled.levels) > 0)
        assert filled.levels[0] <= base < filled.levels[-1]
        assert any(path.vertices.size for path in filled.get_paths())
        assert not ax.texts
        output = tmp_path / "constant-surface.png"
        fig.savefig(output)
        assert output.stat().st_size > 1000
        np.testing.assert_array_equal(surface.losses, np.full((3, 3), base))
    finally:
        plt.close(fig)


def test_surface_with_flat_percentile_uses_full_range():
    losses = np.zeros((10, 10))
    losses[-1, -1] = 2.0
    assert np.percentile(losses, 97) == losses.min()
    fig, ax = plt.subplots()
    try:
        plot_surface(Surface(np.arange(10), np.arange(10), losses), ax=ax)
        filled, lines = ax.collections
        assert filled.levels[0] == 0.0
        assert filled.levels[-1] == 2.0
        assert np.all(np.diff(filled.levels) > 0)
        assert any(path.vertices.size for path in lines.get_paths())
        fig.canvas.draw()
    finally:
        plt.close(fig)


@pytest.mark.parametrize("logy", [False, True])
def test_curve_metric_has_its_own_scale_and_style(logy, tmp_path):
    curve = Curve(
        np.array([-1.0, 0.0, 1.0]), np.array([10.0, 2.0, 12.0]),
        metric=np.array([0.2, 0.8, 0.1]),
    )
    fig, ax = plt.subplots()
    try:
        assert plot_curve(curve, ax=ax, logy=logy) is ax
        assert len(fig.axes) == 2
        metric_ax = fig.axes[1]
        assert ax.get_shared_x_axes().joined(ax, metric_ax)
        assert ax.get_ylabel() == "loss"
        assert metric_ax.get_ylabel() == "metric"
        assert ax.get_yscale() == ("log" if logy else "linear")
        assert metric_ax.get_yscale() == "linear"
        assert metric_ax.get_ylim()[1] < 1.0
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), curve.losses)
        metric_line, = metric_ax.lines
        np.testing.assert_array_equal(metric_line.get_xdata(), curve.alphas)
        np.testing.assert_array_equal(metric_line.get_ydata(), curve.metric)
        assert metric_line.get_linestyle() == "--"
        assert metric_line.get_color() == style.MUTED
        assert metric_ax.yaxis.label.get_color() == style.MUTED
        assert metric_ax.spines["right"].get_visible()
        assert metric_ax.spines["right"].get_edgecolor() == to_rgba(style.MUTED)
        assert metric_ax.spines["right"].get_linewidth() == style.RC["axes.linewidth"]
        assert not metric_ax.spines["top"].get_visible()
        fig.savefig(tmp_path / "metric.png")
        assert all(t.get_color() == style.MUTED for t in metric_ax.get_yticklabels())
        assert all(t.tick2line.get_color() == style.MUTED for t in metric_ax.yaxis.get_major_ticks())
    finally:
        plt.close(fig)


def test_curves_share_one_metric_axis_and_label_each_line():
    alphas = np.array([0.0, 1.0])
    curves = [
        Curve(alphas, np.array([3.0, 1.0]), marks=()),
        Curve(alphas, np.array([4.0, 2.0]), marks=(), metric=np.array([0.4, 0.8])),
        Curve(alphas, np.array([5.0, 3.0]), marks=(), metric=np.array([0.3, 0.7])),
    ]
    ax = plot_curve(curves, labels=["a", "b", "c"])
    try:
        assert len(ax.figure.axes) == 2
        assert len(ax.lines) == 3
        metric_ax = ax.figure.axes[1]
        assert len(metric_ax.lines) == 2
        for line, curve in zip(metric_ax.lines, curves[1:]):
            np.testing.assert_array_equal(line.get_ydata(), curve.metric)
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            "a", "b", "c", "b metric", "c metric",
        ]
    finally:
        plt.close(ax.figure)


def test_curve_without_metric_keeps_one_axis():
    curve = Curve(np.array([0.0, 1.0]), np.array([3.0, 1.0]), marks=())
    ax = plot_curve(curve, labels=["loss only"])
    try:
        assert ax.figure.axes == [ax]
        assert len(ax.lines) == 1
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["loss only"]
    finally:
        plt.close(ax.figure)


def test_curve_band_draws_mean_and_pointwise_extrema():
    alphas = np.array([-1.0, 0.0, 1.0])
    losses = np.array([[3.0, -2.0, 6.0], [9.0, 2.0, 4.0], [6.0, 3.0, 5.0]])
    ax = plot_curve_band([Curve(alphas, row) for row in losses])
    try:
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), losses.mean(axis=0))
        band, = ax.collections
        assert band.get_alpha() == style.BAND_ALPHA
        np.testing.assert_allclose(band.get_facecolor()[0], to_rgba(ax.lines[0].get_color(), style.BAND_ALPHA))
        vertices = band.get_paths()[0].vertices
        for i, alpha in enumerate(alphas):
            ys = vertices[vertices[:, 0] == alpha, 1]
            assert ys.min() == losses[:, i].min()
            assert ys.max() == losses[:, i].max()
        assert ax.get_ylim()[0] < losses.min() < losses.max() < ax.get_ylim()[1]
        ax.figure.canvas.draw()
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("logy", [False, True])
def test_single_curve_band_matches_plain_curve(logy):
    curve = Curve(np.array([-1.0, 0.0, 1.0]), np.array([4.0, 1.0, 3.0]),
                  mark_labels=("center",), metric=np.array([0.2, 0.8, 0.3]))
    plain, band = plot_curve(curve, logy=logy), plot_curve_band([curve], logy=logy)
    try:
        assert not band.collections
        assert len(plain.figure.axes) == len(band.figure.axes) == 2
        for expected, actual in zip(plain.figure.axes, band.figure.axes):
            assert expected.get_ylim() == actual.get_ylim()
            assert expected.get_yscale() == actual.get_yscale()
            assert len(expected.lines) == len(actual.lines)
            for a, b in zip(expected.lines, actual.lines):
                np.testing.assert_array_equal(a.get_xydata(), b.get_xydata())
                assert a.get_color() == b.get_color()
        assert [t.get_text() for t in band.texts] == ["center"]
    finally:
        plt.close(plain.figure)
        plt.close(band.figure)


@pytest.mark.parametrize("curves, message", [
    ([], "empty"),
    ([Curve(np.array([0, 1]), np.array([1, 2])),
      Curve(np.array([0, 2]), np.array([2, 3]))], "same alpha grid"),
    ([Curve(np.array([0, 1]), np.array([1]))], "losses must match"),
])
def test_curve_band_rejects_incompatible_inputs(curves, message):
    with pytest.raises(ValueError, match=message):
        plot_curve_band(curves)


@pytest.mark.parametrize("explained, labels", [
    (None, ("PC1", "PC2")),
    ([0.634, 0.286], ("PC1 (63%)", "PC2 (29%)")),
])
def test_trajectory_overlays_surface(explained, labels):
    coords = np.array([[-0.8, 0.6], [-0.4, -0.2], [0.0, 0.0]])
    grid = np.linspace(-1, 1, 5)
    surface = Surface(grid, grid, grid[:, None] ** 2 + grid[None, :] ** 2)
    ax = plot_surface(surface)
    try:
        original_limits = (ax.get_xlim(), ax.get_ylim())
        origin, = ax.lines
        assert plot_trajectory(coords, ax, explained) is ax
        assert ax.figure.axes == [ax]
        assert (ax.get_xlabel(), ax.get_ylabel()) == labels
        assert (ax.get_xlim(), ax.get_ylim()) == original_limits
        path, start, end = ax.lines[1:]
        np.testing.assert_array_equal(path.get_xydata(), coords)
        np.testing.assert_array_equal(start.get_xydata(), coords[:1])
        np.testing.assert_array_equal(end.get_xydata(), coords[-1:])
        assert path.get_color() == style.INK
        assert path.get_linestyle() == "-"
        assert path.get_marker() == "o"
        assert path.get_linewidth() < style.RC["lines.linewidth"]
        assert path.get_markersize() < start.get_markersize()
        assert start.get_markerfacecolor() == style.PAPER
        assert start.get_markeredgecolor() == style.INK
        assert end.get_markerfacecolor() == style.ACCENT
        assert origin.get_zorder() < path.get_zorder() < start.get_zorder() < end.get_zorder()
        ax.figure.canvas.draw()
    finally:
        plt.close(ax.figure)


def test_trajectory_accepts_single_snapshot_and_pca_tensors():
    import torch

    fig, ax = plt.subplots()
    try:
        plot_trajectory(torch.zeros((1, 2)), ax, torch.tensor([0.0, 0.0]))
        assert ax.get_xlabel() == "PC1 (0%)"
        assert ax.get_ylabel() == "PC2 (0%)"
        for line in ax.lines:
            np.testing.assert_array_equal(line.get_xydata(), [[0.0, 0.0]])
        fig.canvas.draw()
    finally:
        plt.close(fig)


@pytest.mark.parametrize("coords, explained, message", [
    ([], None, "shape"),
    ([[1, 2, 3]], None, "shape"),
    ([[np.nan, 0]], None, "finite real"),
    ([[1j, 0]], None, "finite real"),
    ([[0, 0]], [0.5], "two finite ratios"),
    ([[0, 0]], [np.inf, 0], "two finite ratios"),
    ([[0, 0]], [-0.1, 0.5], "two finite ratios"),
    ([[0, 0]], [0.5, 1.1], "two finite ratios"),
])
def test_trajectory_rejects_invalid_inputs_before_drawing(coords, explained, message):
    fig, ax = plt.subplots()
    try:
        with pytest.raises(ValueError, match=message):
            plot_trajectory(coords, ax, explained)
        assert not ax.lines
        assert ax.get_xlabel() == ax.get_ylabel() == ""
    finally:
        plt.close(fig)
