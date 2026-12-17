# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The card of one explained row's attributions, plot_row."""

import dataclasses
import warnings

from fakes import encoders as fake_encoders
import matplotlib as mpl
from matplotlib import ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import standins

import lazy
from lazy import interp
from lazy import plotting
from lazy.plotting import _figures
from lazy.plotting import _interp_style

mpl.use("Agg")

FEATURES = ("year", "runtime", "poster", "tagline", "views")
MODALITIES = {"poster": "image", "tagline": "text", "views": "time"}
N_ROWS = 3


@pytest.fixture(autouse=True)
def _close():
    """Closes the figures that a test draws."""
    yield
    plt.close("all")


def _explanation(method="gradient", **fields):
    """A gradient method's attributions to the films' five columns.

    Each row's image has 4 by 6 pixels of 3 channels, its text 6 token
    positions and its series 8 positions.
    """
    rng = np.random.default_rng(0)
    values = rng.normal(size=(1, N_ROWS, len(FEATURES)))
    fields = {
        "item_values": {
            "poster": rng.normal(size=(1, N_ROWS, 4, 6, 3)),
            "tagline": rng.normal(size=(1, N_ROWS, 6)),
            "views": rng.normal(size=(1, N_ROWS, 8)),
        },
        "levels": ("column",) * len(FEATURES),
        "sources": FEATURES,
        "modalities": MODALITIES,
        "y": np.arange(N_ROWS, dtype=float),
        **fields,
    }
    return interp.Explanation(
        method,
        interp._check_metric("cde_loss"),
        FEATURES,
        values,
        values.sum(axis=-1),
        None,
        **fields,
    )


def _films(lengths=(8, 5, 8)):
    """The explained rows: numbers, an image, a text and a series each."""
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "year": [1999.0, 2004.0, 2011.0],
            "runtime": rng.normal(size=N_ROWS),
            "poster": [rng.uniform(size=(4, 6, 3)) for _ in range(N_ROWS)],
            "tagline": ["red green", "blue", "dark red blue"],
            "views": [rng.normal(size=k) for k in lengths],
        }
    )


@pytest.mark.parametrize("row", [0, 2])
def test_the_summary_sums_each_groups_positive_negative_and_all_values(row):
    explanation = _explanation()
    drawn = plotting.plot_row(explanation, row, X=_films())
    values = explanation.values[0, row]
    for group, index in {
        "tabular": [0, 1],
        "image": [2],
        "text": [3],
        "time": [4],
    }.items():
        own = values[index]
        np.testing.assert_allclose(
            drawn.summary.loc[group, ["positive", "negative", "net"]],
            [own[own > 0].sum(), own[own < 0].sum(), own.sum()],
        )
    positive, negative = drawn.axes.containers
    order = drawn.summary.index
    np.testing.assert_allclose(
        [bar.get_width() for bar in positive], drawn.summary["positive"]
    )
    np.testing.assert_allclose(
        [bar.get_width() for bar in negative], drawn.summary["negative"]
    )
    (ticks,) = [one for one in drawn.axes.collections if one.get_gid() == "net"]
    np.testing.assert_allclose(
        [segment[0, 0] for segment in ticks.get_segments()],
        drawn.summary["net"],
    )
    absolute = drawn.summary["absolute"].to_numpy()
    assert (np.diff(absolute) <= 0).all(), order


def test_signed_false_draws_each_groups_sum_of_absolute_values():
    explanation = _explanation()
    drawn = plotting.plot_row(explanation, 1, signed=False)
    (bars,) = drawn.axes.containers
    np.testing.assert_allclose(
        [bar.get_width() for bar in bars], drawn.summary["absolute"]
    )
    tabular = np.abs(explanation.values[0, 1, :2]).sum()
    np.testing.assert_allclose(
        drawn.summary.loc["tabular", "absolute"], tabular
    )


def test_each_group_gets_a_panel_and_each_column_of_a_group_of_items_one():
    explanation = _explanation(
        modalities={"poster": "image", "tagline": "image", "views": "time"},
        item_values={"views": _explanation().item_values["views"]},
    )
    drawn = plotting.plot_row(explanation, 0)
    assert set(drawn.panels) == {"poster", "tagline", "time", "tabular"}
    title = drawn.panels["poster"].get_title(loc="left")
    assert title.startswith("poster (image (2 columns))")


@pytest.mark.parametrize("given", [False, True])
def test_an_image_panel_draws_the_patch_sums_of_the_rows_pixel_values(given):
    explanation = _explanation()
    X = _films() if given else None
    drawn = plotting.plot_row(explanation, 2, X=X, patch=2)
    pixels = explanation.item_values["poster"][0, 2].sum(axis=-1)
    patches = pixels.reshape(2, 2, 3, 2).sum(axis=(1, 3))
    *under, heat = drawn.panels["image"].get_images()
    expected = np.kron(patches, np.ones((2, 2))) if given else patches
    np.testing.assert_allclose(heat.get_array(), expected)
    # The image in grey under the map, when X gives it.
    assert len(under) == given


def test_a_series_takes_the_last_k_positions_of_its_padded_values():
    explanation = _explanation()
    drawn = plotting.plot_row(explanation, 1, X=_films())
    own = explanation.item_values["views"][0, 1, -5:]
    (line,) = [
        one
        for one in drawn.panels["time"].collections
        if isinstance(one, mpl.collections.LineCollection)
    ]
    np.testing.assert_allclose(line.get_array(), (own[:-1] + own[1:]) / 2)
    np.testing.assert_allclose(
        [segment[0, 1] for segment in line.get_segments()],
        _films()["views"][1][:-1],
    )


def test_a_text_panel_draws_the_tokenizers_pieces_without_prefix_or_specials(
    monkeypatch, tmp_path
):
    pytest.importorskip("transformers")
    fake_encoders.install(monkeypatch, tmp_path)
    lazy.clear_model_cache()
    encoder = lazy.text.Pretrained(device="cpu", cache=False)
    model = lazy.make_pipeline(
        lazy.Tabularizer({"tagline": encoder}), standins.HistogramStandIn()
    )
    explanation = _explanation()
    drawn = plotting.plot_row(explanation, 2, X=_films(), model=model)
    panel = drawn.panels["text"]
    pieces = [one for one in panel.texts if one.get_gid() == "piece"]
    # The fake reads "query: dark red blue" as [CLS] query: dark red blue
    # [SEP], whose prefix and special tokens are left out.
    assert [one.get_text() for one in pieces] == ["dark", "red", "blue"]
    own = explanation.item_values["tagline"][0, 2, 2:5]
    shown = [one.get_text() for one in panel.texts if one.get_gid() is None]
    assert shown == [f"{value:+.2g}" for value in own]
    lazy.clear_model_cache()


def test_without_x_the_panels_draw_the_values_alone_and_the_caption_says_so():
    drawn = plotting.plot_row(_explanation(), 0)
    assert "(X) were not given" in drawn.caption
    assert len(drawn.panels["image"].get_images()) == 1
    assert len(drawn.panels["time"].patches) == 8


def test_a_column_with_no_values_below_it_draws_its_item_alone():
    explanation = _explanation(method="loco", item_values=None)
    drawn = plotting.plot_row(explanation, 0, X=_films())
    title = drawn.panels["image"].get_title(loc="left")
    assert "no values below the column" in title
    assert "\n" in title.partition("\n")[2]
    assert "No values below the column: poster" in drawn.caption
    barrier = _explanation(method="integrated_gradients", item_values=None)
    drawn_barrier = plotting.plot_row(barrier, 0, X=_films())
    barrier_title = drawn_barrier.panels["image"].get_title(loc="left")
    assert barrier_title.endswith(
        "no values below the column\n(gradient barrier)"
    )
    assert "stop at a gradient barrier." in drawn_barrier.caption
    assert "use a gradient method" not in barrier_title


def test_narrow_bar_panel_limits_linear_ticks_and_avoids_overlap():
    small = _explanation()
    small.values[0, 0, :2] = [-0.00014, 0.00012]
    long_exp = dataclasses.replace(
        small,
        feature_names=("very_long_feature_name_x", *FEATURES[1:]),
        sources=("very_long_feature_name_x", *FEATURES[1:]),
    )
    drawn = plotting.plot_row(long_exp, 0, X=_films())
    ax = drawn.panels["tabular"]
    locator = ax.xaxis.get_major_locator()
    assert type(locator) is ticker.MaxNLocator
    drawn.figure.canvas.draw()
    renderer = drawn.figure.canvas.get_renderer()
    low, high = ax.get_xlim()
    boxes = [
        tick.label1.get_window_extent(renderer)
        for tick in ax.xaxis.get_major_ticks()
        if low <= tick.get_loc() <= high and tick.label1.get_text()
    ]
    assert 2 <= len(boxes) <= 3
    for left, right in zip(boxes, boxes[1:], strict=False):
        assert left.x1 < right.x0
    symlog_exp = _explanation()
    symlog_exp.values[0, 0, 0] = 1e4
    drawn_symlog = plotting.plot_row(symlog_exp, 0, X=_films())
    assert not isinstance(
        drawn_symlog.panels["tabular"].xaxis.get_major_locator(),
        ticker.MaxNLocator,
    )


def test_a_mapping_of_groups_is_accepted_and_leaves_the_rest_alone():
    explanation = _explanation()
    drawn = plotting.plot_row(
        explanation, 0, groups={"numbers": ["year", "runtime"]}
    )
    assert set(drawn.summary.index) == {"numbers", "poster", "tagline", "views"}
    np.testing.assert_allclose(
        drawn.summary.loc["numbers", "net"], explanation.values[0, 0, :2].sum()
    )


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"row": N_ROWS}, "row must be a row"),
        ({"row": True}, "row must be a row"),
        ({"groups": "encoder"}, "groups must be"),
        ({"groups": {"a": ["year"], "b": ["year"]}}, "each in one group"),
        ({"groups": {"a": ["nope"]}}, "source columns"),
        ({"X": pd.DataFrame({"year": [1.0]})}, "explained rows"),
        ({"patch": 0}, "patch must be"),
    ],
)
def test_bad_arguments_are_refused(options, match):
    with pytest.raises(ValueError, match=match):
        plotting.plot_row(_explanation(), **{"row": 0} | options)


@pytest.mark.filterwarnings("ignore:.*smooths the model:lazy.LazyWarning")
def test_explain_records_the_modalities_and_targets_that_the_card_draws(
    monkeypatch,
):
    pytest.importorskip("torch")
    import fakes  # noqa: PLC0415 - beside torch.

    backend = fakes.install("tabpfn", monkeypatch)(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    )
    X = pd.concat([_films()] * 10, ignore_index=True)
    X["tagline"] = X["tagline"].str.len().astype(float)
    y = X["year"].to_numpy() / 1000 + X["poster"].map(np.mean).to_numpy()
    tab = lazy.Tabularizer(
        {
            "poster": lazy.image.Pixels(size=2, n_channels=3),
            "views": lazy.time.Statistics(),
        },
        n_columns=4,
    )
    X["views"] = [np.resize(one, 8) for one in X["views"]]
    model = lazy.make_pipeline(tab, backend).fit(X[:24], y[:24])
    explanation = interp.explain(
        model, X[24:], y[24:], X[:24], y[:24], method="gradient"
    )
    assert explanation.modalities == {"poster": "image", "views": "time"}
    np.testing.assert_array_equal(explanation.y, y[24:])
    drawn = explanation.plot_row(1, X=X[24:].reset_index(drop=True))
    assert drawn.figure.get_suptitle().endswith(
        f", explained row 1 (true value {y[25]:.3g})"
    )
    assert set(drawn.summary.index) == {"tabular", "image", "time"}


def test_a_series_opened_into_patches_draws_each_patch_over_its_positions():
    columns = _explanation(item_values=None)
    names = ("year", "runtime", "views[0:4]", "views[4:8]")
    values = np.array([[[0.5, -0.5, 1.0, 2.0]] * N_ROWS])
    explanation = interp.Explanation(
        "gradient",
        columns.metrics,
        names,
        values,
        values.sum(axis=-1),
        None,
        levels=("column", "column", "patch", "patch"),
        sources=("year", "runtime", "views", "views"),
        element_grids={"views": ((8,), (4,))},
        modalities={"views": "time"},
        columns=dataclasses.replace(
            columns,
            feature_names=("year", "runtime", "views"),
            values=np.array([[[0.5, -0.5, 3.0]] * N_ROWS]),
            levels=("column",) * 3,
            sources=("year", "runtime", "views"),
            modalities={"views": "time"},
        ),
    )
    drawn = plotting.plot_row(explanation, 0)
    heights = [bar.get_height() for bar in drawn.panels["time"].patches]
    np.testing.assert_allclose(heights, [1.0] * 4 + [2.0] * 4)


class _Spans:
    """A text encoder that splits its text where it is told to."""

    def __init__(self, spans):
        self.spans = np.array(spans)

    def token_spans(self, text):
        """The spans given, whatever the text."""
        return self.spans


def _with_encoder(monkeypatch, spans):
    """Makes plot_row's model read the tagline with ``_Spans(spans)``."""
    monkeypatch.setattr(
        interp, "_item_encoders", lambda model: {"tagline": _Spans(spans)}
    )


def test_a_text_piece_shows_its_line_break_on_one_line(monkeypatch):
    _with_encoder(monkeypatch, [[0, 4], [4, 5], [5, 8]])
    X = _films().assign(tagline="dark\nred")
    drawn = plotting.plot_row(_explanation(), 0, X=X, model=object())
    pieces = [
        one.get_text()
        for one in drawn.panels["text"].texts
        if one.get_gid() == "piece"
    ]
    assert pieces == ["dark", "\\n", "red"]


def test_a_text_with_more_tokens_than_attributions_is_refused(monkeypatch):
    _with_encoder(monkeypatch, [[k, k + 1] for k in range(7)])
    with pytest.raises(ValueError, match="7 tokens, but its attributions 6"):
        plotting.plot_row(_explanation(), 0, X=_films(), model=object())


def test_a_text_wraps_to_the_width_of_the_figure_given(monkeypatch):
    _with_encoder(monkeypatch, [[0, 4], [4, 9], [9, 13]] * 2)
    X = _films().assign(tagline="dark red blue")

    def lines(fig):
        drawn = plotting.plot_row(
            _explanation(), 0, X=X, model=object(), fig=fig
        )
        texts = drawn.panels["text"].texts
        return len({one.xyann[1] for one in texts if one.get_gid() == "piece"})

    assert lines(plt.figure(figsize=(2.0, 8.0))) > lines(None)


def test_a_text_without_values_below_it_is_not_told_to_expand():
    explanation = _explanation(method="loco", item_values=None)
    drawn = plotting.plot_row(explanation, 0, X=_films())
    title = drawn.panels["text"].get_title(loc="left")
    assert "use a gradient method" in title
    assert "expand" not in title


def test_modalities_are_read_inside_an_ensemble_at_a_pipelines_end():
    member = lazy.make_pipeline(
        lazy.Tabularizer({"poster": lazy.image.Pixels(size=2)}),
        standins.HistogramStandIn(),
    )
    model = lazy.make_pipeline(
        lazy.Tabularizer({"tagline": lazy.text.Hashing(n_features=4)}),
        lazy.LazyEnsembleModel([member, member]),
    )
    assert interp._modalities_of(model) == {
        "tagline": "text",
        "poster": "image",
    }


# -- the row preview, plot_rows, and the neighbours, plot_neighbors -----------


def _texts(ax):
    """The texts of an axes."""
    return [one.get_text() for one in ax.texts]


def _cells(drawn):
    """The text written in each cell of plot_rows, or None, as its axes.

    The texts are on the figure's first axes, each at its cell's left and
    middle; the header writes one in every column.
    """
    texts = drawn.figure.axes[0].texts
    xs = sorted({one.get_position()[0] for one in texts})
    ys = sorted({one.get_position()[1] for one in texts}, reverse=True)
    cells = np.empty(drawn.axes.shape, dtype=object)
    for one in texts:
        x, y = one.get_position()
        cells[ys.index(y), xs.index(x)] = one
    return cells


def test_plot_rows_draws_a_strip_per_row_with_a_cell_per_column_and_a_header():
    drawn = plotting.plot_rows(_films(), [2, 0], max_text=4)
    heads = ["row", "poster", "views", "tagline", "year", "runtime"]
    cells = _cells(drawn)
    assert drawn.axes.shape == cells.shape == (3, len(heads))
    assert [one.get_text() for one in cells[0]] == heads
    assert list(drawn.table.index) == ["row 2", "row 0"]
    assert list(drawn.table["row"]) == [2, 0]
    # Only the thumbnails and the sparklines have axes.
    drawing = [[ax is not None for ax in strip] for strip in drawn.axes]
    assert (
        drawing
        == [[False] * 6] + [[False, True, True, False, False, False]] * 2
    )
    for strip in drawn.axes[1:]:
        assert len(strip[1].get_images()) == 1
        assert len(strip[2].lines) == 1
    assert cells[1, 3].get_text() == "dar\N{HORIZONTAL ELLIPSIS}"
    assert cells[2, 4].get_text() == "1999"


def test_plot_rows_prints_each_value_beside_its_bar_on_one_shared_scale():
    values = np.array([0.5, -1.0, 0.25])
    drawn = plotting.plot_rows(
        _films(), [0, 1, 2], columns=["year"], values=values
    )
    cells = drawn.axes[1:, 1]
    assert {ax.get_xlim() for ax in cells} == {(-2.1, 2.1)}
    for ax, value in zip(cells, values, strict=True):
        width = sum(bar.get_width() for bar in ax.patches)
        np.testing.assert_allclose(width, value)
        (text,) = [one for one in ax.texts if one.get_gid() == "value"]
        x, y = text.get_position()
        assert y == 0.0
        assert (x > value) if value > 0 else (x < value)
        assert text.get_ha() == ("left" if value > 0 else "right")
        assert text.get_text() == f"{value:+.2g}".replace("-", "\N{MINUS SIGN}")


def test_plot_rows_bolds_the_reference_rows_label_and_the_values_it_shares():
    X = _films().assign(year=[1999.0, 2004.0, 2004.0])
    drawn = plotting.plot_rows(X, [0, 1, 2], columns=["year"], emphasize=1)
    cells = _cells(drawn)
    weights = [[one.get_fontweight() for one in strip] for strip in cells[1:]]
    assert weights == [
        ["normal", "normal"],
        ["bold", "bold"],
        ["normal", "bold"],
    ]
    assert cells[1, 1].get_color() != cells[3, 1].get_color()


def test_plot_rows_draws_a_number_near_the_reference_in_dark_ink():
    # Over the rows drawn, the quartiles of x are 0.15 and 6.25, so 5% of
    # the interquartile range is 0.305: 0.2 is near 0, and 5 is not.
    X = pd.DataFrame(
        {"x": [0.0, 0.2, 5.0, 10.0], "flag": [True, False, True, True]}
    )
    drawn = plotting.plot_rows(X, [0, 1, 2, 3], emphasize=0)
    cells = _cells(drawn)
    texts = cells[1:, 1]
    assert [one.get_fontweight() for one in texts] == ["bold"] + ["normal"] * 3
    ink, grey = _interp_style.INK, _interp_style.INK_SECONDARY
    assert [one.get_color() for one in texts] == [ink, ink, grey, grey]
    # A boolean is never near another: unequal ones are grey.
    assert cells[2, 2].get_color() == grey
    assert "in dark ink, a number within 5% of its column's" in drawn.caption


def test_plot_rows_prints_each_targets_difference_from_the_reference():
    drawn = plotting.plot_rows(
        _films(),
        [0, 1, 2],
        columns=["year"],
        targets=[2.85, 2.58, np.nan],
        emphasize=0,
    )
    assert [one.get_text() for one in _cells(drawn)[1:, 1]] == [
        "2.85",
        "2.58 (\N{MINUS SIGN}0.27)",
        "",
    ]
    np.testing.assert_array_equal(drawn.table["target"], [2.85, 2.58, np.nan])
    assert "with its difference from the reference row's" in drawn.caption
    plain = plotting.plot_rows(_films(), [0, 1], targets=[2.85, 2.58])
    assert _cells(plain)[2, 1].get_text() == "2.58"


def test_plot_rows_breaks_a_wide_header_at_its_middle_underscore():
    X = pd.DataFrame(
        {"a_long_column_name": [1.0], "short_name": ["a_wider_category"]}
    )
    drawn = plotting.plot_rows(X, [0])
    assert [one.get_text() for one in _cells(drawn)[0, 1:]] == [
        "a_long_\ncolumn_name",
        "short_name",
    ]
    assert list(drawn.table.columns) == ["row", *X.columns]
    one_line = plotting.plot_rows(X[["short_name"]], [0])
    assert drawn.figure.get_figheight() > one_line.figure.get_figheight()


def test_plot_rows_draws_a_rule_before_each_group_in_the_order_given():
    drawn = plotting.plot_rows(
        _films(), [0, 1, 2], columns=["year"], groups={"b": [2], "a": [0]}
    )
    assert list(drawn.table.index) == ["row 1", "row 2", "row 0"]
    assert list(drawn.table["group"].fillna("")) == ["", "b", "a"]
    assert list(drawn.rules) == ["b", "a"]
    for group, ax in drawn.rules.items():
        assert [one.get_gid() for one in ax.lines] == ["rule"]
        assert _texts(ax) == [group]
    # The rule ends above the top of the first strip of its group.
    ax = drawn.rules["b"]
    _, tops, _, _ = ax.get_gridspec().get_grid_positions(drawn.figure)
    assert ax.get_position().y0 >= tops[ax.get_subplotspec().rowspan.stop]


def test_plot_rows_of_tabular_columns_alone_is_shorter_than_with_images():
    tabular = plotting.plot_rows(_films(), [0, 1], columns=["year"])
    images = plotting.plot_rows(_films(), [0, 1], columns=["year", "poster"])
    assert tabular.figure.get_figheight() < images.figure.get_figheight()


def _neighbors(influence=(0.3, -0.5, 0.1, 0.0, -0.2, 0.6)):
    """A context explanation of the films' 3 rows by 6 context rows.

    Explained row 1 has ``influence``; the context rows are 0 to 5 of
    :func:`_context`, whose targets fall from 5 to 0.
    """
    values = np.zeros((1, N_ROWS, len(influence)))
    values[0, 1] = influence
    return interp.ContextExplanation(
        "loo",
        interp._check_metric("cde_loss"),
        values,
        np.arange(len(influence)),
        np.zeros((1, N_ROWS)),
        y_context=np.arange(len(influence), dtype=float)[::-1],
        y=np.arange(N_ROWS, dtype=float),
    )


def _context():
    """Six context rows of the films' columns."""
    return pd.concat([_films()] * 2, ignore_index=True)


@pytest.mark.parametrize(
    ("most", "helps", "hurts"), [(2, [5, 0], [1, 4]), (4, [5, 0, 2], [1, 4])]
)
def test_plot_neighbors_picks_the_rows_that_help_and_hurt_most_in_order(
    most, helps, hurts
):
    context = _neighbors()
    drawn = context.plot_neighbors(
        1, X=_films(), X_context=_context(), max_neighbors=most
    )
    labels = ["explained 1"] + [f"context {r}" for r in helps + hurts]
    assert list(drawn.table.index) == labels
    groups = ["helps"] * len(helps) + ["hurts"] * len(hurts)
    assert list(drawn.table["group"].fillna("")) == ["", *groups]
    np.testing.assert_array_equal(
        drawn.table["influence"].iloc[1:],
        context.values[0, 1, helps + hurts],
    )
    np.testing.assert_array_equal(
        drawn.table["target"], [1.0, *(5.0 - np.array(helps + hurts))]
    )
    cells = _cells(drawn)
    assert cells[1, 0].get_fontweight() == "bold"
    # Context row 5's target is 0, and the explained row's is 1.
    assert cells[1, 1].get_text() == "1"
    assert cells[2, 1].get_text() == "0 (\N{MINUS SIGN}1)"
    assert drawn.figure.get_suptitle().startswith(
        "Explained row 1: the context rows that most help and hurt"
    )
    assert "minus that without the row" in drawn.caption


def test_plot_neighbors_leaves_room_for_its_title_above_the_header():
    drawn = plotting.plot_neighbors(
        _neighbors(), 1, X=_films(), X_context=_context()
    )
    figure = drawn.figure
    renderer = figure.canvas.get_renderer()
    (title,) = figure.texts
    title = title.get_window_extent(renderer)
    header = max(one.get_window_extent(renderer).y1 for one in _cells(drawn)[0])
    assert title.y0 > header


def test_plot_neighbors_reads_the_modalities_the_explanation_keeps():
    X = _films().assign(code=["a.png", "b.png", "c.png"])
    context = dataclasses.replace(
        _neighbors(), modalities={**MODALITIES, "code": "text"}
    )
    drawn = context.plot_neighbors(1, X=X, X_context=pd.concat([X] * 2))
    assert drawn.table["code"].iloc[0] == "b.png"


def test_plot_rows_draws_a_large_image_from_a_capped_thumbnail(tmp_path):
    rng = np.random.default_rng(2)
    pixels = rng.integers(0, 256, size=(900, 600, 3), dtype=np.uint8)
    path = tmp_path / "large.png"
    Image.fromarray(pixels).save(path)
    X = pd.DataFrame(
        {
            "array": [pixels],
            "pillow": [Image.fromarray(pixels)],
            "path": [str(path)],
        }
    )
    modalities = dict.fromkeys(X.columns, "image")
    drawn = plotting.plot_rows(X, [0], modalities=modalities)
    for ax in drawn.axes[1, 1:]:
        (image,) = ax.get_images()
        shape = image.get_array().shape
        assert max(shape[:2]) <= 256
        assert shape[2] == 3
        assert shape[0] / shape[1] == pytest.approx(1.5, rel=0.01)


def test_plot_neighbors_default_columns_follow_the_explanations_ranking():
    X = _films().assign(a=1.0, b=2.0, c=3.0)
    features = ("year", "runtime", "a", "b", "c")
    values = np.zeros((1, N_ROWS, len(features)))
    values[0, 1] = [0.1, -0.9, 0.5, 0.05, -0.3]
    explanation = interp.Explanation(
        "permutation",
        interp._check_metric("cde_loss"),
        features,
        values,
        values.sum(axis=-1),
        None,
    )
    context = pd.concat([X] * 2, ignore_index=True)
    items = ["poster", "views", "tagline"]
    ranked = plotting.plot_neighbors(
        _neighbors(), 1, X=X, X_context=context, explanation=explanation
    )
    assert list(ranked.table.columns[4:]) == items + ["runtime", "a", "c"] + [
        "year"
    ]
    assert "largest absolute attribution" in ranked.caption
    first = plotting.plot_neighbors(_neighbors(), 1, X=X, X_context=context)
    assert list(first.table.columns[4:]) == items + ["year", "runtime", "a"] + [
        "b"
    ]


def test_plot_rows_names_columns_that_are_not_strings_by_their_str():
    X = pd.DataFrame({0: [np.zeros((4, 4, 3))] * 2, 1: [1.0, 2.0]})
    drawn = plotting.plot_rows(X, [0, 1], modalities={0: "image"})
    assert [one.get_text() for one in _cells(drawn)[0]] == ["row", "0", "1"]
    assert len(drawn.axes[1, 1].get_images()) == 1
    assert list(drawn.table["1"]) == ["1", "2"]


@pytest.mark.parametrize("table", [np.asarray, pd.DataFrame])
def test_plot_neighbors_names_unnamed_columns_as_explain_context_does(table):
    X = np.arange(2.0 * N_ROWS).reshape(N_ROWS, 2)
    X_context = np.arange(12.0).reshape(6, 2)
    drawn = plotting.plot_neighbors(
        _neighbors(), 1, X=table(X), X_context=table(X_context)
    )
    assert list(drawn.table.columns[-2:]) == ["x0", "x1"]
    assert list(drawn.table["x0"]) == ["2", "10", "0", "4", "2", "8"]
    with pytest.raises(ValueError, match="X must"):
        plotting.plot_neighbors(_neighbors(), 1, X=None, X_context=X_context)


@pytest.mark.parametrize(
    ("pixels", "shown"),
    [
        (np.ones((2, 2, 3), dtype=np.uint8), 1 / 255),
        (np.full((2, 2, 3), 32768, dtype=np.uint16), 32768 / 65535),
        (np.full((2, 2, 3), 51, dtype=np.int64), 51 / 255),
        (np.full((2, 2, 3), 1.5), 1.0),
    ],
)
def test_plot_rows_draws_an_image_on_the_range_of_its_type(pixels, shown):
    X = pd.DataFrame({"image": [pixels]})
    drawn = plotting.plot_rows(X, [0], modalities={"image": "image"})
    (image,) = drawn.axes[1, 1].get_images()
    np.testing.assert_allclose(image.get_array(), shown)


def test_inferred_items_leave_single_words_and_lists_of_words_tabular():
    X = pd.DataFrame(
        {
            "city": ["Paris", "Lyon"],
            "tags": [["a", "b"], ["c"]],
            "review": ["a fine film", "dull"],
            "views": [[1, 2, 3], [4, 5]],
        }
    )
    assert _figures.item_kinds(X) == {"review": "text", "views": "time"}


def test_plot_rows_writes_an_infinite_value_without_a_bar():
    drawn = plotting.plot_rows(
        _films(), [0, 1, 2], columns=["year"], values=[0.5, -np.inf, np.nan]
    )
    assert drawn.axes[1, 1].get_xlim() == (-1.05, 1.05)
    assert drawn.axes[2, 1] is None
    assert _cells(drawn)[2, 1].get_text() == "\N{MINUS SIGN}inf"
    assert drawn.axes[3, 1] is None
    assert _cells(drawn)[3, 1] is None


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("row", {}),
        ("group", {"groups": {"a": [0]}}),
        ("target", {"targets": [1.0]}),
        ("value", {"values": [1.0]}),
    ],
)
def test_plot_rows_refuses_a_column_named_as_one_of_its_own(name, options):
    X = pd.DataFrame({name: [1.0]})
    with pytest.raises(ValueError, match=f"'{name}'"):
        plotting.plot_rows(X, [0], **options)


def test_plot_rows_cells_are_as_wide_as_their_headers(monkeypatch):
    # DejaVu Sans ships with matplotlib and has a bold face, wider than its
    # regular one, as the headers are drawn.
    monkeypatch.setitem(_interp_style.RC_PARAMS, "font.family", ["DejaVu Sans"])
    # Matplotlib's own hinting and dpi, which widen a line over its
    # outlines; a matplotlibrc may set others.
    for key, value in {
        "text.hinting": "default",
        "figure.dpi": 100.0,
    }.items():
        monkeypatch.setitem(mpl.rcParams, key, value)
    long = "a column of a very long name, longer than any cell"
    X = pd.DataFrame(
        {
            f"series: {long}": [np.arange(4.0)],
            f"image: {long}": [np.zeros((2, 2, 3))],
            f"text: {long}": ["two words"],
            # Wrapped onto two lines, the wider as wide as the cell.
            f"number_{long.replace(' ', '_')}": [1.0],
        }
    )
    drawn = plotting.plot_rows(X, [0])
    renderer = drawn.figure.canvas.get_renderer()
    heads = _cells(drawn)[0]
    assert heads[-1].get_text().count("\n") == 1
    # Each cell ends where the next begins, the last at the figure's edge.
    ends = [one.get_position()[0] for one in heads[1:]] + [1.0]
    texts = drawn.figure.axes[0]
    for head, end in zip(heads[1:], ends[1:], strict=True):
        right = head.get_window_extent(renderer).x1
        assert right <= texts.transAxes.transform((end, 0.0))[0]


def test_plot_rows_takes_no_difference_of_an_infinite_target():
    infinite = plotting.plot_rows(
        _films(), [0, 1], targets=[np.inf, np.inf], emphasize=1
    )
    assert [one.get_text() for one in _cells(infinite)[1:, 1]] == [
        "inf",
        "inf",
    ]
    assert "difference" not in infinite.caption
    one = plotting.plot_rows(
        _films(), [0, 1], targets=[1.0, np.inf], emphasize=0
    )
    assert _cells(one)[2, 1].get_text() == "inf"


def test_plot_rows_compares_integers_in_their_own_column():
    # Read across a row with a float column, these two would be one float.
    X = pd.DataFrame({"id": [2**53 + 1, 2**53], "b": [0.5, 1.5]})
    drawn = plotting.plot_rows(X, [0, 1], emphasize=0)
    weights = [one.get_fontweight() for one in _cells(drawn)[1:, 1]]
    assert weights == ["bold", "normal"]


def test_plot_rows_reads_near_numbers_over_the_finite_ones():
    X = pd.DataFrame({"x": [1.0, np.inf, 1.02, 3.0, np.inf]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        drawn = plotting.plot_rows(X, range(5), emphasize=0)
    colours = [one.get_color() for one in _cells(drawn)[1:, 1]]
    ink, grey = _interp_style.INK, _interp_style.INK_SECONDARY
    assert colours == [ink, grey, ink, grey, grey]


def test_spectrum_modality_plots_with_rose_color_and_axis_label():
    assert _interp_style.MODALITY_COLORS["spectrum"] == "#bf5887"
    rng = np.random.default_rng(21)
    X = pd.DataFrame({"flux": [rng.normal(size=12) for _ in range(3)]})
    modalities = {"flux": "spectrum"}
    drawn_rows = plotting.plot_rows(X, [0, 1], modalities=modalities)
    assert drawn_rows.figure is not None

    explanation = interp.Explanation(
        "gradient",
        interp._check_metric("cde_loss"),
        ("flux",),
        rng.normal(size=(1, 3, 1)),
        rng.normal(size=(1, 3)),
        None,
        item_values={"flux": rng.normal(size=(1, 3, 12))},
        levels=("column",),
        sources=("flux",),
        modalities=modalities,
        y=np.arange(3, dtype=float),
    )
    drawn = plotting.plot_row(explanation, 0, X=X)
    assert drawn.panels["spectrum"].get_xlabel() == "position in the spectrum"
    plain_exp = dataclasses.replace(explanation, item_values={})
    drawn_plain = plotting.plot_row(plain_exp, 0, X=X)
    assert (
        drawn_plain.panels["spectrum"].get_xlabel()
        == "position in the spectrum"
    )
