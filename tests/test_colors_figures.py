import re

import pytest

import agreemint as am
from agreemint import colors as co


@pytest.fixture(autouse=True)
def _reset():
    am.reset_colors()
    yield
    am.reset_colors()


@pytest.mark.parametrize("given,expected", [
    ("#2A78D6", "#2a78d6"), ("2a78d6", "#2a78d6"), ("#27d", "#2277dd"),
    ((42, 120, 214), "#2a78d6"), ([42, 120, 214], "#2a78d6"), ((0.0, 0.5, 1.0), "#0080ff"),
    ((1, 1, 1), "#010101"),                        # ints are 0-255 even when small
    ((255, 0, 0, 0.5), "#ff0000"),                 # alpha ignored
    ("rgb(42, 120, 214)", "#2a78d6"), ("rgb(100%, 0%, 0%)", "#ff0000"), ("rgba(0,0,0,0.3)", "#000000"),
])
def test_to_hex(given, expected):
    assert co.to_hex(given) == expected


@pytest.mark.parametrize("bad", ["#12345", "notacolour", (300, 0, 0), (-1, 0, 0), (1, 2), 7])
def test_to_hex_rejects(bad):
    with pytest.raises(ValueError):
        co.to_hex(bad)


def test_named_colours_with_matplotlib():
    pytest.importorskip("matplotlib")
    assert co.to_hex("red") == "#ff0000"


def test_palette_and_ramp_defaults_and_overrides():
    assert co.palette() == co.DEFAULT_COLORS and co.ramp() == co.DEFAULT_RAMP
    assert co.palette("#ff0000") == ["#ff0000"]
    assert co.palette([(255, 0, 0), "00ff00"]) == ["#ff0000", "#00ff00"]
    one = co.ramp("#2a78d6")
    assert len(one) == 4 and one[2] == "#2a78d6"   # light -> the colour -> dark
    assert co.ramp(["#ffffff", (0, 0, 0)]) == ["#ffffff", "#000000"]
    with pytest.raises(ValueError):
        co.ramp(["#ffffff"])
    am.set_colors(colors=["#123456"], ramp="#654321")
    assert co.palette() == ["#123456"] and co.ramp()[2] == "#654321"
    with pytest.raises(ValueError):
        am.set_colors(colors=["nope"])


def test_setting_one_colour_option_keeps_the_other():
    am.set_colors(colors=["#123456"])
    am.set_colors(ramp="#654321")                                           # the colours stay
    assert co.palette() == ["#123456"] and co.ramp()[2] == "#654321"
    am.set_colors(colors=["#abcdef"])                                       # the ramp stays
    assert co.palette() == ["#abcdef"] and co.ramp()[2] == "#654321"
    with pytest.raises(ValueError):
        am.set_colors(colors=["#000000"], ramp=["#ffffff"])                  # a one-colour ramp: neither changes
    assert co.palette() == ["#abcdef"] and co.ramp()[2] == "#654321"
    am.reset_colors()
    assert co.palette() == co.DEFAULT_COLORS and co.ramp() == co.DEFAULT_RAMP


def test_ink_and_interpolation():
    assert co.ink_on("#ffffff") == "#0b0b0b" and co.ink_on("#0d366b") == "#ffffff"
    assert co.interpolate(["#000000", "#ffffff"], 0.5) == "#808080"
    assert co.interpolate(["#000000", "#ffffff"], 2) == "#ffffff"


def _ag():
    ref = {i: [(("pizza", 4, 9), "positive" if i % 3 else "negative")] for i in range(30)}
    other = {i: [(("pizza", 4, 9), "positive")] for i in range(30)}
    third = {i: ([(("the pizza", 0, 9), "positive")] if i % 2 else v) for i, v in ref.items()}
    return am.Agreement({"lead": ref, "ana": other, "ion": third}, am.atsa(), bootstrap=0)


def test_audit_uses_given_colours():
    html = _ag().audit(reference="lead", block_size=10, colors=["#ff0000", (0, 128, 0)], ramp=["#ffffff", "#800080"])
    assert "--s1:#ff0000;--s2:#008000" in html
    cells = re.findall(r'rx="4" fill="(#[0-9a-f]{6})"', html)
    assert len(cells) >= 9
    for c in cells:                                          # every cell on the white -> purple scale: r == b
        r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
        assert abs(r - b) <= 1 and g <= r, c
    default = _ag().audit()
    assert "--s1:#ff0000" not in default and "--s1:#0e9f75" in default


def test_default_palette_is_mint():
    assert co.DEFAULT_COLORS[0] == "#0e9f75"                  # slot 1: the mint of the logo
    assert co.DEFAULT_COLORS[1] == "#8861d0"                  # slot 2: the lavender of the logo
    ramp = co.ramp()
    assert len(ramp) == 8 and ramp[0] == "#edf5f1" and ramp[-1] == "#04513a"
    lightness = [sum(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in ramp]
    assert lightness == sorted(lightness, reverse=True)       # light -> dark
    html = am.Agreement({"a": {1: "x", 2: "y"}, "b": {1: "x", 2: "x"}}).audit()
    assert "--info-line:#0e9f75" in html and "--s1:#0e9f75" in html and "--info-line:#2a78d6" not in html


def test_figures_directory_pdf_default(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    out = tmp_path / "figs"
    paths = _ag().figures(out, reference="lead", block_size=10, threshold=0.5)
    names = sorted(p.name for p in paths)
    assert names == ["blocks_lead.pdf", "confusion.pdf", "elements.pdf", "pairwise_detection_f1.pdf",
                     "pairwise_score.pdf"]
    for p in paths:
        data = p.read_bytes()
        assert data.startswith(b"%PDF") and len(data) > 1000
    # text stays text: TrueType fonts embedded (fonttype 42), not outlines
    assert re.search(rb"/FontFile2|/TrueType", (out / "elements.pdf").read_bytes())


def test_figures_png_and_several_formats(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    paths = _ag().figures(tmp_path, format="png", colors=["#ff0000"], ramp="#008000", dpi=100)
    assert all(p.suffix == ".png" and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in paths)
    both = am.Agreement({"A": {0: "x", 1: "y"}, "B": {0: "x", 1: "x"}}).figures(tmp_path / "two", format=["pdf", "svg"])
    assert sorted(p.name for p in both) == ["confusion.pdf", "confusion.svg"]   # 2 annotators, single labels
    with pytest.raises(ValueError, match="format"):
        _ag().figures(tmp_path, format="jpg")
    with pytest.raises(ValueError, match="colour"):
        _ag().figures(tmp_path, colors=["#zzzzzz"])


def test_plot_functions_take_colours_and_save(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    from agreemint import plot
    ax = plot.elements(_ag(), colors=[(255, 0, 0)], save=tmp_path / "e.png")
    assert to_hex(ax.patches[0].get_facecolor()) == "#ff0000"
    assert (tmp_path / "e.png").exists()
    plt.close(ax.figure)
    ax = plot.blocks(_ag(), "lead", 10, colors=["#00ff00", "#0000ff"])
    assert [to_hex(line.get_color()) for line in ax.get_lines()[:2]] == ["#00ff00", "#0000ff"]
    plt.close(ax.figure)
