"""Shared style and registry of the paper figures.

Main-text figures go to figures/paper/<name>.pdf, appendix figures to figures/appendix/<name>.pdf,
each with a preview PNG in preview/. Every color comes from COLOR at draw time, never a hex literal.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import yaml

from figures import figstyle
from src import figdata

VENUE = "aaai2024"
W = 6.975  # AAAI text width, inches
W_COL = 3.3  # AAAI column width, inches
BIG, SMALL = 7, 6  # the two text sizes of every paper figure


def _components() -> dict:
    """The palette names plus every component of .figstyle/colors.yaml, resolved to hex by figstyle."""
    path = Path(figstyle.__file__).parent / ".figstyle" / "colors.yaml"
    names = yaml.safe_load(path.read_text())["components"]
    return {**figstyle.PALETTE, **{k: figstyle.color(k) for k in names}}


_PAPER = _components()
COLOR = {
    "bg": "white",
    "fg": "black",
    "muted": "#555555",
    "faint": "#9A9A9A",
    "edge": "#AAAAAA",
    "grid": "#DDDDDD",
    **_PAPER,
}


def paper(height: float, mode: str = "paper", width: str = "full"):
    """A light, engine-less figure of the given height in inches.

    width="full" spans the text width, width="half" one column. The fonts are the venue's, as in
    the figures that call figstyle.apply themselves (LaTeX Times where LaTeX is installed).
    mode="appendix" makes a registered figure save to figures/appendix/.
    """
    plt.rcdefaults()
    figstyle.apply(venue=VENUE, width=width, mode=mode)
    plt.rcParams.update(
        {
            "font.size": SMALL,
            "axes.labelsize": BIG,
            "axes.titlesize": BIG,
            "xtick.labelsize": SMALL,
            "ytick.labelsize": SMALL,
            "legend.fontsize": SMALL,
            "figure.constrained_layout.use": False,
            "savefig.bbox": "standard",
        }
    )
    fig = plt.figure(figsize=(W if width == "full" else W_COL, height))
    fig.set_layout_engine("none")
    fig.W, fig.H = fig.get_figwidth(), height
    return fig


def ax_in(fig, x, y, w, h):
    """Axes at x, y (inches from the top-left corner) of size w x h inches."""
    return fig.add_axes([x / fig.W, 1 - (y + h) / fig.H, w / fig.W, h / fig.H])


def fx(fig, x, y):
    """Inch position from the top-left corner in figure fractions."""
    return x / fig.W, 1 - y / fig.H


def text(fig, x, y, s, **kw):
    """Text at an inch position from the top-left corner."""
    kw.setdefault("fontsize", SMALL)
    kw.setdefault("color", COLOR["fg"])
    return fig.text(*fx(fig, x, y), s, **kw)


def label(fig, x, y, letter, title):
    """Panel header "(a) title" at an inch position, in the form of every paper figure."""
    return text(
        fig,
        x,
        y,
        f"({letter}) {title}",
        fontsize=figstyle.PANEL_LABEL_SIZE,
        fontweight="bold",
        ha="left",
        va="top",
    )


# ---------------------------------------------------------------- registry
@dataclass
class Figure:
    """A registered figure: the bundles it reads and how to draw it."""

    name: str
    reads: tuple
    mode: str
    draw: object


FIGURES: dict = {}
UNDECLARED: dict = {}  # with FIGURES_RECORD_READS=1: loads a figure did not declare


def figure(name: str, reads, mode: str = "paper"):
    """Register a paper figure function fn(bundle reads[0]) -> figure under name.

    Main-text figures are saved to figures/paper/, appendix figures to figures/appendix/.
    """

    def register(fn):
        def draw_and_save():
            fig = fn(figdata.load(reads[0]))
            figstyle.save_fig(fig, name, figdir="figures/paper" if mode == "paper" else "figures")
            plt.close(fig)

        FIGURES[name] = Figure(name, tuple(reads), mode, draw_and_save)
        return fn

    return register


@contextmanager
def _declared_only(fig: Figure):
    """While a figure draws, loading a bundle it did not declare raises, so reads cannot go stale."""
    load = figdata.load

    def checked(bundle, *args, **kwargs):
        if bundle not in fig.reads:
            if not os.environ.get("FIGURES_RECORD_READS"):
                raise RuntimeError(
                    f"figure {fig.name!r} loads bundle {bundle!r} but does not declare it"
                )
            UNDECLARED.setdefault(fig.name, set()).add(bundle)  # for filling in reads
        return load(bundle, *args, **kwargs)

    figdata.load = checked
    try:
        yield
    finally:
        figdata.load = load


def draw(name: str):
    """Draw and save one registered figure."""
    fig = FIGURES[name]
    with _declared_only(fig):
        fig.draw()
