"""Drawing helpers shared by the paper figure scripts (from the former src/paper_figures.py)."""

from __future__ import annotations


import matplotlib
import matplotlib.patches
import matplotlib.patheffects
import numpy as np

from figures import figstyle
from src.export.figstats import (
    cifar_rgb,
)


IMAGE_SIDE = 28


# One size for every panel label ("(a)", "(b)", ...) and its inline description,
# so the labels match across all paper figures (see figstyle.PANEL_LABEL_SIZE).
PANEL_LABEL = figstyle.PANEL_LABEL_SIZE


def tint(hex_color, amount):
    """Blend a color toward white (0 keeps it, 1 makes it white)."""
    rgb = np.array(matplotlib.colors.to_rgb(hex_color))
    return tuple(rgb + (1.0 - rgb) * amount)


def seq_cmap(hex_color, name):
    """white -> color -> near-black sequential map (keeps class identity)."""
    rgb = np.array(matplotlib.colors.to_rgb(hex_color))
    return matplotlib.colors.LinearSegmentedColormap.from_list(
        name, [(1, 1, 1), tuple(rgb + (1 - rgb) * 0.45), tuple(rgb), tuple(rgb * 0.35)]
    )


def digit_colors(digit_order, c_even, c_odd):
    """Parity gives the hue, order within a parity gives the shade."""
    out, seen = {}, {0: 0, 1: 0}
    for d in digit_order:
        base = c_even if d % 2 == 0 else c_odd
        out[d] = base if seen[d % 2] == 0 else tint(base, 0.55)
        seen[d % 2] += 1
    return out


def show_map(ax, M, cmap, pct=99.3, gamma=0.62):
    ax.imshow(
        M,
        cmap=cmap,
        interpolation="nearest",
        norm=matplotlib.colors.PowerNorm(gamma, vmin=0, vmax=np.percentile(M, pct)),
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("0.6")
        s.set_linewidth(0.4)


def row_label(fig, spec, text, color="k"):
    """Axis-off cell used as a row label (keeps an image grid perfectly aligned)."""
    ax = fig.add_subplot(spec)
    ax.set_axis_off()
    ax.text(
        1.0, 0.5, text, transform=ax.transAxes, ha="right", va="center", color=color, fontsize=6.5
    )
    return ax


def pruning_panel_multi(ax, P, xmax=10.0, legend_loc="upper right", legend_y=0.62):
    """Causal check for the ten-class settings (Fig. 6f, Fig. Bd), same grammar
    as Fig. 2e: prune the weights BFT ranks most important for one class circuit
    and read the per-class accuracy. Most-important pruning collapses the target
    class within ~1% of weights (solid) while the other nine classes degrade far
    less (dashed); pruning the same count of least-important weights leaves the
    network intact (dotted). All curves are flat beyond `xmax`, so the x-axis is
    clipped there (the sweep continues to 50%)."""
    fr = np.asarray(P["fractions"]) * 100.0  # % of connections pruned
    keep = fr <= xmax + 1e-9
    fr = fr[keep]
    C_TOP, C_BOT = figstyle.color("ours"), figstyle.color("bft_bottom")
    bt, bb = P["methods"]["bft_top"], P["methods"]["bft_bottom"]
    chance = 1.0 / int(P["n_classes"])

    # both bands around the chance line are occupied (bystander dashes above,
    # collapsed target below), so the line is not labeled in-plot: panel (d) of
    # Fig. 6 labels the same grey dashes, and the caption names it
    ax.axhline(chance, color="0.8", lw=0.5, ls=(0, (3, 2)), zorder=0)
    ax.fill_between(
        fr,
        (bt["target_mean"] - bt["target_sd"])[keep],
        (bt["target_mean"] + bt["target_sd"])[keep],
        color=C_TOP,
        alpha=0.15,
        lw=0,
    )
    ax.plot(
        fr,
        bt["target_mean"][keep],
        "-o",
        ms=2.2,
        lw=1.3,
        color=C_TOP,
        zorder=4,
        label="most imp. · pruned class",
    )
    ax.plot(
        fr,
        bt["bystander_mean"][keep],
        "--",
        lw=1.2,
        color=C_TOP,
        zorder=3,
        label="most imp. · other classes",
    )
    ax.plot(
        fr,
        bb["target_mean"][keep],
        ":",
        lw=1.3,
        color=C_BOT,
        zorder=2,
        label="least imp. · pruned class",
    )

    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.02, 1.06)
    ax.set_xticks([0, 5, 10])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", ".5", "1"])
    pct = r"\%" if matplotlib.rcParams["text.usetex"] else "%"  # bare % is a LaTeX comment
    ax.set_xlabel(f"{pct} weights pruned", labelpad=1, fontsize=6)
    ax.set_ylabel("class accuracy", labelpad=1, fontsize=6)
    ax.tick_params(length=1.5, pad=1, labelsize=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # legend in the empty band between the least-imp. curve (stays high) and the
    # bystander dashes (settle just above chance)
    ax.legend(
        loc=legend_loc,
        fontsize=6,
        frameon=False,
        handlelength=1.3,
        handletextpad=0.4,
        labelspacing=0.15,
        borderaxespad=0.0,
        bbox_to_anchor=(1.0, legend_y),
        bbox_transform=ax.transAxes,
    )


def class_colors(classes):
    """Per-class hues for classes that have no color of their own (ten CIFAR
    categories, ten digits). Defined in .figstyle/colors.yaml as class_0..9."""
    return {int(c): figstyle.color(f"class_{i % 10}") for i, c in enumerate(classes)}


def style_matrix_axes(ax):
    for s in ax.spines.values():
        s.set_color("0.6")
        s.set_linewidth(0.4)
    ax.tick_params(length=1.5, pad=1)


CNN_LAYER_LABEL = {
    "classifier": "classifier",
    "features.12": "conv4",
    "features.8": "conv3",
    "features.4": "conv2",
    "features.0": "conv1",
}


def montage(D, imgs, nrow, ncol, pad=1, bg=1.0):
    """Tile the first nrow*ncol images of (T, 3, H, W) into one RGB array."""
    h, w = imgs.shape[-2:]
    out = np.full(
        (nrow * h + (nrow - 1) * pad, ncol * w + (ncol - 1) * pad, 3), bg, dtype=np.float32
    )
    for i in range(min(nrow * ncol, len(imgs))):
        r, c = divmod(i, ncol)
        out[r * (h + pad) : r * (h + pad) + h, c * (w + pad) : c * (w + pad) + w] = cifar_rgb(
            D, imgs[i]
        )
    return out


def stim_panel(fig, spec, D, imgs, nrow, ncol, *, ec="0.6", lw=0.4):
    ax = fig.add_subplot(spec)
    ax.imshow(montage(D, imgs, nrow, ncol), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(ec)
        s.set_linewidth(lw)
    return ax


def hcat(tiles, gaps, bg=1.0):
    """Lay (h, w, 3) tiles of equal height side by side, with per-gap spacing."""
    h = tiles[0].shape[0]
    W = sum(t.shape[1] for t in tiles) + int(sum(gaps))
    out = np.full((h, W, 3), bg, np.float32)
    x = 0
    for i, t in enumerate(tiles):
        out[:, x : x + t.shape[1]] = t
        x += t.shape[1] + (int(gaps[i]) if i < len(gaps) else 0)
    return out


def strip_axes(fig, spec, comp, *, top=0, bottom=0):
    """One axes holding a composite image, with room reserved for text above
    and below it — keeps image blocks out of nested aspect-locked gridspecs."""
    ax = fig.add_subplot(spec)
    ax.imshow(comp, interpolation="nearest")
    ax.set_xlim(-0.5, comp.shape[1] - 0.5)
    ax.set_ylim(comp.shape[0] - 0.5 + bottom, -0.5 - top)
    ax.set_axis_off()
    return ax


VAL_NA = {  # why a panel is empty, keyed by the capability flag
    "recon": "no causal reconstruction:\nlayer-dict trace has no model to re-run",
    "roundtrip": "no NNLS round-trip:\nnot defined through attention nodes",
}


def _val_na(ax, msg):
    """A panel this model cannot supply — say so rather than leaving a hole.

    The dashed frame is what makes the gap read as deliberate: the five model
    figures share one layout, so an empty cell has to look empty *on purpose*.
    """
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("0.85")
        s.set_linewidth(0.5)
        s.set_linestyle((0, (2, 2)))
    ax.text(
        0.5,
        0.5,
        msg,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6,
        color="0.5",
        style="italic",
        linespacing=1.35,
    )


# fingerprint dims store the BFT layer index; map it to the same fire-module name.
IMAGENET_FP_LAYER = {
    9: "classifier",
    8: "fire9",
    7: "fire8",
    6: "fire7",
    5: "fire6",
    4: "fire5",
    3: "fire4",
    2: "fire3",
    1: "fire2",
    0: "conv1",
}
