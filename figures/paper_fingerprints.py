"""Paper figures of the fingerprints: fig4_fingerprints_main, figfp_ood, figfp_structure."""

from __future__ import annotations


import matplotlib
import matplotlib.patches
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np

from figures import figstyle
from figures.style import figure
from src.export.figstats import (
    unit,
)
from figures.panels import (
    PANEL_LABEL,
    _val_na,
    class_colors,
    digit_colors,
    seq_cmap,
)


# the stats bundle (src/pipeline/bundle_stages.py) that goes with each fingerprints bundle
_STATS = {
    "nb01_fingerprints": "mlp_even_odd_stats",
    "nb02_fingerprints": "mlp_digit_stats",
    "nb03_fingerprints": "cnn_cifar_stats",
    "nb04_fingerprints": "vit_mnist_stats",
    "nb05_fingerprints": "imagenet_cnn_stats",
}


def pca_panel(ax, rep, colors, *, title=None, order=None, s=2.2, alpha=0.75, sil=True, note=None):
    """One 2-D embedding panel: dots colored by class, no ticks (PCA units carry
    no meaning), explained variance on the axes. rep is one representation of a
    stats bundle's embedding: coords, evr, labels, sil."""
    coords, evr = np.asarray(rep["coords"]), rep["evr"]
    labels = np.asarray(rep["labels"])
    for c in order if order is not None else np.unique(labels):
        m = labels == c
        ax.scatter(
            coords[m, 0],
            coords[m, 1],
            s=s,
            color=colors[int(c)],
            edgecolor="none",
            alpha=alpha,
            linewidths=0,
            rasterized=True,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(f"PC 1 (var {evr[0]:.2f})", labelpad=1, fontsize=6)
    ax.set_ylabel(f"PC 2 (var {evr[1]:.2f})", labelpad=1, fontsize=6)
    for s_ in ax.spines.values():
        s_.set_color("0.6")
        s_.set_linewidth(0.4)
    if title:
        ax.set_title(title, pad=1.5, fontsize=6.5)
    txt = note
    if sil:
        txt = f"sil {rep['sil']:.2f}" + (f"\n{note}" if note else "")
    if txt:
        ax.text(
            0.035,
            0.975,
            txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6,
            linespacing=1.2,
            color="0.15",
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8),
        )
    return coords


def ramp_cmap(hex_color, name):
    """white -> color, gentle 5-stop ramp (similarity matrices)."""
    p = np.array(matplotlib.colors.to_rgb(hex_color))
    return matplotlib.colors.LinearSegmentedColormap.from_list(
        name,
        [
            (1, 1, 1),
            tuple(p + (1 - p) * 0.78),
            tuple(p + (1 - p) * 0.42),
            tuple(p),
            tuple(p * 0.55),
        ],
    )


def mlp_factor_tree(ax, D, digit=None, amax=None, label=None, label_color="0.2", show_layers=True):
    """The 13 factors of the 8x4 MLP trace as the tree they form: the output
    layer's two factors branch into L2 factors and those into L1 factors.

    One node per column of the fingerprint heatmap, laid out left to right in the
    same L3->L2->L1 order — the picture of where the heatmap's columns come from.

    Without `digit` the nodes are shaded by each factor's mean loading over all
    digits. With one, they are shaded by how strongly *that* digit drives the
    factor, so drawing the same tree for two digits shows the fingerprint changing
    with the stimulus: an even digit lights the even branch, an odd digit the odd
    one. Pass a shared `amax` so the two copies stay on one intensity scale.
    """
    dims = D["dims"]
    C_EVEN, C_ODD = figstyle.color("even"), figstyle.color("odd")
    CMAP = {"even": seq_cmap(C_EVEN, "ev"), "odd": seq_cmap(C_ODD, "od")}

    # each factor's share of a fingerprint — the columns of the heatmap
    M = D["fp_mean_by_digit"]
    Mn = M / M.sum(1, keepdims=True)
    if digit is None:
        act = Mn.mean(0)
    else:
        act = Mn[[int(d) for d in D["digit_order"]].index(int(digit))]
    amax = float(act.max()) if amax is None else float(amax)

    # left to right in the trace's direction; a layer the fingerprint does not
    # reach (L1 under the top-2 slice) is dropped rather than drawn empty
    LAYERS = [li for li in (2, 1, 0) if (np.asarray(dims)[:, 0] == li).any()]
    BLOCKS = [
        ("even", C_EVEN, list(D["cols_even"]), 0.755),
        ("odd", C_ODD, list(D["cols_odd"]), 0.215),
    ]
    SPREAD = {2: 0.0, 1: 0.115, 0: 0.115}  # vertical step between sibling factors

    for name, col, cols, yc in BLOCKS:
        # columns of this circuit, grouped by layer and kept in bundle order
        by_layer = {li: [c for c in cols if int(dims[c, 0]) == li] for li in LAYERS}
        pos = {}
        for xi, li in enumerate(LAYERS):
            ks = by_layer[li]
            step = SPREAD[li] if len(ks) > 1 else 0.0
            ys = yc - step * (np.arange(len(ks)) - (len(ks) - 1) / 2)
            for c, y in zip(ks, ys):
                pos[c] = (float(xi), float(y))

        # edges: only the top-lambda factor of a node branches (n_branches=1 below
        # the output), so every factor of a layer hangs off its parent's factor 0
        for li_par, li_ch in zip(LAYERS, LAYERS[1:]):
            if not by_layer[li_par] or not by_layer[li_ch]:
                continue
            x0, y0 = pos[by_layer[li_par][0]]
            for c in by_layer[li_ch]:
                x1, y1 = pos[c]
                ax.plot(
                    [x0, x1],
                    [y0, y1],
                    color=col,
                    lw=0.55,
                    alpha=0.55,
                    zorder=1,
                    solid_capstyle="round",
                )

        for c, (x, y) in pos.items():
            v = float(act[c]) / (amax + 1e-12)
            ax.scatter(
                [x],
                [y],
                s=11 + 62 * v,
                zorder=3,
                linewidths=0.4,
                edgecolors="0.3",
                c=[CMAP[name](0.16 + 0.72 * v)],
            )
        ax.text(-0.17, yc, name, ha="right", va="center", fontsize=6.5, color=col)

    if label:
        ax.text(-0.78, 1.20, label, ha="left", va="top", fontsize=6.5, color=label_color)
    xmax = len(LAYERS) - 1 + 0.30
    if not show_layers:
        ax.set_xlim(-0.78, xmax)
        ax.set_ylim(-0.06, 1.30 if label else 1.06)
        ax.axis("off")
        return
    for xi, li in enumerate(LAYERS):
        n = int((dims[:, 0] == li).sum())
        # layer and factor count on one line — stacked they collide once the tree
        # is drawn at half height (two copies in one cell)
        ax.text(xi, -0.045, rf"$L_{{{li + 1}}}$ ({n})", ha="center", va="top", fontsize=6.5)
    ax.set_xlim(-0.78, xmax)
    ax.set_ylim(-0.24, 1.30 if label else 1.06)
    ax.axis("off")


def mlp_fp_heatmap(ax, D, digit_color):
    """Mean fingerprint per digit for the 8x4 MLP, columns grouped by circuit
    (blue even, red odd) then layer — the introduction to what a fingerprint is."""
    DIGIT_ORDER = list(D["digit_order"])
    COL_ORDER, N_EV = list(D["col_order"]), int(D["n_ev"])
    COLS_EVEN, COLS_ODD = list(D["cols_even"]), list(D["cols_odd"])
    dims = D["dims"]
    C_EVEN, C_ODD = figstyle.color("even"), figstyle.color("odd")
    CMAP_EVEN, CMAP_ODD = seq_cmap(C_EVEN, "ev"), seq_cmap(C_ODD, "od")

    def layer_groups(cols):
        out, s = [], 0
        for i in range(1, len(cols) + 1):
            if i == len(cols) or dims[cols[i], 0] != dims[cols[s], 0]:
                out.append((s, i, int(dims[cols[s], 0])))
                s = i
        return out

    M = D["fp_mean_by_digit"]
    M = M / M.sum(1, keepdims=True)
    Mo = M[:, COL_ORDER]
    _col = np.arange(len(COL_ORDER))
    ax.imshow(
        np.where(_col < N_EV, Mo, np.nan),
        cmap=CMAP_EVEN,
        vmin=0,
        vmax=Mo.max(),
        aspect="auto",
        interpolation="nearest",
    )
    ax.imshow(
        np.where(_col >= N_EV, Mo, np.nan),
        cmap=CMAP_ODD,
        vmin=0,
        vmax=Mo.max(),
        aspect="auto",
        interpolation="nearest",
    )
    ax.axvline(N_EV - 0.5, color="0.25", lw=0.8)
    for off, cols in ((0, COLS_EVEN), (N_EV, COLS_ODD)):
        for s0, s1, lay in layer_groups(cols):
            if s0:
                ax.axvline(off + s0 - 0.5, color="0.75", lw=0.4)
            ax.text(
                off + (s0 + s1 - 1) / 2,
                len(DIGIT_ORDER) - 0.35,
                rf"$L_{{{lay + 1}}}$",
                ha="center",
                va="top",
                fontsize=6.0,
            )
    ax.set_xticks([])
    ax.set_yticks(range(len(DIGIT_ORDER)))
    ax.set_yticklabels(DIGIT_ORDER)
    for t, d in zip(ax.get_yticklabels(), DIGIT_ORDER):
        t.set_color(digit_color[d])
    ax.set_ylabel("stimulus digit", labelpad=1)
    ax.set_xlabel("factor, by circuit and layer", labelpad=2)
    ax.tick_params(length=1.5, pad=1)
    for s in ax.spines.values():
        s.set_color("0.6")
        s.set_linewidth(0.4)
    ax.text(
        (N_EV - 1) / 2, -0.72, "even circuit", ha="center", va="bottom", color=C_EVEN, fontsize=6.5
    )
    ax.text(
        (N_EV + len(COL_ORDER) - 1) / 2,
        -0.72,
        "odd circuit",
        ha="center",
        va="bottom",
        color=C_ODD,
        fontsize=6.5,
    )
    ax.set_ylim(len(DIGIT_ORDER) + 0.25, -1.1)


def mlp_heldout(ax, D, digit_color, c_even, c_odd, r_ood):
    """Held-out digits: the odd-circuit share of the fingerprint tracks the
    network's own P(odd), not the true parity."""
    ax.plot([0, 1], [0, 1], color="0.7", lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    for d, x, y in D["id_pts"]:
        ax.scatter(
            x, y, s=13, facecolor="none", edgecolor=digit_color[int(d)], linewidths=0.8, zorder=2
        )
    LBL_OFF = {
        2: (3.4, -1.0),
        5: (2.0, -6.4),
        6: (3.4, -1.0),
        7: (-1.5, -6.4),
        8: (3.4, -1.0),
        9: (3.4, -1.0),
    }
    for d, x, y in D["ood_pts"]:
        d = int(d)
        c = c_even if d % 2 == 0 else c_odd
        ax.scatter(x, y, s=15, color=c, edgecolor="none", zorder=3)
        ax.annotate(
            str(d),
            (x, y),
            textcoords="offset points",
            xytext=LBL_OFF.get(d, (3.4, -1.0)),
            fontsize=6.5,
            color=c,
        )
    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.06, 1.06)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("P(network says odd)", labelpad=1)
    ax.set_ylabel("odd-circuit share", labelpad=1)
    ax.tick_params(length=1.5, pad=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(
        0.04, 0.97, rf"$r={r_ood:.3f}$", transform=ax.transAxes, ha="left", va="top", fontsize=6.5
    )
    ax.scatter(
        [], [], s=13, facecolor="none", edgecolor="0.45", linewidths=0.8, label="trained digits"
    )
    ax.scatter([], [], s=15, color="0.45", edgecolor="none", label="held-out digits")
    ax.legend(
        fontsize=6,
        frameon=False,
        loc="lower right",
        handlelength=0.9,
        handletextpad=0.3,
        borderpad=0.1,
        labelspacing=0.2,
        borderaxespad=0.2,
    )


@figure(
    "fig4_fingerprints_main",
    reads=[
        "nb03_fingerprints",
        "nb01_fingerprints",
        "nb05_fingerprints",
        "cnn_cifar_stats",
        "imagenet_cnn_stats",
    ],
    mode="paper",
)
def fig4_fingerprints_main(D):
    """Message: a BFT fingerprint is the vector of factor loadings a stimulus
    evokes; on the legible 8x4 MLP (a) it is a class-structured code and (b) its
    columns are the circuits BFT finds; on the CIFAR-10 CNN (c-f) the 156-d
    fingerprint stays class-structured and is as class-separable as the network's
    own 256-d penultimate activations."""
    from src import figdata

    D_mlp = figdata.load("nb01_fingerprints")

    # -- CNN (this bundle) --
    N_CLASSES = int(D["n_classes"])
    CLS = list(D["class_names"])
    COL_ORDER, BLK_EDGE, BLK_START, BLOCK_SIZES = _cnn_fp_blocks(D)
    C_BFT = figstyle.color("ours")
    CMAP = ramp_cmap(C_BFT, "bft")
    CCOL = class_colors(range(N_CLASSES))
    n_factors = int(D["n_factors"])
    CNN_STATS = figdata.load("cnn_cifar_stats")["embedding"]
    EMB = CNN_STATS if "act" in CNN_STATS else None

    # -- MLP intro --
    DIGIT_ORDER = list(D_mlp["digit_order"])
    C_EVEN, C_ODD = figstyle.color("even"), figstyle.color("odd")
    DIGIT_COLOR = digit_colors(DIGIT_ORDER, C_EVEN, C_ODD)

    # -- ImageNet (third row): the same code on a pretrained 1000-way SqueezeNet --
    D_img = figdata.load("nb05_fingerprints")
    list(D_img["class_names"])
    N_IMG = int(D_img["n_classes"])
    ICOL = class_colors(range(N_IMG))
    IMG_STATS = figdata.load("imagenet_cnn_stats")["embedding"]
    IMG_EMB = IMG_STATS if "act" in IMG_STATS else None

    W, SP = 6.975, 0.13
    # rows 2-3 (the CIFAR and ImageNet embedding panels) are stretch-to-fit
    # scatters/heatmaps, so they can be shorter than row 1 without losing detail.
    rows = [SP, 1.30, SP, 1.12, SP, 1.12]
    figstyle.apply(
        venue="aaai2024",
        width="full",
        nrows=1,
        ncols=1,
        mode="paper",
        height_to_width_ratio=sum(rows) / W,
    )
    fig = plt.figure()
    # NOTE: wspace/hspace must not be passed to subgridspec() (silently disables
    # constrained_layout in mpl 3.10) — inner spacing is set on the layout engine.
    fig.set_layout_engine("constrained", h_pad=0.012, w_pad=0.014, hspace=0.02, wspace=0.03)
    gs = fig.add_gridspec(6, 1, height_ratios=rows, hspace=0.02)
    sp1 = fig.add_subplot(gs[0])
    sp1.set_axis_off()
    sp2 = fig.add_subplot(gs[2])
    sp2.set_axis_off()
    sp3 = fig.add_subplot(gs[4])
    sp3.set_axis_off()
    gs_top = gs[1].subgridspec(1, 3, width_ratios=[1.10, 1.00, 2.10])
    gs_bot = gs[3].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.12])
    gs_img = gs[5].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.30])

    # (a) where a fingerprint's entries come from: the same factor tree lit up by
    # two different stimuli — a 0 (even) and a 1 (odd). Node shade is how strongly
    # that digit drives the factor, on one shared scale, so the pair *is* the
    # fingerprint: the even branch lights for the 0, the odd branch for the 1.
    A_DIGITS = [0, 1]
    _Mn = D_mlp["fp_mean_by_digit"]
    _Mn = _Mn / _Mn.sum(1, keepdims=True)
    _dord = [int(d) for d in D_mlp["digit_order"]]
    A_MAX = max(float(_Mn[_dord.index(d)].max()) for d in A_DIGITS)
    gsa = gs_top[0, 0].subgridspec(len(A_DIGITS), 1)
    ax_a = None
    for _i, _dg in enumerate(A_DIGITS):
        _axt = fig.add_subplot(gsa[_i, 0])
        mlp_factor_tree(
            _axt,
            D_mlp,
            digit=_dg,
            amax=A_MAX,
            label=f"digit {_dg}",
            label_color=DIGIT_COLOR[_dg],
            show_layers=(_i == len(A_DIGITS) - 1),
        )
        if _i == 0:
            ax_a = _axt

    # (b) the fingerprint itself: mean loading per digit over those same factors
    ax_b = fig.add_subplot(gs_top[0, 1])
    mlp_fp_heatmap(ax_b, D_mlp, DIGIT_COLOR)

    # (c) the CNN's mean fingerprint per class, columns grouped by output circuit
    ax_c = fig.add_subplot(gs_top[0, 2])
    cnn_fp_heatmap(ax_c, D, COL_ORDER, BLK_EDGE, CMAP, CCOL, CLS, N_CLASSES, n_factors)

    # (d, e) the CNN embedding, against the network's own representation
    ax_d = fig.add_subplot(gs_bot[0, 0])
    ax_e = fig.add_subplot(gs_bot[0, 1])
    if EMB is not None:
        act = EMB["act"]
        pca_panel(ax_d, EMB["fp_matched"], CCOL)
        pca_panel(ax_e, act, CCOL, note=None if act["aligned"] else "independent sample")
    else:
        for ax in (ax_d, ax_e):
            _val_na(ax, "no activation baseline\nin this bundle")

    # (f) the class geometry the fingerprint induces
    ax_f = fig.add_subplot(gs_bot[0, 2])
    cnn_class_geometry(ax_f, D, CMAP, CCOL, CLS, N_CLASSES, show_between=True)

    # ── row 3: the same two codes on ImageNet, and the head-to-head ──────────
    # (g) the ImageNet fingerprint embedding
    ax_g = fig.add_subplot(gs_img[0, 0])
    pca_panel(ax_g, IMG_STATS["fp"], ICOL)

    # (h) the network's own activations on the same stimuli. The ImageNet bundle
    # carries no activation baseline (add_activation_baselines.py needs the val
    # images, which the export does not ship), so the panel says so rather than
    # quietly disappearing.
    ax_h = fig.add_subplot(gs_img[0, 1])
    if IMG_EMB is not None:
        act = IMG_EMB["act"]
        pca_panel(ax_h, act, ICOL, note=None if act["aligned"] else "independent sample")
    else:
        _val_na(
            ax_h,
            "no ImageNet activation\nbaseline in this bundle\n"
            "(see Fig. M for the\ndimension-matched score)",
        )

    # (i) fingerprint vs. the network's own activations — a compact recap of the
    # silhouettes the embeddings above already carry (d/e for CIFAR-10, g/h for
    # ImageNet), each code measured at its own native dimension.
    ax_i = fig.add_subplot(gs_img[0, 2])
    C_BASE = figstyle.color("baseline")

    # point + 95% stimulus-bootstrap CI for each native-dimension silhouette
    def ci(rep):
        return rep["sil_ci"]["point"], rep["sil_ci"]["lo"], rep["sil_ci"]["hi"]

    cnn_fp = ci(EMB["fp_matched"]) if EMB is not None else None
    cnn_act = ci(EMB["act"]) if EMB is not None else None
    img_fp = ci(IMG_STATS["fp"])
    img_act = ci(IMG_EMB["act"]) if IMG_EMB is not None else None
    SETS = [("CIFAR-10\nCNN", cnn_fp, cnn_act), ("ImageNet\nSqueezeNet", img_fp, img_act)]
    SETS = [s for s in SETS if s[1] is not None and s[2] is not None]
    labels = [s[0] for s in SETS]
    fp_s = [s[1][0] for s in SETS]
    act_s = [s[2][0] for s in SETS]
    fp_err = np.array([[s[1][0] - s[1][1], s[1][2] - s[1][0]] for s in SETS]).T
    act_err = np.array([[s[2][0] - s[2][1], s[2][2] - s[2][0]] for s in SETS]).T
    xg = np.arange(len(SETS))
    ax_i.bar(
        xg - 0.19,
        fp_s,
        width=0.36,
        color=C_BFT,
        edgecolor="0.25",
        linewidth=0.3,
        label="BFT fingerprint",
    )
    ax_i.bar(
        xg + 0.19,
        act_s,
        width=0.36,
        color=C_BASE,
        edgecolor="0.25",
        linewidth=0.3,
        label="network activations",
    )
    ax_i.errorbar(
        xg - 0.19,
        fp_s,
        yerr=fp_err,
        fmt="none",
        ecolor="0.2",
        elinewidth=0.7,
        capsize=1.6,
        capthick=0.7,
        zorder=5,
    )
    ax_i.errorbar(
        xg + 0.19,
        act_s,
        yerr=act_err,
        fmt="none",
        ecolor="0.2",
        elinewidth=0.7,
        capsize=1.6,
        capthick=0.7,
        zorder=5,
    )
    ax_i.set_xticks(xg)
    ax_i.set_xticklabels(labels, fontsize=6, linespacing=1.15)
    ax_i.set_ylim(0, max(fp_s + act_s) * 1.34)
    ax_i.set_yticks([0, 0.2, 0.4, 0.6])
    ax_i.set_ylabel("silhouette", labelpad=1)
    ax_i.tick_params(length=1.5, pad=1)
    for s_ in ("top", "right"):
        ax_i.spines[s_].set_visible(False)
    ax_i.legend(
        fontsize=6,
        frameon=False,
        loc="upper right",
        handlelength=0.8,
        handletextpad=0.35,
        borderpad=0.1,
        labelspacing=0.18,
        borderaxespad=0.0,
    )

    figstyle.freeze(fig)
    # Every label names the dataset it comes from — the rows are not one model
    # each (row 1 crosses from MNIST to CIFAR-10), so the provenance has to be on
    # the panel rather than implied by position.
    emb_lab = (
        (
            f"(d) CIFAR-10 · fingerprint, {n_factors}-d",
            f"(e) CIFAR-10 · {EMB['act']['label'].replace(chr(10), ' ')}, {EMB['act']['dim']}-d",
        )
        if EMB is not None
        else ("(d) CIFAR-10 · fingerprint", "(e) CIFAR-10 · activations")
    )
    img_lab = (
        (
            f"(h) ImageNet · {IMG_EMB['act']['label'].replace(chr(10), ' ')}, {IMG_EMB['act']['dim']}-d"
        )
        if IMG_EMB is not None
        else "(h) ImageNet · activations"
    )
    for ax, lab, anchor in (
        (ax_a, "(a) MNIST · 8×4×2 MLP trace", sp1),
        (ax_b, "(b) MNIST · its fingerprint", sp1),
        (ax_c, "(c) CIFAR-10 · fingerprint per class", sp1),
        (ax_d, emb_lab[0], sp2),
        (ax_e, emb_lab[1], sp2),
        (ax_f, "(f) CIFAR-10 · class geometry", sp2),
        (ax_g, f"(g) ImageNet · fingerprint, {int(D_img['n_factors'])}-d", sp3),
        (ax_h, img_lab, sp3),
        (ax_i, "(i) both · fingerprint vs. activations", sp3),
    ):
        fig.text(
            max(ax.get_position().x0 - 0.004, 0.002),
            anchor.get_position().y0,
            lab,
            ha="left",
            va="bottom",
            fontweight="bold",
            fontsize=PANEL_LABEL,
        )
    return fig


def _cnn_fp_blocks(D):
    """Fingerprint columns grouped into the ten output circuits, the circuits
    ordered by the class whose mean fingerprint loads them most — so the block
    strip of a class-by-circuit panel is diagonal iff every class picks its own
    circuit. Returns (column order, block edges, block starts, block sizes)."""
    co = list(D["col_order"])
    starts = np.concatenate([[0], list(D["blk_edge"])])
    sizes = list(D["block_sizes"])
    blocks = [co[starts[b] : starts[b] + sizes[b]] for b in range(len(sizes))]
    M = D["fp_mean_by_class"]
    M = M / M.sum(1, keepdims=True)
    B = np.stack([M[:, b].sum(1) for b in blocks], axis=1)  # class x circuit
    order = B.argmax(1)  # circuit of each class
    if len(set(order.tolist())) == len(order):  # 1:1, so reorder
        blocks = [blocks[i] for i in order]
        sizes = [sizes[i] for i in order]
    edges = list(np.cumsum(sizes)[:-1])
    return [c for b in blocks for c in b], edges, np.concatenate([[0], edges]), sizes


def cnn_fp_heatmap(ax_a, D, COL_ORDER, BLK_EDGE, CMAP, CCOL, CLS, N_CLASSES, n_factors):
    """Mean fingerprint per class, columns grouped by output circuit and each
    scaled to its top class. Returns the axes; its y-tick colors are the class
    legend the embedding panels reuse."""
    M = D["fp_mean_by_class"]
    M = M / M.sum(1, keepdims=True)
    Mc = M[:, COL_ORDER]
    Mc = Mc / (Mc.max(0, keepdims=True) + 1e-12)
    ax_a.imshow(
        Mc,
        cmap=CMAP,
        aspect="auto",
        interpolation="nearest",
        norm=matplotlib.colors.PowerNorm(0.8, vmin=0, vmax=1),
    )
    for e in BLK_EDGE:
        ax_a.axvline(e - 0.5, color="0.25", lw=0.7)
    ax_a.set_xticks([])
    ax_a.set_yticks(range(N_CLASSES))
    ax_a.set_yticklabels(CLS, fontsize=6)
    for t_, c_ in zip(ax_a.get_yticklabels(), range(N_CLASSES)):
        t_.set_color(CCOL[c_])
    ax_a.set_xlabel(f"{n_factors} factors", labelpad=2)
    ax_a.tick_params(length=1.5, pad=1)
    for s_ in ax_a.spines.values():
        s_.set_color("0.6")
        s_.set_linewidth(0.4)
    return ax_a


def cnn_class_geometry(ax, D, CMAP, CCOL, CLS, N_CLASSES, show_between=False):
    """Pairwise cosine of the test fingerprints, sorted by class — the block
    diagonal behind the class silhouette. With `show_between` the panel also
    reports the mean between-class cosine, and both numbers move to the top
    right (where the matrix is emptiest)."""
    fp = D["fp"]
    order = np.argsort(fp["id_targets"], kind="stable")
    U = unit(fp["id"][order])
    S = U @ U.T
    ax.imshow(S, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
    n_per = np.bincount(fp["id_targets"])
    cuts = np.cumsum(n_per)
    for c_ in cuts[:-1]:
        ax.axhline(c_ - 0.5, color="white", lw=0.4)
        ax.axvline(c_ - 0.5, color="white", lw=0.4)
    ax.set_xticks([])
    ax.set_yticks(cuts - n_per / 2)
    ax.set_yticklabels(CLS, fontsize=6)
    for t_, c_ in zip(ax.get_yticklabels(), range(N_CLASSES)):
        t_.set_color(CCOL[c_])
    ax.set_xlabel(f"{len(U)} test stimuli", labelpad=1)
    ax.tick_params(length=0, pad=1)
    for s_ in ax.spines.values():
        s_.set_color("0.6")
        s_.set_linewidth(0.4)
    starts = np.concatenate([[0], cuts[:-1]])
    within = np.mean([S[a:b, a:b].mean() for a, b in zip(starts, cuts)])
    if show_between:
        cls_of = np.repeat(np.arange(len(n_per)), n_per)  # class of each sorted row
        between = float(S[cls_of[:, None] != cls_of[None, :]].mean())
        txt = f"within-class $\\cos$ {within:.2f}\nbetween-class {between:.2f}"
        ax.text(
            0.97,
            0.975,
            txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6,
            color="0.15",
            linespacing=1.25,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
        )
    else:
        ax.text(
            0.97,
            0.03,
            f"within-class $\\cos$ {within:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6,
            color="0.15",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
        )


_OOD_MODELS = [
    ("$8\\times4$ MLP", "nb01_fingerprints"),
    ("digit MLP", "nb02_fingerprints"),
    ("CIFAR-10 CNN", "nb03_fingerprints"),
    ("TinyViT", "nb04_fingerprints"),
    ("ImageNet", "nb05_fingerprints"),
]


def _ood_cond_heatmap(ax, D, CMAP, C_ID, C_NEAR, C_FAR, *, xlabel=False):
    """One model's mean fingerprint per stimulus condition (in-distribution /
    near-OOD / the four synthetic far-OOD), each row normalized, factors in the
    bundle's circuit order with dividers — far-OOD concentrates on a sparse
    subset of factors while in-distribution spreads across its circuits."""
    fp = D["fp"]
    col_order = list(D["col_order"])
    edges = list(D["blk_edge"]) if "blk_edge" in D else ([int(D["n_ev"])] if "n_ev" in D else [])
    Xid = np.asarray(fp["id"], float)
    rows = [("in-distribution", Xid.mean(0), C_ID)]
    near = fp.get("ood")
    if near is None:
        near = fp.get("fmnist")
    if near is not None:
        rows.append((D["cond"][1]["label"], np.asarray(near, float).mean(0), C_NEAR))
    for f in fp["far"]:
        rows.append((f["label"], np.asarray(f["F"], float).mean(0), C_FAR))
    M = np.stack([m for _, m, _ in rows])
    M = M / M.sum(1, keepdims=True)
    ax.imshow(
        M[:, col_order],
        cmap=CMAP,
        aspect="auto",
        interpolation="nearest",
        norm=matplotlib.colors.PowerNorm(0.7, vmin=0, vmax=M.max()),
    )
    for e in edges:
        ax.axvline(e - 0.5, color="0.30", lw=0.5)
    ax.set_xticks([])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=6)
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(r[2])
    ax.tick_params(length=1.5, pad=1)
    for s_ in ax.spines.values():
        s_.set_color("0.6")
        s_.set_linewidth(0.4)
    if xlabel:
        ax.set_xlabel(
            f"{len(col_order)} factors, grouped by output circuit", labelpad=2, fontsize=6.5
        )


@figure(
    "figfp_ood",
    reads=[
        "nb01_fingerprints",
        "nb02_fingerprints",
        "nb03_fingerprints",
        "nb04_fingerprints",
        "nb05_fingerprints",
        "mlp_even_odd_stats",
        "mlp_digit_stats",
        "cnn_cifar_stats",
        "vit_mnist_stats",
        "imagenet_cnn_stats",
    ],
    mode="appendix",
)
def figfp_ood(D):
    """Message: every model shows the same OOD signature (merges the OOD panels of
    the former Figs. C/D/F/H/O and all of Fig. S). In-distribution and near-OOD
    (real held-out data) fingerprints stay spread out and land on a trained class;
    the four synthetic far-OOD conditions collapse onto essentially one fingerprint
    (a) and, for the deeper nets, sit off every class (b). The 8x4 MLP's held-out
    digits track the network's own P(odd), not the true parity (c). Per model, the
    mean fingerprint per condition (d-h) shows far-OOD concentrating on a sparse
    factor subset. Ignores its D argument; loads all five nb0N_fingerprints."""
    from src import figdata

    Ds = [(name, figdata.load(b)) for name, b in _OOD_MODELS]
    rows = [dict(figdata.load(_STATS[b])["ood"], name=name) for name, b in _OOD_MODELS]
    C_ID = figstyle.color("baseline")
    C_NEAR, C_FAR = figstyle.color("near_ood"), figstyle.color("far_ood")
    C_BFT = figstyle.color("ours")
    CMAP = ramp_cmap(C_BFT, "bft")
    C_EVEN, C_ODD = figstyle.color("even"), figstyle.color("odd")

    W = 6.975
    H = [
        0.20,  # 0 legend
        1.55,  # 1 band A: collapse / distance / held-out
        0.20,  # 2 spacer
        0.30,  # 3 band-B label
        5.20,
    ]  # 4 band B: five per-model condition heatmaps
    figstyle.apply(
        venue="aaai2024",
        width="full",
        nrows=1,
        ncols=1,
        mode="appendix",
        height_to_width_ratio=sum(H) / W,
    )
    fig = plt.figure()
    fig.set_layout_engine("constrained", h_pad=0.03, w_pad=0.05, hspace=0.03, wspace=0.05)
    gs = fig.add_gridspec(len(H), 1, height_ratios=H, hspace=0.0)
    sp_leg = fig.add_subplot(gs[0])
    sp_leg.set_axis_off()
    sp_lbl = fig.add_subplot(gs[3])
    sp_lbl.set_axis_off()

    # ── (a,b) cross-model collapse and distance, (c) held-out tracking ───────
    xg = np.arange(len(rows))
    wbar = 0.26
    SHORT = [r"$8{\times}4$", "digit", "CNN", "ViT", "ImageNet"]
    gsa = gs[1].subgridspec(1, 3, width_ratios=[1.0, 1.0, 0.94], wspace=0.30)
    ax_a, ax_b, ax_c = [fig.add_subplot(gsa[0, c]) for c in range(3)]

    def triplet(ax, id_key, near_key, far_key):
        ax.bar(
            xg - wbar,
            [r[id_key] for r in rows],
            wbar,
            color=C_ID,
            edgecolor="0.25",
            lw=0.3,
            zorder=3,
        )
        for i, r in enumerate(rows):  # near-OOD, skipped where absent
            if r[near_key] is not None:
                ax.bar(i, r[near_key], wbar, color=C_NEAR, edgecolor="0.25", lw=0.3, zorder=3)
        ax.bar(
            xg + wbar,
            [r[far_key] for r in rows],
            wbar,
            color=C_FAR,
            edgecolor="0.25",
            lw=0.3,
            zorder=3,
        )
        ax.set_xticks(xg)
        ax.set_xticklabels(SHORT, fontsize=6.2, rotation=30, ha="right")
        ax.set_ylim(0, 1.04)
        ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(length=1.5, pad=1.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)

    triplet(ax_a, "collapse_id", "collapse_near", "collapse_far")
    ax_a.set_ylabel("mean cosine to condition mean", fontsize=7, labelpad=2)
    ax_a.set_title("(a) collapse onto one fingerprint", fontsize=7.5, pad=3, fontweight="bold")
    triplet(ax_b, "cent_id", "cent_near", "cent_far")
    ax_b.set_ylabel("max cosine to a class centroid", fontsize=7, labelpad=2)
    ax_b.set_title("(b) distance to any trained class", fontsize=7.5, pad=3, fontweight="bold")

    D01 = Ds[0][1]
    DIGIT_COLOR = digit_colors(list(D01["digit_order"]), C_EVEN, C_ODD)
    mlp_heldout(ax_c, D01, DIGIT_COLOR, C_EVEN, C_ODD, float(D01["r_ood"]))
    ax_c.set_title(
        r"(c) held-out digits track P(odd)", fontsize=PANEL_LABEL, pad=3, fontweight="bold"
    )
    ax_c.text(
        0.04,
        0.86,
        r"$8\times4$ MLP",
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        color="0.35",
    )

    handles = [
        matplotlib.patches.Patch(fc=C_ID, ec="0.25", lw=0.3, label="in-distribution"),
        matplotlib.patches.Patch(
            fc=C_NEAR, ec="0.25", lw=0.3, label="near-OOD (real held-out data)"
        ),
        matplotlib.patches.Patch(fc=C_FAR, ec="0.25", lw=0.3, label="far-OOD (synthetic)"),
    ]
    sp_leg.legend(
        handles=handles,
        loc="center",
        ncol=3,
        fontsize=6.8,
        frameon=False,
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=1.8,
        borderpad=0.0,
    )

    # ── (d–h) per-model mean fingerprint per condition ───────────────────────
    # labels go in the inter-heatmap gaps (placed after freeze) so no cell space
    # is spent on titles and each heatmap stays tall enough to read its rows
    gsb = gs[4].subgridspec(len(Ds), 1, hspace=0.22)
    letters = "defgh"
    heat_ax = []
    for i, (name, Dm) in enumerate(Ds):
        axh = fig.add_subplot(gsb[i, 0])
        _ood_cond_heatmap(axh, Dm, CMAP, C_ID, C_NEAR, C_FAR, xlabel=(i == len(Ds) - 1))
        heat_ax.append((axh, f"({letters[i]}) {name}"))

    figstyle.freeze(fig)
    fig.text(
        0.006,
        sp_lbl.get_position().y1,
        "(d–h) mean fingerprint per condition — far-OOD concentrates on a sparse subset of factors",
        ha="left",
        va="top",
        fontsize=PANEL_LABEL,
        fontweight="bold",
    )
    for axh, lab in heat_ax:
        p = axh.get_position()
        fig.text(p.x0, p.y1 + 0.004, lab, ha="left", va="bottom", fontsize=7.5, fontweight="bold")
    return fig


def _fp_sim_matrix(ax, X, labels, names, colors, CMAP, geometry, *, coarse=None, per=40, seed=0):
    """One model's pairwise-cosine class geometry: a balanced subsample of the
    in-distribution fingerprints sorted by class, its block-diagonal cosine
    matrix and the cosine silhouette (parity + digit for the parity models). The
    silhouette is computed on the full id set so it matches the native-dimension
    numbers reported elsewhere; only the drawn matrix is subsampled."""
    X = np.asarray(X, float)
    labels = np.asarray(labels)
    sil, sil_coarse = geometry["sil"], geometry["sil_coarse"]
    uniq = np.unique(labels)
    rng = np.random.default_rng(seed)
    sel = []
    for c in uniq:
        w = np.where(labels == c)[0]
        if len(w) > per:
            w = np.sort(rng.choice(w, per, replace=False))
        sel.append(w)
    sel = np.concatenate(sel)
    Xs = X[sel]
    ys = labels[sel]
    U = unit(Xs)
    ax.imshow(U @ U.T, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
    counts = np.array([int(np.sum(ys == c)) for c in uniq])
    cuts = np.cumsum(counts)
    for c_ in cuts[:-1]:
        ax.axhline(c_ - 0.5, color="white", lw=0.4)
        ax.axvline(c_ - 0.5, color="white", lw=0.4)
    ax.set_xticks([])
    ax.set_yticks(cuts - counts / 2)
    ax.set_yticklabels(names, fontsize=6)
    for t, c in zip(ax.get_yticklabels(), colors):
        t.set_color(c)
    ax.tick_params(length=0, pad=1)
    for s_ in ax.spines.values():
        s_.set_color("0.6")
        s_.set_linewidth(0.4)
    if coarse is not None:
        txt = f"silhouette\n{sil_coarse:.2f} parity\n{sil:.2f} digit"
    else:
        txt = f"silhouette {sil:.2f}"
    ax.text(
        0.955,
        0.955,
        txt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6,
        linespacing=1.15,
        color="0.15",
        bbox=dict(fc="white", ec="none", alpha=0.82, pad=1.0),
    )
    ax.set_xlabel(f"{len(Xs)} stimuli", labelpad=1, fontsize=6.5)


def _repro_matrix(ax, S, names, colors, CMAP, xlabel):
    """Draw a class x class reproduction matrix (train vs test, or split A vs B)
    with white dividers, colored row names and the within/off-diagonal summary."""
    n = len(names)
    ax.imshow(S, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
    for e in range(1, n):
        ax.axhline(e - 0.5, color="white", lw=0.4)
        ax.axvline(e - 0.5, color="white", lw=0.4)
    ax.set_xticks([])
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontsize=6)
    for t, c in zip(ax.get_yticklabels(), colors):
        t.set_color(c)
    ax.tick_params(length=0, pad=1)
    for s_ in ax.spines.values():
        s_.set_color("0.6")
        s_.set_linewidth(0.4)
    ax.set_xlabel(xlabel, labelpad=2, fontsize=6, color="0.35", linespacing=1.25)


@figure(
    "figfp_structure",
    reads=[
        "nb01_fingerprints",
        "nb02_fingerprints",
        "nb03_fingerprints",
        "nb04_fingerprints",
        "nb05_fingerprints",
        "mlp_even_odd_stats",
        "mlp_digit_stats",
        "cnn_cifar_stats",
        "vit_mnist_stats",
        "imagenet_cnn_stats",
    ],
    mode="appendix",
)
def figfp_structure(D):
    """Message: everything about the fingerprint that is not OOD (merges the
    remaining panels of the former Figs. C/D/F/H/O; the NNLS round-trip is dropped
    — it is Fig. P). On every model the fingerprint is a class-structured code:
    its pairwise-cosine geometry is block-diagonal by class (a-e), and for the two
    models that ship a second sample the code reproduces across the train/test
    split (f) and an independent val split (g). Ignores its D argument; loads all
    five nb0N_fingerprints."""
    from src import figdata

    DD = {name: figdata.load(b) for name, b in _OOD_MODELS}
    C_BFT = figstyle.color("ours")
    CMAP = ramp_cmap(C_BFT, "bft")
    C_EVEN, C_ODD = figstyle.color("even"), figstyle.color("odd")
    DIGCOL = digit_colors(list(range(10)), C_EVEN, C_ODD)

    W = 6.975
    H = [
        0.16,  # 0 band-A label
        1.55,  # 1 band A: five class-geometry matrices
        0.28,  # 2 spacer
        0.16,  # 3 band-B label
        2.00,
    ]  # 4 band B: two reproduction matrices
    figstyle.apply(
        venue="aaai2024",
        width="full",
        nrows=1,
        ncols=1,
        mode="appendix",
        height_to_width_ratio=sum(H) / W,
    )
    fig = plt.figure()
    fig.set_layout_engine("constrained", h_pad=0.03, w_pad=0.06, hspace=0.03, wspace=0.10)
    gs = fig.add_gridspec(len(H), 1, height_ratios=H, hspace=0.0)
    sp_a = fig.add_subplot(gs[0])
    sp_a.set_axis_off()
    sp_b = fig.add_subplot(gs[3])
    sp_b.set_axis_off()

    # ── (a–e) class geometry, one matrix per model ───────────────────────────
    def digit_cfg(Dm, label_key, *, parity=False):
        labs = np.asarray(Dm["fp"][label_key])
        uniq = np.unique(labs)
        coarse = np.asarray(Dm["fp"]["id_targets"]) % 2 if parity else None
        return (
            Dm["fp"]["id"],
            labs,
            [str(int(d)) for d in uniq],
            [DIGCOL[int(d)] for d in uniq],
            coarse,
        )

    def class_cfg(Dm):
        labs = np.asarray(Dm["fp"]["id_targets"])
        uniq = np.unique(labs)
        CLS = list(Dm["class_names"])
        return (
            Dm["fp"]["id"],
            labs,
            [CLS[int(c)] for c in uniq],
            list(class_colors(range(len(uniq))).values()),
            None,
        )

    GEO = [
        ("(a) $8\\times4$ MLP", digit_cfg(DD["$8\\times4$ MLP"], "id_digits", parity=True)),
        ("(b) digit MLP", digit_cfg(DD["digit MLP"], "id_targets")),
        ("(c) CIFAR-10 CNN", class_cfg(DD["CIFAR-10 CNN"])),
        ("(d) TinyViT", digit_cfg(DD["TinyViT"], "id_digits", parity=True)),
        ("(e) ImageNet", class_cfg(DD["ImageNet"])),
    ]
    gsa = gs[1].subgridspec(1, 5, wspace=0.16)
    for i, (title, (X, labs, names, cols, coarse)) in enumerate(GEO):
        ax = fig.add_subplot(gsa[0, i])
        geometry = figdata.load(_STATS[_OOD_MODELS[i][1]])["geometry"]
        _fp_sim_matrix(ax, X, labs, names, cols, CMAP, geometry, coarse=coarse)
        ax.set_title(title, fontsize=PANEL_LABEL, pad=3, fontweight="bold")

    # ── (f) CIFAR-10 train vs test, (g) ImageNet independent val split ───────
    gsb = gs[4].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.22)
    D3 = DD["CIFAR-10 CNN"]
    fp3 = D3["fp"]
    CLS3 = list(D3["class_names"])
    n3 = int(D3["n_classes"])
    Ttr = unit(np.stack([fp3["train"][fp3["train_targets"] == c].mean(0) for c in range(n3)]))
    Tte = unit(np.stack([fp3["id"][fp3["id_targets"] == c].mean(0) for c in range(n3)]))
    S3 = Ttr @ Tte.T
    n_hit = int((S3.argmax(1) == np.arange(n3)).sum())
    ax_f = fig.add_subplot(gsb[0, 0])
    _repro_matrix(
        ax_f,
        S3,
        CLS3,
        list(class_colors(range(n3)).values()),
        CMAP,
        "rows: train, columns: test\n"
        f"diag {np.diag(S3).mean():.2f}, off-diag "
        f"{S3[~np.eye(n3, dtype=bool)].mean():.2f}, {n_hit}/{n3} nearest",
    )
    ax_f.set_title("(f) CIFAR-10: train vs test", fontsize=7.5, pad=3, fontweight="bold")

    D5 = DD["ImageNet"]
    sc = D5["split_cross"]
    M5 = np.asarray(sc["matrix"])
    bs = [int(b) for b in sc["block_sizes"]]
    CLS5 = list(D5["class_names"])
    n5 = len(bs)
    edges = np.cumsum(bs)
    starts = np.concatenate([[0], edges])
    within = float(
        np.mean([M5[starts[i] : edges[i], starts[i] : edges[i]].mean() for i in range(n5)])
    )
    off = float(
        (M5.sum() - sum(M5[starts[i] : edges[i], starts[i] : edges[i]].sum() for i in range(n5)))
        / (M5.size - sum(b * b for b in bs))
    )
    ax_g = fig.add_subplot(gsb[0, 1])
    ax_g.imshow(M5, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
    for e in edges[:-1]:
        ax_g.axhline(e - 0.5, color="white", lw=0.4)
        ax_g.axvline(e - 0.5, color="white", lw=0.4)
    ax_g.set_xticks([])
    ax_g.set_yticks(edges - np.array(bs) / 2)
    ax_g.set_yticklabels(CLS5, fontsize=6)
    for t, c in zip(ax_g.get_yticklabels(), class_colors(range(n5)).values()):
        t.set_color(c)
    ax_g.tick_params(length=0, pad=1)
    for s_ in ax_g.spines.values():
        s_.set_color("0.6")
        s_.set_linewidth(0.4)
    ax_g.set_xlabel(
        f"val split A $\\times$ B, by category\nwithin {within:.2f}, across {off:.2f}",
        labelpad=2,
        fontsize=6,
        color="0.35",
        linespacing=1.25,
    )
    ax_g.set_title("(g) ImageNet: independent val split", fontsize=7.5, pad=3, fontweight="bold")

    figstyle.freeze(fig)
    fig.text(
        0.006,
        sp_a.get_position().y0,
        "(a–e) class geometry: pairwise cosine of the fingerprints, sorted by class",
        ha="left",
        va="bottom",
        fontsize=PANEL_LABEL,
        fontweight="bold",
    )
    fig.text(
        0.006,
        sp_b.get_position().y0,
        "(f,g) the code is a property of the class, not the sample",
        ha="left",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
    )
    return fig
