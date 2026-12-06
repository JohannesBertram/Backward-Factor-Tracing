"""Paper figures of the CIFAR-10 CNN: fig6_cnn_circuits, figE_cnn_details."""

from __future__ import annotations


import matplotlib
import matplotlib.patches
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np

from figures import figstyle
from figures.style import figure
from src.export.figstats import (
    cifar_rgb,
    cnn_layers,
    top_stims,
)
from figures.panels import (
    PANEL_LABEL,
    class_colors,
    hcat,
    montage,
    pruning_panel_multi,
    stim_panel,
    strip_axes,
    tint,
)


# depth labels L_1 (pixels) .. L_5 (classifier), matching Fig. 6's convention
CNN_LI_LABEL = {
    "classifier": r"$L_5$",
    "features.12": r"$L_4$",
    "features.8": r"$L_3$",
    "features.4": r"$L_2$",
    "features.0": r"$L_1$",
}


def rgb_strip(ax, shares, h=0.055):
    """Thin R/G/B bar across the bottom of an image axes: how much of the
    factor's input arbor sits on each color channel."""
    x = 0.0
    for frac, col in zip(shares / shares.sum(), ("#D62728", "#2CA02C", "#1F77B4")):
        ax.add_patch(
            matplotlib.patches.Rectangle(
                (x, 0.0),
                frac,
                h,
                transform=ax.transAxes,
                facecolor=col,
                edgecolor="none",
                zorder=5,
                clip_on=False,
            )
        )
        x += frac


@figure(
    "fig6_cnn_circuits",
    reads=["nb03_circuits", "nb14_pruning_cnn_cifar", "cnn_cifar_stats"],
    mode="paper",
)
def fig6_cnn_circuits(D):
    NODES, CLS = D["nodes"], list(D["class_names"])
    by_path = {tuple(n["path"].tolist()): n for n in NODES}
    root = NODES[0]
    C_BFT, C_X = figstyle.color("ours"), figstyle.color("cross_class")
    C_BASE = figstyle.color("baseline")
    n_root = root["n_factors"]
    CLASS_COLOR = class_colors(range(len(CLS)))

    SHOW = [0, 2, 12]  # trees in (b): car (automobile), horse, airplane
    # which conv4 sub-factors to open per circuit: the horse's f0/f1 are near
    # duplicates, so f1/f2 make the split between the two groups legible.
    SUB = {0: [0, 1], 2: [1, 2], 12: [0, 1]}
    LEAF = (9, 0, 0, 0)  # the conv1 node panel (c) opens
    N_TREE = 2  # two conv4 sub-factors per circuit

    # row heights in inches, derived from the image grids they hold
    W = 6.975
    s_a = W / n_root  # (a) montage side, square
    ha = s_a + 0.30 + 0.13  # montage + class bars + label
    # wider side/inter-tree gaps hold the sub-factor montages to a size closer to
    # the (a) and (c) montages (they were the largest images in the figure), which
    # trims the row's height; tighter label rows save a little more.
    PAD_B, GAP_B, GAP_IN = 0.24, 0.75, 0.14  # side / inter-tree / intra-pair
    NODE_H, FLAB_H = 0.24, 0.13  # node-label / f-label rows
    s_b = W / (N_TREE * len(SHOW) + (len(SHOW) - 1) * GAP_B + len(SHOW) * GAP_IN + 2 * PAD_B)
    hb = NODE_H + s_b + FLAB_H  # node label + image + f label
    n_leaf = by_path[LEAF]["n_factors"]
    s_c = 0.60  # (c) conv1 montage side
    hbot = s_c + 0.17  # montage + purity number
    sp = 0.13  # spacer rows
    rows = [sp, ha, sp, hb, sp, hbot]
    total = sum(rows)

    figstyle.apply(
        venue="aaai2024",
        width="full",
        nrows=1,
        ncols=1,
        mode="paper",
        height_to_width_ratio=total / W,
    )
    fig = plt.figure()
    fig.set_layout_engine("constrained", h_pad=0.008, w_pad=0.008, hspace=0.02, wspace=0.02)
    gs = fig.add_gridspec(6, 1, height_ratios=rows, hspace=0.0)
    spacers = [fig.add_subplot(gs[r]) for r in (0, 2, 4)]
    for s_ in spacers:
        s_.set_axis_off()
    anchors = {}

    def tag(ax, text, x=0.05, y=0.97, size=6.5, color="white"):
        ax.text(
            x,
            y,
            text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=size,
            color=color,
            path_effects=[matplotlib.patheffects.withStroke(linewidth=1.2, foreground="0.15")],
        )

    # ── (a) output factors: stimuli and the full class distribution ──────────
    gsa = gs[1].subgridspec(3, n_root, height_ratios=[s_a, 0.30, 0.13])
    pmax = root["class_profile"].max()  # common bar scale (honest)
    for k in range(n_root):
        ax = stim_panel(fig, gsa[0, k], D, top_stims(D, root, k), 2, 2)
        prof = root["class_profile"][k]
        c = int(np.argmax(prof))
        axb = fig.add_subplot(gsa[1, k])  # class distribution, 10 bars
        axb.bar(
            range(len(CLS)),
            prof,
            width=0.9,
            edgecolor="none",
            color=[CLASS_COLOR[i] for i in range(len(CLS))],
        )
        axb.set_xlim(-0.6, len(CLS) - 0.4)
        axb.set_ylim(0, pmax * 1.05)
        axb.set_xticks([])
        axb.set_yticks([])
        for s_ in axb.spines.values():
            s_.set_visible(False)
        # f label rides below the stimuli (on the bar chart), not over a
        # photograph where it is unreadable — matching Fig. 8(a)
        axb.text(
            0.0,
            1.02,
            rf"$f_{{{k}}}$",
            transform=axb.transAxes,
            ha="left",
            va="top",
            fontsize=6.5,
            color=C_BFT,
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.4),
        )
        lab = fig.add_subplot(gsa[2, k])
        lab.set_axis_off()
        lab.text(
            0.5, 1.0, f"{CLS[c]} {prof[c]:.2f}", ha="center", va="top", fontsize=6, color="0.2"
        )
        if k == 0:
            anchors["a"] = ax

    # ── (b) traceback: each output factor splits into conv4 sub-factors ──────
    # columns per circuit: two image cells with a small gap between them (so the
    # two sub-factors read as distinct), circuits separated by a wider gap.
    widths, col_of = [PAD_B], {}
    for j_ in range(len(SHOW)):
        col_of[j_] = len(widths)
        widths += [1.0, GAP_IN, 1.0]
        widths += [GAP_B] if j_ < len(SHOW) - 1 else [PAD_B]
    gsb = gs[3].subgridspec(
        3, len(widths), height_ratios=[NODE_H, s_b, FLAB_H], width_ratios=widths
    )
    tree = []  # (node_ax, [sub_ax, ...])
    for j_, r in enumerate(SHOW):
        node = by_path[(r,)]
        own = int(np.argmax(root["class_profile"][r]))
        base = col_of[j_]
        node_ax = fig.add_subplot(gsb[0, base : base + 3])
        node_ax.set_axis_off()
        node_ax.text(
            0.5,
            0.32,
            rf"$f_{{{r}}}$ · {CLS[own]}",
            ha="center",
            va="center",
            fontsize=6.5,
            color="white",
            bbox=dict(boxstyle="round,pad=0.28", fc=C_BFT, ec="none"),
        )
        subs = []
        for slot, k in enumerate(SUB[r]):  # slot 0/1 -> columns base, base+2
            col = base + 2 * slot
            prof = node["class_profile"][k]
            c = int(np.argmax(prof))
            off = c != own and prof[c] - prof[own] > 0.10
            ax = stim_panel(
                fig,
                gsb[1, col],
                D,
                top_stims(D, node, k),
                2,
                2,
                ec=C_X if off else "0.6",
                lw=1.1 if off else 0.4,
            )
            if off:  # flag only a cross-class group
                tag(ax, CLS[c][:5], x=0.5, y=0.04, size=6, color=C_X)
                ax.texts[-1].set(ha="center", va="bottom")
            flab = fig.add_subplot(gsb[2, col])
            flab.set_axis_off()
            flab.text(0.5, 0.92, rf"$f_{{{k}}}$", ha="center", va="top", fontsize=6.5, color=C_BFT)
            subs.append(ax)
        tree.append((node_ax, subs))
        if j_ == 0:
            anchors["b"] = node_ax

    # ── (c) at conv1 the groups are appearance, not class ────────────────────
    # the trend panels (d, e) are 5-point lines that compress gracefully, which
    # opens a column for the causal pruning check (f) at the end of the row
    w_lines = W - n_leaf * s_c  # width for (d), (e), (f)
    gsc = gs[5].subgridspec(
        1, 4, width_ratios=[n_leaf * s_c, 0.28 * w_lines, 0.28 * w_lines, 0.44 * w_lines]
    )
    leaf = by_path[LEAF]
    from src import figdata as _fd

    S = _fd.load("cnn_cifar_stats")
    leaf_spread = S["color_spread"]["-".join(str(int(i)) for i in leaf["path"]) or "root"]
    gscl = gsc[0, 0].subgridspec(2, n_leaf, height_ratios=[s_c, 0.17])
    for k in range(n_leaf):
        ax = stim_panel(fig, gscl[0, k], D, top_stims(D, leaf, k), 2, 2)
        rgb_strip(ax, leaf["conn"]["in_mass"][k])
        tag(ax, rf"$f_{{{k}}}$")
        lab = fig.add_subplot(gscl[1, k])
        lab.set_axis_off()
        lab.text(
            0.5,
            1.0,
            f"{leaf_spread[k]:.2f}",
            ha="center",
            va="top",
            fontsize=6,
            color="0.2",
        )
        if k == 0:
            anchors["c"] = ax

    # ── (d) class purity falls toward the input; (e) color grows coherent ────
    stats, rand = S["depth"]["layers"], S["depth"]["rand"]
    x = np.arange(len(stats))
    chance = 1.0 / D["n_classes"]
    # generic depth labels L_1 (nearest the pixels) .. L_N (output), matching the
    # convention of Fig. 2; stats run output-first, so the ticks descend
    n_lay = len(stats)
    xt = [rf"$L_{{{n_lay - i}}}$" for i in range(n_lay)]

    ax_d = fig.add_subplot(gsc[0, 1])
    pur = list(S["depth"]["purity_weighted"])
    ax_d.axhline(chance, color="0.65", lw=0.6, ls=(0, (3, 2)), zorder=0)
    for i_, st in enumerate(stats):
        ax_d.scatter(
            np.full(len(st["purity"]), i_),
            st["purity"],
            s=2.0,
            color=C_BFT,
            alpha=0.28,
            edgecolor="none",
            zorder=2,
        )
    # 95% stimulus-bootstrap CI on the lambda-weighted purity (Appendix stats)
    _ci = S["depth"]["purity_ci"]
    _yerr = np.array([[max(p - lo, 0), max(hi - p, 0)] for p, lo, hi in _ci]).T
    ax_d.errorbar(
        x,
        pur,
        yerr=_yerr,
        fmt="none",
        ecolor="0.25",
        elinewidth=0.7,
        capsize=1.6,
        capthick=0.7,
        zorder=4,
    )
    ax_d.plot(x, pur, color=C_BFT, marker="o", ms=3.0, lw=1.4, zorder=3)
    ax_d.set_ylim(0, 1.0)
    ax_d.set_yticks([0, 0.5, 1.0])
    ax_d.set_yticklabels(["0", ".5", "1"])
    ax_d.set_ylabel("class purity", color=C_BFT, labelpad=1, fontsize=6)
    ax_d.text(-0.28, chance + 0.03, "chance", fontsize=6, color="0.45", ha="left", va="bottom")
    ax_d.set_xlim(-0.35, len(stats) - 0.65)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(xt, fontsize=6)
    ax_d.tick_params(length=1.5, pad=1)
    for s_ in ("top", "right"):
        ax_d.spines[s_].set_visible(False)
    anchors["d"] = ax_d

    ax_e = fig.add_subplot(gsc[0, 2])
    spread = [st["spread"].mean() for st in stats]
    ax_e.axhline(rand, color=tint(C_BASE, 0.45), lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax_e.plot(x, spread, color=C_BASE, marker="s", ms=2.6, lw=1.4, zorder=3)
    ax_e.set_ylim(0, 0.30)
    ax_e.set_yticks([0, 0.1, 0.2, 0.3])
    ax_e.set_yticklabels(["0", ".1", ".2", ".3"])
    ax_e.set_ylabel("color spread", color=C_BASE, labelpad=1, fontsize=6)
    ax_e.text(
        len(stats) - 0.1,
        rand - 0.02,
        "random",
        fontsize=6,
        color=tint(C_BASE, 0.3),
        ha="right",
        va="top",
    )
    ax_e.set_xlim(-0.35, len(stats) - 0.65)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(xt, fontsize=6)
    ax_e.tick_params(length=1.5, pad=1)
    for s_ in ("top", "right"):
        ax_e.spines[s_].set_visible(False)
    anchors["e"] = ax_e

    # ── (f) causal validation by pruning (loaded from its own bundle) ────────
    ax_f = fig.add_subplot(gsc[0, 3])
    # legend lifted above the bystander dashes (they settle ~0.55 on CIFAR)
    pruning_panel_multi(ax_f, _fd.load("nb14_pruning_cnn_cifar"), legend_y=0.85)
    anchors["f"] = ax_f

    figstyle.freeze(fig)

    # tree connectors: from each output-factor node down to its two sub-factors
    for node_ax, subs in tree:
        nb = node_ax.get_position()
        x0, y0 = (nb.x0 + nb.x1) / 2, nb.y0 + 0.10 * nb.height
        for sub in subs:
            sb = sub.get_position()
            fig.add_artist(
                matplotlib.lines.Line2D(
                    [x0, (sb.x0 + sb.x1) / 2], [y0, sb.y1], color="0.6", lw=0.5, zorder=0
                )
            )

    def _label(key, spacer, text, dx=0.0, **kw):
        fig.text(
            max(anchors[key].get_position().x0 + dx, 0.002),
            spacers[spacer].get_position().y0 + 0.004,
            text,
            ha="left",
            va="bottom",
            fontsize=PANEL_LABEL,
            fontweight="bold",
            **kw,
        )

    _label("a", 0, "(a) output factors, with class distribution", dx=-0.004)
    _label("b", 1, r"(b) traceback to $L_4$", dx=-0.010)
    _label("c", 2, r"(c) $L_1$ factors of $f_9$ (color spread below)", dx=-0.004)
    _label("d", 2, "(d) class purity", dx=-0.030)
    _label("e", 2, "(e) color spread", dx=-0.030)
    _label("f", 2, "(f) causal pruning", dx=-0.030)
    return fig


@figure("figE_cnn_details", reads=["nb03_circuits"], mode="appendix")
def figE_cnn_details(D):
    NODES, CLS = D["nodes"], list(D["class_names"])
    by_path = {tuple(n["path"].tolist()): n for n in NODES}
    root = NODES[0]
    C_BFT, C_X = figstyle.color("ours"), figstyle.color("cross_class")
    n_root = root["n_factors"]
    LAYERS = cnn_layers(NODES)
    CONV4 = [by_path[(r,)] for r in range(n_root)]
    CASCADE = [(9,), (9, 0), (9, 0, 0), (9, 0, 0, 0)]  # the traced spine of f9
    chance = 1.0 / D["n_classes"]

    # the gallery shows six circuits at four sub-factors each; the four animal
    # circuits below (cat/deer/dog/frog) are dropped to make room
    SKIP = {"cat", "deer", "dog", "frog"}
    GAL = [r for r in range(n_root) if CLS[int(np.argmax(root["class_profile"][r]))] not in SKIP]

    N_SHOW = 4  # (b): sub-factors per circuit
    EX_R, EX_C = 2, 3  # example stimuli per sub-factor (6 of the 8 stored)
    PER_ROW = 1  # circuits per gallery row (four sub-factors is wide)
    LAB_W, AVG_W = 0.55, 1.0  # circuit-label / weighted-average column widths
    EX_W = EX_C / EX_R  # keep every example tile square
    SUBGAP, CIRCGAP, FLAB = 0.14, 0.42, 0.20  # gaps, and the f-label row height

    # row heights in inches, derived from the image grids they hold
    W, SP = 6.975, 0.15
    n_gal_rows = -(-len(GAL) // PER_ROW)
    # columns of one circuit: label, then [weighted-avg, examples] per sub-factor
    circ_cols = [LAB_W]
    for _s in range(N_SHOW):
        circ_cols += [AVG_W, EX_W] + ([SUBGAP] if _s < N_SHOW - 1 else [])
    col_w, col_base = [], []
    for _b in range(PER_ROW):
        col_base.append(len(col_w))
        col_w += circ_cols + ([CIRCGAP] if _b < PER_ROW - 1 else [])
    s_g = W / sum(col_w)  # montage side
    h_b = n_gal_rows * (s_g + FLAB) + 0.04
    n_spine = 2 + sum(by_path[p_]["n_factors"] for p_ in CASCADE[1:])
    h_c = W * (65.0 + 33.0) / (n_spine * 65.0 + (n_spine - 5) * 6.0 + 4 * 24.0)
    rows = [SP, 1.05, SP, h_b, SP, h_c]

    figstyle.apply(
        venue="aaai2024",
        width="full",
        nrows=1,
        ncols=1,
        mode="appendix",
        height_to_width_ratio=sum(rows) / W,
    )
    fig = plt.figure()
    fig.set_layout_engine("constrained", h_pad=0.008, w_pad=0.008, hspace=0.02, wspace=0.02)
    gs = fig.add_gridspec(6, 1, height_ratios=rows, hspace=0.0)
    spacers = [fig.add_subplot(gs[r]) for r in (0, 2, 4)]
    for s_ in spacers:
        s_.set_axis_off()
    anchors = {}

    def tag(ax, text, x=0.05, y=0.97, size=6, color="white", ha="left", va="top"):
        ax.text(
            x,
            y,
            text,
            transform=ax.transAxes,
            ha=ha,
            va=va,
            fontsize=size,
            color=color,
            path_effects=[matplotlib.patheffects.withStroke(linewidth=1.2, foreground="0.15")],
        )

    # ── (a) informativity spectrum of every node, by layer ───────────────────
    gsa = gs[1].subgridspec(1, len(LAYERS))
    for i, (name, nodes) in enumerate(LAYERS):
        ax = fig.add_subplot(gsa[0, i])
        kmax = max(n["n_factors"] for n in nodes)
        L = np.full((len(nodes), kmax), np.nan)
        for j_, n in enumerate(nodes):
            L[j_, : n["n_factors"]] = n["lam_share"]
        x = np.arange(kmax)
        ax.bar(
            x,
            np.nanmean(L, 0),
            color=tint(C_BFT, 0.45),
            edgecolor="0.25",
            linewidth=0.3,
            width=0.75,
            zorder=1,
        )
        if len(nodes) > 1:
            for row in L:
                ax.scatter(x, row, s=1.6, color=C_BFT, zorder=2, edgecolor="none")
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_yticklabels(["0", ".5", "1"] if i == 0 else [])
        ax.set_xticks(x)
        step = 2 if kmax > 6 else 1
        ax.set_xticklabels([str(v) if v % step == 0 else "" for v in x], fontsize=6)
        ax.tick_params(length=1.5, pad=1)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_title(CNN_LI_LABEL[name], pad=1.5, fontsize=6.5)
        if i == 0:
            ax.set_ylabel(r"$\lambda$ share", labelpad=1)
            anchors["a"] = ax
        if i == len(LAYERS) // 2:
            ax.set_xlabel("factor $f$", labelpad=1)

    # ── (b) gallery: each output circuit's strongest L4 sub-factors, shown as
    #        the weighted-average stimulus (framed, the factor's prototype)
    #        beside real top stimuli; all factor labels sit below the images ────
    row_h = []
    for _ in range(n_gal_rows):
        row_h += [s_g, FLAB]
    gsb = gs[3].subgridspec(2 * n_gal_rows, len(col_w), width_ratios=col_w, height_ratios=row_h)
    for idx, r in enumerate(GAL):
        grow, blk = idx // PER_ROW, idx % PER_ROW
        irow, lrow = 2 * grow, 2 * grow + 1
        base = col_base[blk]
        own = int(np.argmax(root["class_profile"][r]))
        lab = fig.add_subplot(gsb[irow, base])
        lab.set_axis_off()
        lab.text(
            1.0,
            0.5,
            rf"$f_{{{r}}}$" + "\n" + CLS[own][:6],
            ha="right",
            va="center",
            fontsize=6,
            linespacing=1.2,
        )
        if idx == 0:
            anchors["b"] = lab
        node = CONV4[r]
        for k in range(N_SHOW):
            ac, ec = base + 1 + 3 * k, base + 2 + 3 * k  # avg / examples cols
            prof = node["class_profile"][k]
            c = int(np.argmax(prof))
            off = c != own and prof[c] - prof[own] > 0.10
            axa = fig.add_subplot(gsb[irow, ac])  # weighted-avg stimulus
            axa.imshow(cifar_rgb(D, node["wavg"][k]), interpolation="nearest")
            axa.set_xticks([])
            axa.set_yticks([])
            for s_ in axa.spines.values():
                s_.set_color(C_BFT)
                s_.set_linewidth(1.0)
            stim_panel(
                fig,
                gsb[irow, ec],
                D,
                top_stims(D, node, k),
                EX_R,
                EX_C,
                ec=C_X if off else "0.6",
                lw=1.1 if off else 0.4,
            )
            la = fig.add_subplot(gsb[lrow, ac])
            la.set_axis_off()
            la.text(0.5, 0.95, "avg", ha="center", va="top", fontsize=6, color="0.45")
            le = fig.add_subplot(gsb[lrow, ec])
            le.set_axis_off()
            le.text(
                0.5,
                0.95,
                rf"$f_{{{k}}}$" + (rf" $\to$ {CLS[c][:5]}" if off else ""),
                ha="center",
                va="top",
                fontsize=6,
                color=C_X if off else "0.2",
            )

    # ── (c) the traced spine of one circuit, root to conv1 ───────────────────
    spine = [root] + [by_path[p_] for p_ in CASCADE]
    n_show = [1, 1] + [n["n_factors"] for n in spine[2:]]  # root and conv4: the
    tiles, gaps, meta = [], [], []  # traced factor only
    for i, n in enumerate(spine):
        for k in range(n_show[i]):
            kk = 9 if i == 0 else k  # the root column is f9 itself
            tiles.append(montage(D, top_stims(D, n, kk), 2, 2))
            gaps.append(24 if k == n_show[i] - 1 else 6)
            meta.append((i, n, kk))
    comp_c = hcat(tiles, gaps[:-1])
    side = tiles[0].shape[0]
    ax_c = strip_axes(fig, gs[5], comp_c, top=15, bottom=18)
    x = 0
    for j_, (i, n, kk) in enumerate(meta):
        ax_c.text(
            x + 2,
            2,
            r"$f_9$" if i == 0 else rf"$f_{{{kk}}}$",
            ha="left",
            va="top",
            fontsize=6,
            color="white",
            path_effects=[matplotlib.patheffects.withStroke(linewidth=1.2, foreground="0.15")],
        )
        ax_c.text(
            x + side / 2,
            side + 3,
            f"{n['class_profile'][kk].max():.2f}",
            ha="center",
            va="top",
            fontsize=6,
            color="0.2",
        )
        if "conn" in n and n["conn"]["in_mass"].shape[1] == 3:
            sh = n["conn"]["in_mass"][kk]
            sh = sh / sh.sum()
            xs = x
            for frac, colr in zip(sh, ("#D62728", "#2CA02C", "#1F77B4")):
                ax_c.add_patch(
                    matplotlib.patches.Rectangle(
                        (xs, side - 4), frac * side, 4, facecolor=colr, edgecolor="none", zorder=5
                    )
                )
                xs += frac * side
        if j_ == 0 or meta[j_ - 1][0] != i:
            first_x = x
        if j_ == len(meta) - 1 or meta[j_ + 1][0] != i:
            name = r"$L_5$" if i == 0 else CNN_LI_LABEL[n["layer_name"]]
            ax_c.text(
                (first_x + x + side) / 2,
                -3,
                name,
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="0.35",
            )
        x += side + gaps[j_]
    anchors["c"] = ax_c

    figstyle.freeze(fig)

    def _label(key, spacer, text, dx=0.0):
        fig.text(
            max(anchors[key].get_position().x0 + dx, 0.002),
            spacers[spacer].get_position().y0 + 0.002,
            text,
            ha="left",
            va="bottom",
            fontsize=7,
            fontweight="bold",
        )

    _label("a", 0, r"(a) $\lambda$ spectra by layer", dx=-0.026)
    _label(
        "b",
        1,
        r"(b) $L_4$ gallery: each output circuit $f_r$ traced back to its "
        r"four strongest $L_4$ sub-factors $f_k$ — weighted-avg. stimulus "
        r"(framed) then top stimuli",
        dx=-0.004,
    )
    _label(
        "c",
        2,
        r"(c) traced spine of $f_9$, $L_5\to L_1$ — class purity below "
        f"each factor (chance {chance:.2f})",
        dx=-0.004,
    )
    return fig
