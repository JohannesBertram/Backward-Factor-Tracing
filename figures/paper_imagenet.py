"""Paper figures of SqueezeNet on ImageNet: fig8_imagenet_circuits, figN_imagenet_details."""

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
    _val_na,
    class_colors,
    hcat,
    montage,
    stim_panel,
    strip_axes,
    tint,
)


# the ImageNet pruning bundle stores numeric category ids as class_names; map
# them to the category labels (nb05 §1 CATEGORY_CLASSES order)
_IMAGENET_CAT = {
    "0": "airplane",
    "1": "ship",
    "2": "car",
    "3": "bicycle",
    "4": "elephant",
    "5": "bear",
    "6": "dog",
    "7": "bird",
}


def pruning_panel_imagenet(ax, P):
    """Causal check on the pretrained SqueezeNet (Fig. 8c / N d), same grammar
    as Fig. 2e / 6f but read differently: the pool is the traced squeeze spine
    and accuracy is argmax over all 1000 classes (chance ~2/1000, i.e. the
    x-axis). At this scale most-important pruning is total rather than
    class-preferential — target and bystanders collapse together at the
    smallest fraction (no specificity: target-vs-bystander p=.95) — yet the
    ranking still orders the damage: far above random pruning of the same pool
    (target-drop AUC, Wilcoxon p=.008) and above the least-important end
    (p=.043). Least-important pruning splits the categories, so each is its own
    dotted line rather than a misleading mean: three collapse at the first
    fraction, five persist (bicycle undented through the 20% sweep)."""
    fr = np.asarray(P["fractions"]) * 100.0  # % of pool weights pruned
    fmax = float(fr.max())
    C_TOP, C_BOT = figstyle.color("ours"), figstyle.color("bft_bottom")
    C_RAND = figstyle.color("random")
    bt, bb = P["methods"]["bft_top"], P["methods"]["bft_bottom"]
    rd = P["methods"]["random"]
    cats = list(P["class_names"])
    obs_cls = np.asarray(P["obs_class"])

    for row in bb["target_all"]:  # bimodal — no honest mean
        ax.plot(fr, row, ":", lw=0.8, color=C_BOT, alpha=0.85, zorder=2)
    ax.plot(fr, bt["target_mean"], "-o", ms=2.2, lw=1.3, color=C_TOP, zorder=4)
    # drawn above the solid line: beyond the first fraction the two coincide at
    # zero, and that coincidence (no bystander sparing) is the panel's point
    ax.plot(fr, bt["bystander_mean"], "--", lw=1.1, color=C_TOP, zorder=5)
    ax.plot(fr, rd["target_mean"], ":", lw=1.2, color=C_RAND, zorder=3)

    # the panel is too narrow for a legend that clears the data, so the lines
    # are named in place, color-bound (grammar as in Fig. 2e/6f); the white halo
    # breaks the per-category dotted lines behind the text. Positions are
    # fractions of the sweep so the 20%-grid and 50%-grid bundles both work.
    halo = [matplotlib.patheffects.withStroke(linewidth=1.6, foreground="white")]
    ax.text(
        0.52 * fmax,
        0.905,
        "least imp. (per cat.)",
        fontsize=5.8,
        color=C_BOT,
        ha="center",
        va="bottom",
        path_effects=halo,
    )
    # name the flattest surviving least-imp. line at its right end
    surv = int(np.argmax(np.asarray(bb["target_all"])[:, -1]))
    ax.text(
        0.98 * fmax,
        float(bb["target_all"][surv][-1]) + 0.025,
        _IMAGENET_CAT.get(cats[int(obs_cls[surv])], cats[int(obs_cls[surv])]),
        fontsize=5.8,
        color=C_BOT,
        ha="right",
        va="bottom",
        path_effects=halo,
    )
    ax.text(
        0.60 * fmax,
        0.055,
        "most imp. (all cat.)",
        fontsize=5.8,
        color=C_TOP,
        ha="center",
        va="bottom",
        path_effects=halo,
    )
    ax.text(
        0.14 * fmax,
        0.50,
        "random",
        fontsize=5.8,
        color=C_RAND,
        ha="left",
        va="center",
        path_effects=halo,
    )

    ax.set_xlim(0, fmax)
    ax.set_ylim(-0.02, 1.06)
    ax.set_xticks([0, fmax / 2, fmax])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticklabels([f"{v:g}" for v in (0, fmax / 2, fmax)])
    ax.set_yticklabels(["0", ".5", "1"])
    pct = r"\%" if matplotlib.rcParams["text.usetex"] else "%"  # bare % is a LaTeX comment
    ax.set_xlabel(f"{pct} weights pruned", labelpad=1, fontsize=6)
    ax.set_ylabel("category accuracy", labelpad=1, fontsize=6)
    ax.tick_params(length=1.5, pad=1, labelsize=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# depth labels L_1 (pixels) .. L_10 (classifier), matching Fig. 8's convention
IMAGENET_LI_LABEL = {
    "classifier.1": r"$L_{10}$",
    "classifier": r"$L_{10}$",
    "features.12.squeeze": r"$L_9$",
    "features.11.squeeze": r"$L_8$",
    "features.10.squeeze": r"$L_7$",
    "features.9.squeeze": r"$L_6$",
    "features.7.squeeze": r"$L_5$",
    "features.6.squeeze": r"$L_4$",
    "features.4.squeeze": r"$L_3$",
    "features.3.squeeze": r"$L_2$",
    "features.0": r"$L_1$",
}


def imagenet_li_label(name):
    return IMAGENET_LI_LABEL.get(str(name), str(name))


@figure(
    "fig8_imagenet_circuits",
    reads=["nb05_circuits", "nb14_pruning_imagenet_cnn", "imagenet_cnn_stats"],
    mode="paper",
)
def fig8_imagenet_circuits(D):
    """Message: the stimuli that drive each factor make a pretrained 1000-way
    SqueezeNet legible from the logits to the pixels — at the classifier every
    factor is one category, one fire module back each circuit un-pools into
    appearance sub-groups, and at conv1 the factors are color/texture channels
    shared across circuits."""
    NODES = D["nodes"]
    CLS = list(D["class_names"])
    N_CLASSES = len(D["classes"])
    by_path = {tuple(int(i) for i in n["path"]): n for n in NODES}
    root = NODES[0]
    C_BFT, C_X = figstyle.color("ours"), figstyle.color("cross_class")
    n_root = root["n_factors"]
    CLASS_COLOR = class_colors(range(N_CLASSES))

    # Circuits traced in (b): f0 dog and f2 car (the airplane tree was cut to
    # make room for the causal-pruning panel). The car's f0/f1 fire8 groups are
    # near duplicates, so f1/f2 make the split legible.
    SHOW = [0, 2]
    SUB = {0: [0, 1], 2: [1, 2]}
    N_TREE = 2  # two fire8 sub-factors per circuit
    N_ROOT_SHOW = min(10, n_root)  # (a) shows the 10 strongest output factors

    # row heights in inches, derived from the image grids they hold
    W = 6.975
    s_a = W / N_ROOT_SHOW  # (a) montage side, square
    ha = s_a + 0.30 + 0.13  # montage + class bars + label
    W_PUR = 1.50  # (d) purity plot width
    W_PRUNE = 1.55  # (c) causal-pruning width
    # a narrower (d) plus tighter inter-tree/side gaps hand the sub-factor
    # montages more width, so the stimuli in (b) read larger; a short pill row
    # and a small a->b spacer then pull (b) up against (a) so the bigger images
    # cost no height.
    PAD_B, GAP_B, GAP_IN = 0.10, 0.38, 0.11  # side / inter-tree / intra-pair
    NODE_H, FLAB_H = 0.16, 0.13  # node-label / f-label rows
    s_b = (W - W_PUR - W_PRUNE) / (
        N_TREE * len(SHOW) + (len(SHOW) - 1) * GAP_B + len(SHOW) * GAP_IN + 2 * PAD_B
    )
    hb = NODE_H + s_b + FLAB_H  # node label + image + f label
    sp, sp_ab = 0.13, 0.10  # top label / a->b gap
    rows = [sp, ha, sp_ab, hb]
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
    gs = fig.add_gridspec(4, 1, height_ratios=rows, hspace=0.0)
    spacers = [fig.add_subplot(gs[r]) for r in (0, 2)]
    for s_ in spacers:
        s_.set_axis_off()
    anchors = {}

    def tag(ax, text, x=0.05, y=0.96, size=6.5, color="white"):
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

    # ── (a) output factors: stimuli and the full category distribution ───────
    # The f label rides on the bar chart, not the stimulus montage — over a
    # photograph it is unreadable whatever the stroke.
    gsa = gs[1].subgridspec(3, N_ROOT_SHOW, height_ratios=[s_a, 0.30, 0.13])
    pmax = root["class_profile"].max()
    for k in range(N_ROOT_SHOW):
        ax = stim_panel(fig, gsa[0, k], D, top_stims(D, root, k), 2, 2)
        prof = root["class_profile"][k]
        c = int(np.argmax(prof))
        axb = fig.add_subplot(gsa[1, k])
        axb.bar(
            range(N_CLASSES),
            prof,
            width=0.9,
            edgecolor="none",
            color=[CLASS_COLOR[i] for i in range(N_CLASSES)],
        )
        axb.set_xlim(-0.6, N_CLASSES - 0.4)
        axb.set_ylim(0, pmax * 1.05)
        axb.set_xticks([])
        axb.set_yticks([])
        for s_ in axb.spines.values():
            s_.set_visible(False)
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
            0.5,
            1.0,
            f"{CLS[c][:8]} {prof[c]:.2f}",
            ha="center",
            va="top",
            fontsize=6.0,
            color="0.2",
        )
        if k == 0:
            anchors["a"] = ax

    # ── row 2: (b) traceback | (c) causal pruning | (d) category purity ──────
    gs_row = gs[3].subgridspec(1, 3, width_ratios=[W - W_PUR - W_PRUNE, W_PRUNE, W_PUR])
    # two image cells per circuit with a small gap between them (so the two
    # sub-factors read as distinct), circuits separated by a wider gap.
    widths, col_of = [PAD_B], {}
    for j_ in range(len(SHOW)):
        col_of[j_] = len(widths)
        widths += [1.0, GAP_IN, 1.0]
        widths += [GAP_B] if j_ < len(SHOW) - 1 else [PAD_B]
    gsb = gs_row[0, 0].subgridspec(
        3, len(widths), height_ratios=[NODE_H, s_b, FLAB_H], width_ratios=widths
    )
    tree = []
    for j_, r in enumerate(SHOW):
        node = by_path[(r,)]
        own = int(np.argmax(root["class_profile"][r]))
        base = col_of[j_]
        node_ax = fig.add_subplot(gsb[0, base : base + 3])
        node_ax.set_axis_off()
        node_ax.text(
            0.5,
            0.32,
            rf"$f_{{{r}}}$ · {CLS[own][:8]}",
            ha="center",
            va="center",
            fontsize=6.5,
            color="white",
            bbox=dict(boxstyle="round,pad=0.28", fc=C_BFT, ec="none"),
        )
        subs = []
        for slot, k in enumerate(SUB[r]):  # slot -> columns base, base+2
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
            if off:
                tag(ax, CLS[c][:6], x=0.5, y=0.04, size=6, color=C_X)
                ax.texts[-1].set(ha="center", va="bottom")
            flab = fig.add_subplot(gsb[2, col])
            flab.set_axis_off()
            flab.text(0.5, 0.92, rf"$f_{{{k}}}$", ha="center", va="top", fontsize=6.5, color=C_BFT)
            subs.append(ax)
        tree.append((node_ax, subs))
        if j_ == 0:
            anchors["b"] = node_ax

    # ── (c) causal pruning on the spine (was appendix-only) ──────────────────
    from src import figdata as _fd

    ax_p = fig.add_subplot(gs_row[0, 1])
    pruning_panel_imagenet(ax_p, _fd.load("nb14_pruning_imagenet_cnn"))
    anchors["p"] = ax_p

    # ── (d) category purity falls toward the input ───────────────────────────
    S = _fd.load("imagenet_cnn_stats")
    stats = S["depth"]["layers"]
    x = np.arange(len(stats))
    chance = 1.0 / N_CLASSES
    # generic depth labels L_1 (nearest the pixels) .. L_N (output), matching the
    # convention of Fig. 2; stats run output-first, so the ticks descend
    n_lay = len(stats)
    xt = [rf"$L_{{{n_lay - i}}}$" for i in range(n_lay)]
    ax_c = fig.add_subplot(gs_row[0, 2])
    pur = list(S["depth"]["purity_weighted"])
    ax_c.axhline(chance, color="0.65", lw=0.6, ls=(0, (3, 2)), zorder=0)
    for i_, st in enumerate(stats):
        ax_c.scatter(
            np.full(len(st["purity"]), i_),
            st["purity"],
            s=1.8,
            color=C_BFT,
            alpha=0.28,
            edgecolor="none",
            zorder=2,
        )
    # 95% stimulus-bootstrap CI on the lambda-weighted purity (Appendix stats)
    _ci = S["depth"]["purity_ci"]
    _yerr = np.array([[max(p - lo, 0), max(hi - p, 0)] for p, lo, hi in _ci]).T
    ax_c.errorbar(
        x,
        pur,
        yerr=_yerr,
        fmt="none",
        ecolor="0.25",
        elinewidth=0.7,
        capsize=1.5,
        capthick=0.7,
        zorder=4,
    )
    ax_c.plot(x, pur, color=C_BFT, marker="o", ms=2.6, lw=1.3, zorder=3)
    ax_c.set_ylim(0, 1.0)
    ax_c.set_yticks([0, 0.5, 1.0])
    ax_c.set_yticklabels(["0", ".5", "1"])
    ax_c.set_ylabel("category purity", color=C_BFT, labelpad=1)
    ax_c.text(-0.3, chance + 0.03, "chance", fontsize=6, color="0.45", ha="left", va="bottom")
    ax_c.set_xlim(-0.5, len(stats) - 0.5)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(xt, fontsize=6.0)
    ax_c.tick_params(length=1.5, pad=1)
    for s_ in ("top", "right"):
        ax_c.spines[s_].set_visible(False)
    anchors["c"] = ax_c

    figstyle.freeze(fig)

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

    _label(
        "a",
        0,
        "(a) output factors, with super-category distribution "
        f"({N_ROOT_SHOW} of {n_root} — all in Fig. N)",
        dx=-0.004,
    )
    _label("b", 1, r"(b) traceback to $L_9$", dx=-0.010)
    _label("p", 1, "(c) causal pruning", dx=-0.042)
    _label("c", 1, "(d) category purity by depth", dx=-0.030)
    return fig


def imagenet_spine(NODES, circuit_k):
    """The traced spine of one circuit, output first: root -> circuit node ->
    follow the 0-branch down to conv1."""
    by = {tuple(int(i) for i in n["path"]): n for n in NODES}
    path, chain = (int(circuit_k),), [by[()], by[(int(circuit_k),)]]
    while tuple(list(path) + [0]) in by:
        path = tuple(list(path) + [0])
        chain.append(by[path])
    return chain


@figure(
    "figN_imagenet_details", reads=["nb05_circuits", "nb14_pruning_imagenet_cnn"], mode="appendix"
)
def figN_imagenet_details(D):
    """Message: the Fig. 8 trace in more detail — every node's informativity spectrum, a
    gallery of the L9 sub-factors of each category's strongest circuit, one circuit followed all the
    way from the classifier to conv1, and the causal pruning check on the traced
    spine (preliminary 7/8-category cluster run)."""
    NODES, CLS = D["nodes"], list(D["class_names"])
    N_CLASSES = len(D["classes"])
    by_path = {tuple(int(i) for i in n["path"]): n for n in NODES}
    root = NODES[0]
    C_BFT, C_X = figstyle.color("ours"), figstyle.color("cross_class")
    LAYERS = cnn_layers(NODES)
    # (b) shows the strongest output circuit of each category (the root factors are
    # ordered by decreasing lambda); all sixteen would make the figure taller than a page
    CIRC, seen = [], set()
    for c in D["circuits"]:
        own = int(np.argmax(root["class_profile"][c["k"]]))
        if own not in seen:
            seen.add(own)
            CIRC.append(c["k"])
    SPINE_CIRC = 1  # airplane, for (c)
    chance = 1.0 / N_CLASSES

    N_SHOW = 3  # (b): sub-factors per circuit
    EX_R, EX_C = 2, 2  # example stimuli per sub-factor (4 of the 5 stored,
    # so the montage is full — no empty cell)
    PER_ROW = 2  # circuits per gallery row
    LAB_W, AVG_W = 0.80, 1.0  # circuit-label / weighted-average column widths
    EX_W = EX_C / EX_R  # keep every example tile square
    SUBGAP, CIRCGAP, FLAB = 0.14, 0.42, 0.20  # gaps, and the f-label row height
    S_MAX = 0.75  # cap the gallery montage side (else the row is huge)

    n_c = len(CIRC)
    W, SP = 6.975, 0.15
    n_gal_rows = -(-n_c // PER_ROW)
    # columns of one circuit: label, then [weighted-avg, examples] per sub-factor
    circ_cols = [LAB_W]
    for _s in range(N_SHOW):
        circ_cols += [AVG_W, EX_W] + ([SUBGAP] if _s < N_SHOW - 1 else [])
    inner = []
    for _b in range(PER_ROW):
        inner += circ_cols + ([CIRCGAP] if _b < PER_ROW - 1 else [])
    s_g = min(W / sum(inner), S_MAX)  # montage side
    pad = max(
        (W / s_g - sum(inner)) / 2, 1e-3
    )  # side padding to centre (never a zero-width column)
    col_w, col_base = [pad], []
    for _b in range(PER_ROW):
        col_base.append(len(col_w))
        col_w += circ_cols + ([CIRCGAP] if _b < PER_ROW - 1 else [])
    col_w += [pad]
    h_b = n_gal_rows * (s_g + FLAB) + 0.04
    spine = imagenet_spine(NODES, SPINE_CIRC)
    n_sp = len(spine)
    PRU_W, PRU_GAP = 1.52, 0.20  # (d) causal-pruning column ends the (c) row
    s_sp = (W - PRU_W - PRU_GAP) / (n_sp + (n_sp - 1) * 0.14)  # spine montage side
    h_c = s_sp + 0.34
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

    def tag(ax, text, x=0.05, y=0.96, size=6, color="white", ha="left", va="top"):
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
        # a single-factor node otherwise draws one panel-filling block; keep that
        # bar as narrow as the multi-factor bars elsewhere
        ax.bar(
            x,
            np.nanmean(L, 0),
            color=tint(C_BFT, 0.45),
            edgecolor="0.25",
            linewidth=0.3,
            width=(0.3 if kmax == 1 else 0.75),
            zorder=1,
        )
        if len(nodes) > 1:
            for row in L:
                ax.scatter(x, row, s=1.4, color=C_BFT, zorder=2, edgecolor="none")
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_yticklabels(["0", ".5", "1"] if i == 0 else [])
        ax.set_xticks(x)
        ax.set_xlim(-0.6, kmax - 0.4)
        step = 2 if kmax > 6 else 1
        ax.set_xticklabels([str(v) if v % step == 0 else "" for v in x], fontsize=6)
        ax.tick_params(length=1.5, pad=1)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_title(imagenet_li_label(name), pad=1.5, fontsize=6.5)
        if i == 0:
            ax.set_ylabel(r"$\lambda$ share", labelpad=1)
            anchors["a"] = ax
        if i == len(LAYERS) // 2:
            ax.set_xlabel("factor $f$", labelpad=1)

    # ── (b) gallery: each output circuit's strongest L9 sub-factors, shown as
    #        the weighted-average stimulus (framed, the factor's prototype)
    #        beside real top stimuli; all factor labels sit below the images ────
    row_h = []
    for _ in range(n_gal_rows):
        row_h += [s_g, FLAB]
    gsb = gs[3].subgridspec(2 * n_gal_rows, len(col_w), width_ratios=col_w, height_ratios=row_h)
    for bi, r in enumerate(CIRC):
        grow, blk = bi // PER_ROW, bi % PER_ROW
        irow, lrow = 2 * grow, 2 * grow + 1
        base = col_base[blk]
        own = int(np.argmax(root["class_profile"][r]))
        lab = fig.add_subplot(gsb[irow, base])
        lab.set_axis_off()
        lab.text(
            0.86,
            0.5,
            rf"$f_{{{r}}}$" + "\n" + CLS[own][:8],
            ha="right",
            va="center",
            fontsize=6,
            linespacing=1.2,
        )
        if bi == 0:
            anchors["b"] = lab
        cnode = by_path[(r,)]
        for k in range(N_SHOW):
            ac, ec = base + 1 + 3 * k, base + 2 + 3 * k  # avg / examples cols
            prof = cnode["class_profile"][k]
            c = int(np.argmax(prof))
            off = c != own and prof[c] - prof[own] > 0.10
            axa = fig.add_subplot(gsb[irow, ac])  # weighted-avg stimulus
            axa.imshow(cifar_rgb(D, cnode["wavg"][k]), interpolation="nearest")
            axa.set_xticks([])
            axa.set_yticks([])
            for s_ in axa.spines.values():
                s_.set_color(C_BFT)
                s_.set_linewidth(1.0)
            stim_panel(
                fig,
                gsb[irow, ec],
                D,
                top_stims(D, cnode, k),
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
                rf"$f_{{{k}}}$" + (rf" $\to$ {CLS[c][:6]}" if off else ""),
                ha="center",
                va="top",
                fontsize=6,
                color=C_X if off else "0.2",
            )

    # ── (c) the traced spine of one circuit, classifier to conv1 ─────────────
    gsc = gs[5].subgridspec(1, 3, width_ratios=[W - PRU_W - PRU_GAP, PRU_GAP, PRU_W])
    tiles, gaps, meta = [], [], []
    for i, n in enumerate(spine):
        kk = SPINE_CIRC if i == 0 else 0  # root: the circuit factor
        tiles.append(montage(D, top_stims(D, n, kk), 2, 2))
        gaps.append(10)
        meta.append((n, kk))
    comp_c = hcat(tiles, gaps[:-1])
    side = tiles[0].shape[0]
    ax_c = strip_axes(fig, gsc[0, 0], comp_c, top=15, bottom=20)
    x = 0
    for n, kk in meta:
        ax_c.text(
            x + 2,
            2,
            rf"$f_{{{kk}}}$",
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
        if "conn" in n and n["conn"]["in_mass"].shape[1] == 3:  # conv1 RGB arbor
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
        ax_c.text(
            x + side / 2,
            -3,
            imagenet_li_label(n["layer_name"]),
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="0.35",
            rotation=0,
        )
        x += side + 10
    anchors["c"] = ax_c

    # ── (d) causal check: prune the traced spine (own bundle; the cluster run
    #        is preliminary — 7 of 8 categories — and drawn per category) ─────
    from src import figdata as _fd

    ax_d = fig.add_subplot(gsc[0, 2])
    try:
        pruning_panel_imagenet(ax_d, _fd.load("nb14_pruning_imagenet_cnn"))
    except FileNotFoundError:
        _val_na(ax_d, "causal pruning:\ncluster run pending")
    anchors["d"] = ax_d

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
        r"(b) $L_9$ gallery: the strongest output circuit $f_r$ of each category and its "
        r"strongest $L_9$ sub-factors $f_k$ — weighted-avg. stimulus (framed), then top stimuli",
        dx=-0.004,
    )
    _label(
        "c",
        2,
        r"(c) airplane circuit traced $L_{10}\to L_1$ "
        rf"(purity below, $\rightarrow$ chance {chance:.2f})",
        dx=-0.004,
    )
    _label("d", 2, "(d) causal pruning", dx=-0.030)
    return fig
