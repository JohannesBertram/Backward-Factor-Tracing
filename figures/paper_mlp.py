"""Paper figures of the two MLPs: fig2_mlp_circuits, figA_mlp_details, figB_digit_mlp_details."""

from __future__ import annotations


import matplotlib
import matplotlib.patches
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np

from figures import figstyle
from src import figdata
from figures.style import figure
from src.export.figstats import (
    nodes_by_path,
)
from figures.panels import (
    PANEL_LABEL,
    digit_colors,
    pruning_panel_multi,
    row_label,
    seq_cmap,
    show_map,
    style_matrix_axes,
    tint,
)


def label_two_tone(fig, x, y, tag, rest, rest_color, *, size=None):
    """Panel label whose ``(a)`` tag is always black and whose description takes
    a component color, drawn as two pieces. Call after figstyle.freeze: the tag's
    rendered width (plus one space) is measured to place the colored part after it."""
    size = PANEL_LABEL if size is None else size
    r = fig.canvas.get_renderer()

    def width_frac(s):  # rendered width in figure fractions
        t = fig.text(0, 0, s, fontweight="bold", fontsize=size)
        bb = t.get_window_extent(r).transformed(fig.transFigure.inverted())
        t.remove()
        return bb.width

    fig.text(x, y, tag, ha="left", va="bottom", color="k", fontweight="bold", fontsize=size)
    space = width_frac("i i") - width_frac("ii")  # a space, trailing ones are trimmed
    fig.text(
        x + width_frac(tag) + space,
        y,
        rest,
        ha="left",
        va="bottom",
        color=rest_color,
        fontweight="bold",
        fontsize=size,
    )


def spacer_label(fig, anchor, spacer, text, color="k", dx=0.0):
    """Panel label in a reserved spacer row, anchored to an axes. Use after freeze."""
    fig.text(
        max(anchor.get_position().x0 + dx, 0.002),
        spacer.get_position().y0,
        text,
        ha="left",
        va="bottom",
        color=color,
        fontweight="bold",
        fontsize=PANEL_LABEL,
    )


def bar_panel(
    ax,
    values,
    digit_order,
    digit_color,
    *,
    xticks=True,
    yticklabels=False,
    ylab=None,
    title=None,
    tcolor="k",
    color=None,
):
    """Mini bar chart: per-digit share of one factor's stimulus loading.

    `color` overrides the per-digit hues with one flat color for every bar (used
    at the top of the tree, where the factors are not yet digit-specific)."""
    bar_colors = (
        [color] * len(digit_order) if color is not None else [digit_color[d] for d in digit_order]
    )
    ax.bar(
        np.arange(len(digit_order)),
        values,
        color=bar_colors,
        edgecolor="0.25",
        linewidth=0.3,
        width=0.8,
    )
    ax.set_xlim(-0.65, len(digit_order) - 0.35)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(len(digit_order)))
    ax.set_xticklabels(digit_order if xticks else [])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "1"] if (yticklabels or ylab) else [])
    ax.tick_params(length=1.5, pad=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ylab:
        ax.set_ylabel(ylab, labelpad=1)
    if title:
        ax.set_title(title, color=tcolor, pad=1.5)


def pruning_panel(ax, P):
    """Causal check (single panel): prune the connections BFT marks most
    important for a class, sweep the fraction removed, and read the two classes'
    accuracy. Removing a BFT class circuit collapses *that* class (solid) while
    the other is spared (dashed); removing the same count at random barely hurts
    (dotted). So the traced connections are causally necessary and class specific."""
    fr = np.asarray(P["fractions"]) * 100.0  # % of connections pruned
    C_BFT, C_RAND = figstyle.color("ours"), figstyle.color("random")
    bt, rd = P["methods"]["bft_top"], P["methods"]["random"]

    ax.axhline(0.5, color="0.8", lw=0.5, ls=(0, (3, 2)), zorder=0)  # chance
    # just below the line at the left; the legend is lifted clear of it
    ax.text(1.5, 0.465, "chance", fontsize=6, color="0.55", ha="left", va="top")
    ax.fill_between(
        fr,
        bt["target_mean"] - bt["target_sd"],
        bt["target_mean"] + bt["target_sd"],
        color=C_BFT,
        alpha=0.15,
        lw=0,
    )
    ax.plot(
        fr,
        bt["target_mean"],
        "-o",
        ms=2.2,
        lw=1.3,
        color=C_BFT,
        zorder=4,
        label="BFT · pruned class",
    )
    ax.plot(
        fr, bt["bystander_mean"], "--", lw=1.2, color=C_BFT, zorder=3, label="BFT · other class"
    )
    ax.plot(
        fr, rd["target_mean"], ":", lw=1.2, color=C_RAND, zorder=2, label="random · pruned class"
    )

    ax.set_xlim(0, fr.max())
    ax.set_ylim(-0.02, 1.06)
    ax.set_xticks([0, 25, 50])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", ".5", "1"])
    pct = r"\%" if matplotlib.rcParams["text.usetex"] else "%"  # bare % is a LaTeX comment
    ax.set_xlabel(f"{pct} weights pruned", labelpad=1, fontsize=6)
    ax.set_ylabel("class accuracy", labelpad=1, fontsize=6)
    ax.tick_params(length=1.5, pad=1, labelsize=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # lifted so all three rows sit above the chance line (its label lives below)
    ax.legend(
        loc="center right",
        fontsize=6,
        frameon=False,
        handlelength=1.3,
        handletextpad=0.4,
        labelspacing=0.2,
        borderaxespad=0.1,
        bbox_to_anchor=(1.0, 0.67),
        bbox_transform=ax.transAxes,
    )


def _circuit_colors(D):
    """Resolve every circuit's semantic color key once, in place."""
    for c in D["circuits"]:
        c["color"] = figstyle.color(c["color_key"])
    return D["circuits"]


def draw_scaffold_pair(ax, circuits, layer_sizes, c_inh, out_labels, in_label="784 px"):
    """Both class circuits in ONE neuron graph — the direct view of how much of the
    hidden layer they share, and of the push-pull at the output."""
    ys = [np.linspace(0.96, 0.04, n) if n > 1 else np.array([0.5]) for n in layer_sizes]
    xs = [np.full(n, float(li)) for li, n in enumerate(layer_sizes)]
    off = np.cumsum([0] + list(layer_sizes))

    # Hidden units are re-ordered so each circuit's units sit together: whether the
    # circuits share the layer is then legible from the picture, not just the stat.
    # The output layer keeps its order so the class labels stay put.
    load = np.stack([np.asarray(c["scaffold"]["loading"], float) for c in circuits])
    load = load / (load.max(axis=1, keepdims=True) + 1e-12)
    perm = []
    for li, n in enumerate(layer_sizes):
        V = load[:, off[li] : off[li + 1]]
        if li == len(layer_sizes) - 1:
            perm.append(np.arange(n))
            continue
        owner = V.argmax(0)
        owner[V.max(0) < 0.05] = len(circuits)  # unused units last
        perm.append(np.lexsort((-V.max(0), owner)))
    load = np.concatenate(
        [load[:, off[li] : off[li + 1]][:, p] for li, p in enumerate(perm)], axis=1
    )

    for c in circuits:
        sc = c["scaffold"]
        edges = [E[np.ix_(perm[bi + 1], perm[bi])] for bi, E in enumerate(sc["edges"])]
        negs = [E[np.ix_(perm[bi + 1], perm[bi])] for bi, E in enumerate(sc["neg_edges"])]
        for bi, (E, N) in enumerate(zip(edges, negs)):
            emax = max(E.max(), N.max(), 1e-12)
            for M, col, lsty, z, al, w0 in (
                (N, c_inh, (0, (1.3, 1.0)), 1, 0.5, 0.8),
                (E, c["color"], "-", 2, 0.9, 1.7),
            ):
                for i in range(M.shape[0]):
                    for j in range(M.shape[1]):
                        w = M[i, j] / emax
                        if w < 0.06:
                            continue
                        ax.plot(
                            [xs[bi][j], xs[bi + 1][i]],
                            [ys[bi][j], ys[bi + 1][i]],
                            lw=0.12 + w0 * w,
                            color=col,
                            linestyle=lsty,
                            alpha=al,
                            zorder=z,
                            solid_capstyle="round",
                        )

    # a unit's color is the circuit that claims most of its loading; grey if unused
    for li, n in enumerate(layer_sizes):
        V = load[:, off[li] : off[li + 1]]
        V = V / (V.max() + 1e-12)
        for u in range(n):
            v, owner = V[:, u].max(), int(V[:, u].argmax())
            if v < 0.05:
                ax.scatter(
                    [xs[li][u]],
                    [ys[li][u]],
                    s=6,
                    c="none",
                    edgecolors="0.72",
                    linewidths=0.4,
                    zorder=3,
                )
                continue
            col = matplotlib.colors.to_rgba(circuits[owner]["color"], 0.3 + 0.7 * v)
            ax.scatter(
                [xs[li][u]],
                [ys[li][u]],
                s=7 + 30 * v,
                c=[col],
                edgecolors="0.25",
                linewidths=0.4,
                zorder=3,
            )

    ax.annotate(
        "",
        xy=(-0.18, 0.5),
        xytext=(-0.60, 0.5),
        arrowprops=dict(
            arrowstyle="-|>", lw=0.5, color="0.45", shrinkA=0, shrinkB=0, mutation_scale=5
        ),
    )
    ax.text(-0.64, 0.5, in_label, ha="right", va="center", fontsize=6, color="0.35")
    for li, lab in enumerate([r"$L_1$", r"$L_2$", r"$L_3$"]):
        ax.text(li, -0.11, lab, ha="center", va="top", fontsize=6.5)
    for i, lab in enumerate(out_labels):
        col = next((c["color"] for c in circuits if c["name"] == lab), "0.4")
        ax.text(2.13, ys[2][i], lab, ha="left", va="center", fontsize=6.5, color=col)
    for yy, (col, lsty, lab) in enumerate(
        (("0.45", "-", "excitatory"), (c_inh, (0, (1.3, 1.0)), "inhibitory"))
    ):
        y = 0.17 - 0.13 * yy
        ax.plot([-1.30, -1.03], [y, y], color=col, linestyle=lsty, lw=0.9, solid_capstyle="round")
        ax.text(-0.98, y, lab, fontsize=6.2, ha="left", va="center", color="0.3")
    ax.set_xlim(-1.32, 2.75)
    ax.set_ylim(-0.22, 1.04)
    ax.axis("off")


@figure("fig2_mlp_circuits", reads=["nb01_circuits", "nb13_pruning_mlp_even_odd"], mode="paper")
def fig2_mlp_circuits(D):
    """Message: BFT splits the parity net into two class circuits that barely share
    hidden units and push-pull at the output, and each circuit refines into
    digit-selective sub-circuits on the way to the pixels."""
    CIRCUITS = _circuit_colors(D)
    LAYER_SIZES, OUT_LABELS = list(D["layer_sizes"]), list(D["out_labels"])
    DIGIT_ORDER = list(D["digit_order"])
    C_EVEN, C_ODD = figstyle.color("even"), figstyle.color("odd")
    C_INH = figstyle.color("inhibitory")
    DIGIT_COLOR = digit_colors(DIGIT_ORDER, C_EVEN, C_ODD)

    # 0.49 (from 0.52) + a tighter inter-row gap trims a bit of height; the
    # aspect-locked pixel montages still fill their cells at this ratio.
    figstyle.apply(
        venue="aaai2024", width="full", nrows=2, ncols=3, mode="paper", height_to_width_ratio=0.49
    )
    fig = plt.figure()
    # NOTE: wspace/hspace must not be passed to subgridspec() (silently disables
    # constrained_layout in mpl 3.10) — inner spacing is set on the layout engine.
    fig.set_layout_engine("constrained", h_pad=0.012, w_pad=0.012, hspace=0.03, wspace=0.02)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.36], height_ratios=[1.0, 1.30], hspace=0.12)

    # ── (a) both circuits in one graph: shared units and output push-pull ────
    ax_a = fig.add_subplot(gs[0, 0])
    draw_scaffold_pair(ax_a, CIRCUITS, LAYER_SIZES, C_INH, OUT_LABELS)
    ax_a.set_title(
        "(a) the two class circuits", pad=2, loc="left", fontweight="bold", fontsize=PANEL_LABEL
    )

    # ── (b) the top of the trace tree, as per-digit loadings ────────────────
    gsb = gs[0, 1].subgridspec(3, 7, height_ratios=[1.0, 0.24, 1.0])
    # L3 even sits centered above its two L2 children (cols 0:2 and 2:4); L3 odd
    # above its single L2 child (cols 4:6). Bars carry the per-digit hues (as in
    # c,d) so the loadings read the same everywhere; the circuit-colored titles
    # sit over the plots. The black "(b)" panel label is placed after freeze.
    ax_b = [
        fig.add_subplot(gsb[0, 1:3]),
        fig.add_subplot(gsb[0, 4:6]),
        fig.add_subplot(gsb[2, 0:2]),
        fig.add_subplot(gsb[2, 2:4]),
        fig.add_subplot(gsb[2, 4:6]),
    ]
    fig.add_subplot(gsb[1, :]).set_axis_off()  # room for the tree connectors
    bp = dict(digit_order=DIGIT_ORDER, digit_color=DIGIT_COLOR)
    bar_panel(
        ax_b[0],
        CIRCUITS[0]["l3_profile"],
        xticks=False,
        ylab="loading",
        title=r"$L_3$ even",
        tcolor=C_EVEN,
        **bp,
    )
    bar_panel(
        ax_b[1], CIRCUITS[1]["l3_profile"], xticks=False, title=r"$L_3$ odd", tcolor=C_ODD, **bp
    )
    bar_panel(
        ax_b[2],
        CIRCUITS[0]["l2_profiles"][0],
        yticklabels=True,
        title=r"$L_2\ f_0$",
        tcolor=C_EVEN,
        **bp,
    )
    bar_panel(ax_b[3], CIRCUITS[0]["l2_profiles"][1], title=r"$L_2\ f_1$", tcolor=C_EVEN, **bp)
    bar_panel(ax_b[4], CIRCUITS[1]["l2_profiles"][0], title=r"$L_2\ f_0$", tcolor=C_ODD, **bp)

    # ── (c), (d) layer-1 sub-circuits: pixel arbor + per-digit loading; (e) the
    #    causal pruning check to their right. The two circuits are squeezed into a
    #    smaller share of the row (narrower digit montages + bars) to open a column
    #    for (e). ─────────────────────────────────────────────────────────────
    gs_bot = gs[1, :].subgridspec(2, 1, height_ratios=[0.13, 1.0])
    sp_de = fig.add_subplot(gs_bot[0])
    sp_de.set_axis_off()  # room for the labels
    n_l1 = len(CIRCUITS[0]["l1_arbors"])  # 4 factors per circuit
    # cols: n_l1 even factors | gap | n_l1 odd factors | gap | (e) pruning panel
    gsd = gs_bot[1].subgridspec(
        2,
        2 * n_l1 + 3,
        height_ratios=[1.0, 0.45],
        width_ratios=[1] * n_l1 + [0.4] + [1] * n_l1 + [0.7] + [3.15],
    )
    img_axes = {}
    for ci, c in enumerate(CIRCUITS):
        base = 0 if ci == 0 else n_l1 + 1
        cmap = seq_cmap(c["color"], c["name"])
        img_axes[ci] = []
        for k, M in enumerate(c["l1_arbors"]):
            axi = fig.add_subplot(gsd[0, base + k])
            show_map(axi, M, cmap)
            top = DIGIT_ORDER[int(np.argmax(c["l1_profiles"][k]))]
            axi.text(
                0.06,
                0.98,
                rf"$f_{k}$",
                transform=axi.transAxes,
                ha="left",
                va="top",
                color=c["color"],
                fontsize=6.0,
            )
            axi.text(
                0.94,
                0.98,
                f"{top}",
                transform=axi.transAxes,
                ha="right",
                va="top",
                color="0.3",
                fontsize=6.0,
                fontweight="bold",
            )
            img_axes[ci].append(axi)
            bar_panel(
                fig.add_subplot(gsd[1, base + k]),
                c["l1_profiles"][k],
                xticks=(k == 0),
                ylab="loading" if k == 0 else None,
                **bp,
            )

    # ── (e) causal validation by pruning (loaded from its own bundle) ────────
    from src import figdata as _fd

    ax_e = fig.add_subplot(gsd[:, -1])
    pruning_panel(ax_e, _fd.load("nb13_pruning_mlp_even_odd"))

    # ── settle constrained_layout, then freeze and add cross-axes annotation ──
    figstyle.freeze(fig)  # draw once, then switch the layout engine off

    # (b) panel label — black, at the top-left corner of the panel-b region (left
    # edge of the leftmost L2 axis, top of the L3 row), kept clear of the blue
    # "L3 even" title that sits over the loading plot.
    fig.text(
        ax_b[2].get_position().x0,
        ax_b[0].get_position().y1,
        "(b)",
        ha="left",
        va="bottom",
        color="k",
        fontweight="bold",
        fontsize=PANEL_LABEL,
    )

    for src, dsts in ((ax_b[0], (ax_b[2], ax_b[3])), (ax_b[1], (ax_b[4],))):  # tree
        b0 = src.get_position()
        x0, ytop = b0.x0 + b0.width / 2, b0.y0 - 0.012
        for d in dsts:
            b1 = d.get_position()
            x1, ybot = b1.x0 + b1.width / 2, b1.y1 + 0.058
            ymid = (ytop + ybot) / 2
            fig.add_artist(
                matplotlib.lines.Line2D(
                    [x0, x0, x1, x1], [ytop, ymid, ymid, ybot], color="0.5", lw=1.0, zorder=0
                )
            )

    # block labels: the "(c)"/"(d)"/"(e)" tag stays black, only the description
    # carries the circuit / method color.
    yl = sp_de.get_position().y0
    for ci, c in enumerate(CIRCUITS):
        label_two_tone(
            fig,
            max(img_axes[ci][0].get_position().x0 - 0.008, 0.002),
            yl,
            f"({'cd'[ci]})",
            f"{c['name']} circuit — $L_1$ factors below $L_2\\,f_0$",
            c["color"],
        )
    label_two_tone(
        fig,
        max(ax_e.get_position().x0 - 0.008, 0.002),
        yl,
        "(e)",
        "causal pruning",
        figstyle.color("ours"),
    )
    return fig


@figure("figA_mlp_details", reads=["nb01_circuits", "mlp_even_odd_stats"], mode="appendix")
def figA_mlp_details(D):
    """Message: the Fig. 2 decomposition is well conditioned — a graded spectrum per
    node, an output layer wired as clean push-pull, hidden-unit supports that barely
    touch, inhibitory maps that mirror the excitatory ones, and driving stimuli that
    confirm what each L1 factor detects."""
    CIRCUITS = _circuit_colors(D)
    C_EVEN, C_ODD = figstyle.color("even"), figstyle.color("odd")
    C_INH = figstyle.color("inhibitory")
    CMAP_INH = seq_cmap(C_INH, "inh")
    DIGIT_ORDER = list(D["digit_order"])
    OUT_LABELS = list(D["out_labels"])
    NODES = nodes_by_path(D)
    root = NODES[()]
    root_colors = [figstyle.color(k) for k in D["root_factor_color_keys"]]

    anchors = {}
    figstyle.apply(
        venue="aaai2024",
        width="full",
        nrows=3,
        ncols=3,
        mode="appendix",
        height_to_width_ratio=0.50,
    )
    fig = plt.figure()
    fig.set_layout_engine("constrained", h_pad=0.012, w_pad=0.012, hspace=0.03, wspace=0.02)
    # thin spacer rows reserve room for panel labels, which are placed after the
    # layout is frozen (a long label inside an axes would inflate its grid cell).
    gs = fig.add_gridspec(6, 1, height_ratios=[0.10, 0.62, 0.11, 0.62, 0.11, 0.42], hspace=0.03)
    spacers = [fig.add_subplot(gs[r]) for r in (0, 2, 4)]
    for sp in spacers:
        sp.set_axis_off()
    gs_top = gs[1].subgridspec(1, 3, width_ratios=[1.25, 0.72, 1.00])

    # ── (a) lambda spectrum of every node in the trace ────────────────────────
    gsa = gs_top[0, 0].subgridspec(1, 5)
    nodes_a = [
        ("$L_3$", D["root_lam"], root_colors),
        ("$L_2$ even", CIRCUITS[0]["l2_lam"], [C_EVEN] * 5),
        ("$L_2$ odd", CIRCUITS[1]["l2_lam"], [C_ODD] * 5),
        ("$L_1$ even", CIRCUITS[0]["l1_lam"], [C_EVEN] * 5),
        ("$L_1$ odd", CIRCUITS[1]["l1_lam"], [C_ODD] * 5),
    ]
    # every panel shares the same x-scale, so a bar is the same physical width in
    # all of them — the single-factor L2-odd node then reads as one normal bar,
    # not a panel-filling block.
    kmax_a = max(len(lam) for _, lam, _ in nodes_a)
    for i, (name, lam, cols) in enumerate(nodes_a):
        ax = fig.add_subplot(gsa[0, i])
        ax.bar(
            np.arange(len(lam)),
            lam,
            color=cols[: len(lam)],
            edgecolor="0.25",
            linewidth=0.3,
            width=0.75,
        )
        ax.set_xticks(np.arange(len(lam)))
        ax.set_xticklabels(np.arange(len(lam)))
        ax.set_xlim(-0.6, kmax_a - 0.4)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "", "1"] if i == 0 else [])
        ax.tick_params(length=1.5, pad=1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(name, pad=1.5, fontsize=7)
        if i == 2:
            ax.set_xlabel("factor $f$", labelpad=1)
        if i == 0:
            ax.set_ylabel(r"$\lambda$ share", labelpad=1)
            anchors["a"] = ax

    # ── (b) output push-pull: each class factor drives one logit, suppresses the
    #        other. Mass is normalized per factor, so the two bars are comparable.
    gsb = gs_top[0, 1].subgridspec(1, 2)
    for i, c in enumerate(CIRCUITS):
        ax = fig.add_subplot(gsb[0, i])
        k = c["k"]
        exc, inh = root["conn"]["out_mass"][k], root["neg_conn"]["out_mass"][k]
        tot = exc.sum() + inh.sum()
        x = np.arange(len(OUT_LABELS))
        ax.bar(
            x - 0.19,
            exc / tot,
            width=0.36,
            color=c["color"],
            edgecolor="0.25",
            linewidth=0.3,
            label="excites",
        )
        ax.bar(
            x + 0.19,
            inh / tot,
            width=0.36,
            color=C_INH,
            edgecolor="0.25",
            linewidth=0.3,
            label="inhibits",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(OUT_LABELS)
        ax.set_ylim(0, 0.62)
        ax.set_yticks([0, 0.25, 0.5])
        ax.set_yticklabels(["0", "", "0.5"] if i == 0 else [])
        ax.tick_params(length=1.5, pad=1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"{c['name']} factor", color=c["color"], pad=1.5, fontsize=7)
        if i == 0:
            ax.set_ylabel("share of\narbor mass", labelpad=1)
            anchors["b"] = ax
            ax.legend(
                loc="upper center",
                frameon=False,
                fontsize=6.0,
                handlelength=0.9,
                handletextpad=0.4,
                borderpad=0.1,
                labelspacing=0.15,
                bbox_to_anchor=(1.06, 1.08),
            )
        ax.set_xlabel("output unit", labelpad=1)

    # ── (c) how the two circuits divide the eight L1 units ───────────────────
    ax_c = fig.add_subplot(gs_top[0, 2])
    S = np.asarray(figdata.load("mlp_even_odd_stats")["support"])
    x = np.arange(S.shape[1])
    for i, c in enumerate(CIRCUITS):
        ax_c.bar(
            x + (i - 0.5) * 0.38,
            S[i],
            width=0.36,
            color=c["color"],
            edgecolor="0.25",
            linewidth=0.3,
            label=f"{c['name']} circuit",
        )
    ax_c.set_xticks(x)
    ax_c.set_xlabel("$L_1$ unit", labelpad=1)
    ax_c.set_ylabel("share of\ncircuit mass", labelpad=1)
    ax_c.set_ylim(0, S.max() * 1.28)  # headroom for the legend
    ax_c.tick_params(length=1.5, pad=1)
    for s in ("top", "right"):
        ax_c.spines[s].set_visible(False)
    ax_c.legend(
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=6.0,
        handlelength=0.9,
        handletextpad=0.4,
        borderpad=0.1,
        columnspacing=1.0,
        labelspacing=0.15,
        bbox_to_anchor=(0.5, 1.06),
    )
    anchors["c"] = ax_c

    # ── (d) connection maps: excitatory vs inhibitory, L3 and L2 ─────────────
    gsd = gs[3].subgridspec(2, 5, width_ratios=[0.26] + [1] * 4)
    cols_d = [
        (rf"$L_3\ f_{{{CIRCUITS[0]['k']}}}$ (even)", CIRCUITS[0], "l3_conn", C_EVEN),
        (rf"$L_3\ f_{{{CIRCUITS[1]['k']}}}$ (odd)", CIRCUITS[1], "l3_conn", C_ODD),
        (r"$L_2$ even $f_0$", CIRCUITS[0], "l2_conn", C_EVEN),
        (r"$L_2$ odd $f_0$", CIRCUITS[1], "l2_conn", C_ODD),
    ]
    for r, lab in enumerate(("excitatory", "inhibitory")):
        row_label(fig, gsd[r, 0], lab)
    for j, (name, c, key, col) in enumerate(cols_d):
        for r, (M, cmap) in enumerate(
            ((c[key], seq_cmap(col, f"c{j}")), (c[key + "_neg"], CMAP_INH))
        ):
            n_out, n_in = M.shape
            ax = fig.add_subplot(gsd[r, j + 1])
            ax.imshow(
                M, cmap=cmap, aspect="auto", interpolation="nearest", vmin=0, vmax=M.max() or 1
            )
            ax.set_xticks(np.arange(n_in))
            ax.set_yticks(np.arange(n_out))
            ax.set_xticklabels(np.arange(n_in) if r == 1 else [], fontsize=6)
            ax.set_yticklabels(np.arange(n_out), fontsize=6)
            ax.tick_params(length=1.2, pad=0.8)
            for s in ax.spines.values():
                s.set_color("0.6")
                s.set_linewidth(0.4)
            if r == 0:
                ax.set_title(name, color=col, pad=1.5, fontsize=7)
                if j == 0:
                    anchors["d"] = ax
            elif j == 1:
                ax.set_xlabel("input unit", labelpad=1)

    # ── (e, f) what drives each L1 factor ────────────────────────────────────
    n_l1 = len(CIRCUITS[0]["l1_wavg"])  # 4 factors per circuit
    gse = gs[5].subgridspec(1, 2 * n_l1 + 2, width_ratios=[0.42] + [1] * n_l1 + [0.22] + [1] * n_l1)
    row_label(fig, gse[0, 0], "weighted avg.\nstimulus")
    first_img = {}
    for ci, c in enumerate(CIRCUITS):
        base = 1 if ci == 0 else n_l1 + 2
        for k, wavg in enumerate(c["l1_wavg"]):
            ax = fig.add_subplot(gse[0, base + k])
            ax.imshow(wavg, cmap="gray_r", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("0.6")
                s.set_linewidth(0.4)
            top = DIGIT_ORDER[int(np.argmax(c["l1_profiles"][k]))]
            ax.text(
                0.05,
                0.97,
                rf"$f_{k}$",
                transform=ax.transAxes,
                ha="left",
                va="top",
                color=c["color"],
                fontsize=6.5,
            )
            ax.text(
                0.95,
                0.97,
                f"{top}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                color="0.3",
                fontsize=6.5,
                fontweight="bold",
            )
            if k == 0:
                first_img[ci] = ax

    # ── settle constrained_layout, then freeze and add the panel labels ──────
    figstyle.freeze(fig)  # draw once, then switch the layout engine off
    spacer_label(fig, anchors["a"], spacers[0], "(a) factor spectra", dx=-0.030)
    spacer_label(fig, anchors["b"], spacers[0], "(b) output push-pull", dx=-0.036)
    spacer_label(fig, anchors["c"], spacers[0], "(c) $L_1$ unit support", dx=-0.036)
    spacer_label(fig, anchors["d"], spacers[1], r"(d) connection maps (out $\times$ in)", dx=-0.030)
    for ci, c in enumerate(CIRCUITS):
        spacer_label(
            fig,
            first_img[ci],
            spacers[2],
            f"({'ef'[ci]}) {c['name']} circuit — $L_1$ factors",
            color=c["color"],
            dx=-0.006,
        )
    return fig


def draw_scaffold_backbone(ax, edges, neg_edges, loading, layer_sizes, color, c_inh, top_in=1):
    """Circuit backbone for a wider net: each unit's top-`top_in` incoming edges.

    A 40->20->10 arbor has ~1000 edges; drawing them all is an unreadable
    hairball, so only the strongest inputs of each active unit are shown.
    """
    ys = [np.linspace(0.98, 0.02, n) if n > 1 else np.array([0.5]) for n in layer_sizes]
    xs = [np.full(n, float(li)) for li, n in enumerate(layer_sizes)]
    off = np.cumsum([0] + list(layer_sizes))
    load = np.asarray(loading, float)

    for bi, (E, N) in enumerate(zip(edges, neg_edges)):
        emax = max(E.max(), N.max(), 1e-12)
        tgt = load[off[bi + 1] : off[bi + 2]]
        tgt = tgt / (tgt.max() + 1e-12)
        for M, col, lsty, z, al, sc in (
            (N, c_inh, (0, (1.2, 1.0)), 1, 0.5, 0.9),
            (E, color, "-", 2, 0.85, 1.4),
        ):
            for i in range(M.shape[0]):
                if tgt[i] < 0.05:  # inactive target unit
                    continue
                for j in np.argsort(M[i])[::-1][:top_in]:
                    w = M[i, j] / emax
                    if w < 0.05:
                        continue
                    ax.plot(
                        [xs[bi][j], xs[bi + 1][i]],
                        [ys[bi][j], ys[bi + 1][i]],
                        lw=0.08 + sc * w,
                        color=col,
                        linestyle=lsty,
                        alpha=al,
                        zorder=z,
                        solid_capstyle="round",
                    )

    for li, n in enumerate(layer_sizes):
        v = load[off[li] : off[li + 1]]
        v = v / (v.max() + 1e-12)
        on = v >= 0.05
        ax.scatter(
            xs[li][on],
            ys[li][on],
            s=1.5 + 9 * v[on],
            c=[matplotlib.colors.to_rgba(color, 0.3 + 0.7 * vi) for vi in v[on]],
            edgecolors="0.3",
            linewidths=0.25,
            zorder=3,
        )
        ax.scatter(
            xs[li][~on], ys[li][~on], s=1.2, c="none", edgecolors="0.75", linewidths=0.25, zorder=3
        )
    ax.set_xlim(-0.35, len(layer_sizes) - 0.65)
    ax.set_ylim(-0.04, 1.04)
    ax.axis("off")


@figure(
    "figB_digit_mlp_details",
    reads=["nb02_circuits", "nb14_pruning_mlp_digit", "mlp_digit_stats"],
    mode="appendix",
)
def figB_digit_mlp_details(D):
    """Message: the ten-class net does not factorize into digits at the output — it
    factorizes into seven overlapping, distributed circuits that each pool several
    digits, and tracing a circuit backward un-pools it into digit-selective factors.
    Merges the former main figure (output factors, un-pooling, distributed support,
    the digit-detector gallery) with its decomposition detail (spectra, the traced
    circuit of every output factor)."""
    CIRCUITS = D["circuits"]
    n_c, N_SHOW, N_DIGITS = len(CIRCUITS), int(D["n_show"]), int(D["n_digits"])
    LAYER_SIZES = list(D["layer_sizes"])
    Sup, root_pur = D["support"], D["root_pur"]
    NODES = nodes_by_path(D)
    C_BFT, C_INH = figstyle.color("ours"), figstyle.color("inhibitory")
    C_L3, C_L1 = C_BFT, tint(C_BFT, 0.45)
    CMAP = seq_cmap(C_BFT, "bft")

    W = 6.975
    s_g = W / (0.30 + n_c)  # gallery arbor side, square
    rows = [0.12, 1.30, 0.12, 0.72, 0.12, 1.45, 0.14, N_SHOW * s_g + 0.02]
    anchors = {}
    figstyle.apply(
        venue="aaai2024",
        width="full",
        nrows=4,
        ncols=3,
        mode="appendix",
        height_to_width_ratio=sum(rows) / W,
    )
    fig = plt.figure()
    # NOTE: wspace/hspace must not be passed to subgridspec() (silently disables
    # constrained_layout in mpl 3.10) — inner spacing is set on the layout engine.
    fig.set_layout_engine("constrained", h_pad=0.012, w_pad=0.012, hspace=0.03, wspace=0.02)
    gs = fig.add_gridspec(8, 1, height_ratios=rows, hspace=0.03)
    spacers = [fig.add_subplot(gs[r]) for r in (0, 2, 4, 6)]
    for sp in spacers:
        sp.set_axis_off()
    # four panels: the three structure panels compress a little to open a column
    # for the causal pruning check (d) at the end of the row
    gs_top = gs[1].subgridspec(1, 4, width_ratios=[1.10, 0.80, 1.10, 0.95])

    # ── (a) what each output-layer factor stands for: a group of digits, not one ─
    ax_a = fig.add_subplot(gs_top[0, 0])
    Mprof = np.stack([c["profile"] for c in CIRCUITS])
    im = ax_a.imshow(Mprof, cmap=CMAP, aspect="auto", vmin=0, vmax=Mprof.max())
    ax_a.set_xticks(range(N_DIGITS))
    ax_a.set_xticklabels(range(N_DIGITS))
    ax_a.set_yticks(range(n_c))
    ax_a.set_yticklabels([f"$f_{c['k']}$" for c in CIRCUITS])
    ax_a.set_xlabel("digit", labelpad=1)
    ax_a.set_ylabel("output factor", labelpad=1)
    style_matrix_axes(ax_a)
    cb = fig.colorbar(im, ax=ax_a, fraction=0.038, pad=0.03)
    cb.set_label("digit share", labelpad=1)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.5, pad=1)
    anchors["a"] = ax_a

    # ── (b) un-pooling: each circuit's purest factor gets purer toward the input ─
    ax_b = fig.add_subplot(gs_top[0, 1])
    best = np.zeros((n_c, 3))
    for j, c in enumerate(CIRCUITS):
        k = int(c["k"])
        best[j] = [
            root_pur[k],
            NODES[(k,)]["class_profile"].max(1).max(),
            NODES[(k, 0)]["class_profile"].max(1).max(),
        ]
        for xi, node in enumerate((NODES[(k,)], NODES[(k, 0)]), start=1):
            pur = node["class_profile"].max(1)
            ax_b.scatter(
                np.full(len(pur), xi) + (j - 3) * 0.028,
                pur,
                s=3.5,
                color="0.72",
                edgecolor="none",
                zorder=1,
            )
    for j in range(n_c):
        ax_b.plot([0, 1, 2], best[j], color=C_L1, lw=0.6, alpha=0.85, zorder=2)
    ax_b.plot([0, 1, 2], best.mean(0), color=C_L3, lw=1.4, marker="o", ms=2.6, zorder=3)
    ax_b.axhline(1 / N_DIGITS, color="0.6", lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax_b.text(
        2.42, 1 / N_DIGITS + 0.01, "chance", fontsize=6, color="0.45", ha="right", va="bottom"
    )
    for x, m in zip([0, 1, 2], best.mean(0)):
        ax_b.text(x, m + 0.045, f"{m:.2f}", ha="center", va="bottom", fontsize=6, color=C_L3)
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels([r"$L_3$", r"$L_2$", r"$L_1$"])
    ax_b.set_xlim(-0.45, 2.45)
    ax_b.set_ylim(0, 1.06)
    ax_b.set_yticks([0, 0.5, 1.0])
    ax_b.set_ylabel("digit purity", labelpad=1)
    ax_b.tick_params(length=1.5, pad=1)
    for s in ("top", "right"):
        ax_b.spines[s].set_visible(False)
    anchors["b"] = ax_b

    def covered(i, j):
        top = np.argsort(-CIRCUITS[i]["profile"])[:N_SHOW]
        P = CIRCUITS[j]["l1_profiles"]
        return sum(int(P[int(P[:, d].argmax())].argmax()) == d for d in top)

    own = sum(covered(i, i) for i in range(n_c))
    ctrl = np.mean([covered(i, j) for i in range(n_c) for j in range(n_c) if i != j])
    ax_b.text(
        0.5,
        -0.22,
        f"{own} of {n_c * N_SHOW} pooled digits get their own\n"
        f"$L_1$ factor (other circuits: {ctrl * n_c:.0f})",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=6,
        color="0.35",
        linespacing=1.2,
    )

    # ── (c) the circuits are distributed: most L1 units serve most circuits ────
    ax_c = fig.add_subplot(gs_top[0, 2])
    unit_order = np.argsort(-Sup.mean(0))
    ax_c.imshow(
        (Sup / Sup.max(1, keepdims=True))[:, unit_order], cmap=CMAP, aspect="auto", vmin=0, vmax=1
    )
    ax_c.set_xticks([])
    ax_c.set_yticks(range(n_c))
    ax_c.set_yticklabels([f"$f_{c['k']}$" for c in CIRCUITS])
    ax_c.set_xlabel(f"{LAYER_SIZES[0]} $L_1$ units, sorted by mean use", labelpad=2)
    style_matrix_axes(ax_c)
    overlap = figdata.load("mlp_digit_stats")["support_overlap"]
    pr = 1 / ((Sup / Sup.sum(1, keepdims=True)) ** 2).sum(1)
    ax_c.text(
        0.5,
        -0.30,
        f"{pr.mean():.0f} of {LAYER_SIZES[0]} units per circuit; "
        f"pairwise overlap {overlap['observed']:.2f} (shuffled {overlap['null_mean']:.2f})",
        transform=ax_c.transAxes,
        ha="center",
        va="top",
        fontsize=6,
        color="0.35",
    )
    anchors["c"] = ax_c

    # ── (d) causal validation by pruning (loaded from its own bundle) ────────
    from src import figdata as _fd

    ax_p = fig.add_subplot(gs_top[0, 3])
    pruning_panel_multi(ax_p, _fd.load("nb14_pruning_mlp_digit"))
    anchors["p"] = ax_p

    # ── (e) informativity spectra of every node of the trace ─────────────────
    gsd = gs[3].subgridspec(1, 1 + n_c)
    ax = fig.add_subplot(gsd[0, 0])
    lam = D["root_lam"]
    ax.bar(range(len(lam)), lam, color=C_BFT, edgecolor="0.25", linewidth=0.3, width=0.75)
    ax.set_title("$L_3$ (output)", pad=1.5, fontsize=7)
    ax.set_ylabel(r"$\lambda$ share", labelpad=1)
    anchors["d"] = ax
    axes_d = [ax]
    for j, c in enumerate(CIRCUITS):
        axj = fig.add_subplot(gsd[0, j + 1], sharey=ax)
        lam = c["l1_lam"]
        axj.bar(
            range(len(lam)),
            lam,
            color=tint(C_BFT, 0.45),
            edgecolor="0.25",
            linewidth=0.3,
            width=0.75,
        )
        axj.set_title(rf"$L_1$ of $f_{c['k']}$", pad=1.5, fontsize=7)
        axes_d.append(axj)
    for i, axj in enumerate(axes_d):
        axj.set_ylim(0, 0.65)
        axj.set_yticks([0, 0.5])
        axj.set_yticklabels(["0", ".5"] if i == 0 else [])
        axj.set_xticks([0, 5] if i else [0, 3, 6])
        axj.tick_params(length=1.5, pad=1)
        if i == len(axes_d) // 2:
            axj.set_xlabel("factor $f$", labelpad=1)
        for s in ("top", "right"):
            axj.spines[s].set_visible(False)

    # ── (f) the circuit of every output factor, through the full network ─────
    gse = gs[5].subgridspec(1, n_c)
    for j, c in enumerate(CIRCUITS):
        ax = fig.add_subplot(gse[0, j])
        sc = c["scaffold"]
        draw_scaffold_backbone(
            ax, sc["edges"], sc["neg_edges"], sc["loading"], list(sc["layer_sizes"]), C_BFT, C_INH
        )
        top = np.argsort(-c["profile"])[:N_SHOW]
        ax.set_title(rf"$f_{c['k']}$: " + ",".join(str(int(d)) for d in top), pad=1.5, fontsize=7)
        if j == 0:
            anchors["e"] = ax

    # ── (g) the un-pooled sub-circuits themselves, in pixel space ────────────
    gsf = gs[7].subgridspec(N_SHOW, n_c + 1, width_ratios=[0.30] + [1] * n_c)
    for r in range(N_SHOW):
        row_label(fig, gsf[r, 0], f"{['1st', '2nd', '3rd'][r]}\npooled\ndigit")
    arbor_axes = []
    for j, c in enumerate(CIRCUITS):
        P = c["l1_profiles"]
        top = np.argsort(-c["profile"])[:N_SHOW]  # the digits this factor pools
        for r, d in enumerate(top):
            k = int(P[:, d].argmax())  # its best detector for that digit
            ax = fig.add_subplot(gsf[r, j + 1])
            M = c["l1_arbors"][k]
            ax.imshow(
                M,
                cmap=CMAP,
                interpolation="nearest",
                norm=matplotlib.colors.PowerNorm(0.62, vmin=0, vmax=np.percentile(M, 99.3)),
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("0.6")
                s.set_linewidth(0.4)
            ax.text(
                0.05,
                0.97,
                rf"$f_{{{k}}}$",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=6.5,
                color=C_BFT,
            )
            ax.text(
                0.95,
                0.97,
                f"{int(d)}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7,
                color="0.15",
                fontweight="bold",
            )
            if r == 0:
                ax.set_title(
                    r"$f_{" + str(c["k"]) + r"}$ pools " + ",".join(str(int(t)) for t in top),
                    pad=2,
                    fontsize=7,
                )
                if j == 0:
                    arbor_axes.append(ax)

    figstyle.freeze(fig)

    def _label(key, spacer, text, dx=0.0):
        fig.text(
            max(anchors[key].get_position().x0 + dx, 0.002),
            spacers[spacer].get_position().y0,
            text,
            ha="left",
            va="bottom",
            fontsize=PANEL_LABEL,
            fontweight="bold",
        )

    _label("a", 0, "(a) output-layer factors", dx=-0.030)
    _label("b", 0, "(b) un-pooling", dx=-0.030)
    _label("c", 0, "(c) $L_1$ units per circuit", dx=-0.030)
    _label("p", 0, "(d) causal pruning", dx=-0.030)
    _label("d", 1, "(e) informativity spectra", dx=-0.030)
    _label(
        "e",
        2,
        "(f) traced circuit of each output factor "
        "(40 $L_1$ / 20 $L_2$ / 10 output units; "
        "each unit's strongest input)",
        dx=0.0,
    )
    fig.text(
        max(arbor_axes[0].get_position().x0 - 0.036, 0.002),
        spacers[3].get_position().y0,
        r"(g) the $L_1$ factor that detects each pooled digit "
        r"(bold: the digit; $f$: which factor of the circuit)",
        ha="left",
        va="bottom",
        fontsize=7,
    )
    return fig
