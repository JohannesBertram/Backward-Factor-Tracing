"""Figures of the additional experiments (scripts/appendix/).

One figure per appendix topic of "Additional Results": links between layers, sub-circuit pruning,
pruning baselines with the tau sweep, and ImageNet (held-out images and the class mix), and the
main-text row on sub-circuit pruning (fig5_subcircuits). They read
the `appendix` bundle (scripts/build_appendix_bundle.py) and `appendix_stats` (the class mix,
figstats.imagenet_class_mix); every number they show is a bundle value.
"""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from figures import style
from figures.panels import montage
from figures.style import COLOR, SMALL, ax_in, figure, label
from src import figdata
from src.export.figstats import nodes_by_path, top_stims

MODELS = [
    ("mlp_even_odd", "MLP even/odd"),
    ("mlp_digit", "MLP digit"),
    ("cnn_cifar", "CIFAR-10 CNN"),
]
CIFAR_SHORT = {"airplane": "plane", "automobile": "car"}
FINE_SHORT = {
    "bicycle-built-for-two": "tandem",
    "Indian elephant": "Ind. elephant",
    "aircraft carrier": "carrier",
    "pirate": "pirate ship",
    "mountain bike": "mtn. bike",
}


# ---------------------------------------------------------------- helpers
def pct():
    """The percent sign of the active text renderer (a bare % starts a LaTeX comment)."""
    return r"\%" if matplotlib.rcParams["text.usetex"] else "%"


def tint(c, v):
    """c mixed towards white: v = 1 is c itself, v = 0 white."""
    c = np.array(mcolors.to_rgb(c))
    return tuple(1 - (1 - c) * v)


def digit_color(d):
    """0 and 1 in the full class hue, 4 and 3 in a lighter shade of it (as in the slides)."""
    return tint(COLOR["even" if d in (0, 4) else "odd"], 0.55 if d in (4, 3) else 1.0)


def cmap_ours():
    return mcolors.LinearSegmentedColormap.from_list("ours", ["white", COLOR["ours"]], N=256)


def axes_style(ax, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=SMALL, length=2, pad=1.5)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=SMALL, labelpad=1.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=SMALL, labelpad=1.5)


def heat_frame(ax):
    ax.tick_params(length=0, labelsize=SMALL, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)


def legend(ax, handles, **kw):
    kw = {
        "fontsize": SMALL,
        "frameon": False,
        "handlelength": 1.4,
        "handleheight": 0.7,
        "handletextpad": 0.4,
        "borderaxespad": 0.2,
        **kw,
    }
    return ax.legend(handles=handles, **kw)


def patch(color, lab):
    return Rectangle((0, 0), 1, 1, color=color, label=lab)


def line(color, lab, **kw):
    return Line2D([], [], color=color, label=lab, **{"lw": 1.0, **kw})


# ---------------------------------------------------------------- links
def drop_matrix(ax, M, rnd, labels, vmax, values=False):
    """Parent-factor drop (%) per pruned child (rows), with the random-pruning row set apart."""
    n = len(M)
    G = np.full((n + 2, n), np.nan)
    G[:n], G[n + 1] = M, rnd
    im = ax.imshow(
        100 * np.clip(G, 0, None),
        cmap=cmap_ours().with_extremes(bad="none"),
        vmin=0,
        vmax=100 * vmax,
        aspect="auto",
        interpolation="nearest",
    )
    if values:
        for i, j in np.ndindex(G.shape):
            if not np.isnan(G[i, j]):
                v = max(G[i, j], 0)
                ax.text(
                    j,
                    i,
                    f"{100 * v:.0f}",
                    fontsize=SMALL,
                    ha="center",
                    va="center",
                    color="white" if v > 0.6 * vmax else COLOR["fg"],
                )
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels if n <= 4 else [""] * n)
    ax.set_yticks([*range(n), n + 1])
    ax.set_yticklabels([*labels, "random"])
    heat_frame(ax)
    for y0, h in ((-0.5, n), (n + 0.5, 1)):
        ax.add_patch(Rectangle((-0.5, y0), n, h, fc="none", ec=COLOR["edge"], lw=0.5))
    return im


@figure("figR_links", reads=["appendix"], mode="appendix")
def figR_links(R):
    L, C = R["link_mlp"], R["link_cnn"]
    fig = style.paper(1.76, mode="appendix")

    # (a) 8x4x2 MLP, L2 -> L1
    ax = ax_in(fig, 0.62, 0.24, 0.95, 1.28)
    drop_matrix(ax, L["drop"], L["random"], list(L["labels"]), 1.0, values=True)
    ax.set_xlabel("parent factor at $L_2$", fontsize=SMALL, labelpad=2)
    ax.set_ylabel("pruned child of", fontsize=SMALL, labelpad=2)
    label(
        fig,
        0.02,
        0.03,
        "a",
        f"$8{{\\times}}4{{\\times}}2$ MLP, {100 * L['frac']:.0f}{pct()} of $W_1$",
    )

    # (b) CIFAR-10 CNN, classifier -> conv4
    names = [CIFAR_SHORT.get(c, c) for c in C["class_names"]]
    rows = [names[c] for c in C["top_class"]]
    ax = ax_in(fig, 2.35, 0.24, 1.45, 1.28)
    im = drop_matrix(ax, C["drop"], C["random"], rows, 0.7)
    ax.set_xlabel("parent factor (same order)", fontsize=SMALL, labelpad=2)
    cax = ax_in(fig, 3.86, 0.24, 0.06, 1.05)
    cb = fig.colorbar(im, cax=cax, ticks=[0, 35, 70])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=SMALL, length=2, pad=1)
    cb.set_label(f"parent drop ({pct()})", fontsize=SMALL, labelpad=2)
    label(fig, 1.85, 0.03, "b", f"CIFAR-10 CNN, {100 * C['frac']:.1f}{pct()} of conv4")

    # (c) per link: own parent, other parents, perm child, random
    ax = ax_in(fig, 4.6, 0.24, 1.4, 1.28)
    cats = [
        ("own parent", COLOR["ours"]),
        ("other parents", tint(COLOR["ours"], 0.45)),
        ("perm child", COLOR["baseline"]),
        ("random", COLOR["random"]),
    ]
    for g, S in enumerate((L, C)):
        D = np.asarray(S["drop"], float)
        own = np.diag(D)
        other = (D.sum(1) - own) / (len(own) - 1)
        vals = [own, other, np.asarray(S["perm_own"], float), np.asarray(S["random"], float)]
        for q, ((_, c), v) in enumerate(zip(cats, vals)):
            x = g * 5 + q
            jit = np.linspace(-0.18, 0.18, len(v)) if len(v) > 1 else np.zeros(1)
            ax.scatter(x + jit, 100 * v, s=5, color=c, lw=0, zorder=3)
            ax.plot([x - 0.3, x + 0.3], [100 * v.mean()] * 2, color=COLOR["fg"], lw=0.9, zorder=4)
    ax.axhline(0, color=COLOR["edge"], lw=0.5, zorder=1)
    ax.set_xticks([1.5, 6.5])
    ax.set_xticklabels(["$8{\\times}4{\\times}2$ MLP\n(3 links)", "CIFAR-10 CNN\n(13 links)"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, 8.6)
    ax.set_ylim(-12, 62)
    ax.set_yticks([0, 20, 40, 60])
    axes_style(ax, ylabel=f"parent factor drop ({pct()})")
    legend(
        ax,
        [patch(c, lab) for lab, c in cats],
        loc="center left",
        bbox_to_anchor=(1.0, 0.55),
        handlelength=0.8,
    )
    label(fig, 4.15, 0.03, "c", "every link, against the controls")
    return fig


# ---------------------------------------------------------------- sub-circuits
DASH = (0, (3, 1.5))  # the attribution reference (MLP) and the mirrored groups (CNN)


def oriented_lines(ax, f, G, ranking, tone):
    """Drop per orientation group: its own images (solid) and the other group mirrored (dashed)."""
    groups = 100 * np.asarray(G[f"{ranking}_groups"], float)  # columns a, flip_b, b, flip_a
    for j, c in enumerate(tone):
        ax.plot(f, groups[:, 2 * j], color=c, lw=1.1, marker="o", ms=2)
        ax.plot(f, groups[:, 2 * j + 1], color=c, lw=0.8, ls=DASH)
    ax.plot(f, 100 * G[ranking][:, 2], color=COLOR["fg"], lw=1.1, marker="o", ms=2)
    ax.plot(f, 100 * G["random"][:, :2].max(1), color=COLOR["random"], lw=0.9, ls=":")


def frac_axis(ax, ticks, labels):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


@figure("figR_subcircuits", reads=["appendix", "nb03_circuits"], mode="appendix")
def figR_subcircuits(R):
    S, C = R["sub_mlp"], R["sub_cnn"]
    D = figdata.load("nb03_circuits")
    fig = style.paper(3.61, mode="appendix")
    x0, pw, gap, ph = 0.55, 1.36, 0.27, 1.05

    # (a) MLP: prune one digit sub-circuit of the 784 -> 8 layer, drop per digit
    fr = np.asarray(S["fractions"], float)
    digits = [int(d) for d in S["digits"]]
    for i, (key, d) in enumerate((("0_not_4", 0), ("4_not_0", 4), ("1_not_3", 1), ("3_not_1", 3))):
        ax = ax_in(fig, x0 + i * (pw + gap), 0.52, pw, ph)
        G = S[key]
        for q, dd in enumerate(digits):
            ax.plot(
                fr, 100 * G["factor_own"][:, q], color=digit_color(dd), lw=1.1, marker="o", ms=2
            )
        ax.plot(
            fr,
            100 * G["attr_own"][:, digits.index(d)],
            color=digit_color(d),
            lw=0.8,
            ls=DASH,
        )
        ax.plot(fr, 100 * G["random"].max(1), color=COLOR["random"], lw=0.9, ls=":")
        ax.axvline(0.05, color=COLOR["grid"], lw=0.6, zorder=0)
        frac_axis(ax, [0.01, 0.03, 0.1, 0.3], ["1", "3", "10", "30"])
        ax.set_xlim(0.009, 0.33)
        ax.set_ylim(-3, 100)
        ax.set_yticks([0, 50, 100])
        if i:
            ax.set_yticklabels([])
        axes_style(
            ax,
            xlabel=f"pruned $W_1$ weights ({pct()})",
            ylabel="accuracy drop (pp)" if i == 0 else None,
        )
        ax.set_title(f"prune the {d} sub-circuit", fontsize=SMALL, pad=2)
    legend(
        fig.axes[0],
        [line(digit_color(d), f"digit {d}") for d in digits]
        + [
            line(COLOR["fg"], "attribution, own digit", ls=DASH, lw=0.8),
            line(COLOR["random"], "random", ls=":"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.13),
        ncol=6,
        columnspacing=1.0,
    )
    label(
        fig, 0.02, 0.03, "a", "$8{\\times}4{\\times}2$ MLP: pruning one digit sub-circuit at $W_1$"
    )

    # (b) CNN: prune one conv4 orientation sub-factor, drop per orientation group
    nodes = nodes_by_path(D)
    ori = {"horse": ("facing left", "facing right"), "ship": ("bow left", "bow right")}
    tone = [COLOR["ours"], tint(COLOR["ours"], 0.45)]
    y1 = 2.31
    panels = [(n, m, q) for n in ("horse", "ship") for q, m in enumerate(("own", "sibling"))]
    for i, (name, m, q) in enumerate(panels):
        G = C[name]
        k = (int(G["a"]), int(G["b"]))[q]
        ax = ax_in(fig, x0 + i * (pw + gap), y1, pw, ph)
        oriented_lines(ax, np.asarray(G["fractions"], float), G, m, tone)
        ax.axvline(0.02, color=COLOR["grid"], lw=0.6, zorder=0)
        frac_axis(ax, [0.001, 0.01, 0.1], ["0.1", "1", "10"])
        ax.set_xlim(0.0009, 0.11)
        ax.set_ylim(-2, 70)
        ax.set_yticks([0, 35, 70])
        if i:
            ax.set_yticklabels([])
        axes_style(
            ax,
            xlabel=f"pruned conv4 weights ({pct()})",
            ylabel="accuracy drop (pp)" if i == 0 else None,
        )
        ax.set_title(f"{name}: prune $f_{{{k}}}$ ({ori[name][q]})", fontsize=SMALL, pad=2)
        node = nodes[(int(G["node"]),)]
        ins = ax.inset_axes([0.03, 0.5, 0.4, 0.48])
        ins.imshow(montage(D, top_stims(D, node, k), 2, 2), interpolation="nearest")
        ins.set_xticks([])
        ins.set_yticks([])
        for s in ins.spines.values():
            s.set_color(tone[q])
            s.set_linewidth(1.0)
    legend(
        fig.axes[4],
        [
            line(tone[0], "left-oriented images"),
            line(tone[1], "right-oriented images"),
            line(COLOR["fg"], "mirrored images of the other group", ls=DASH, lw=0.8),
            line(COLOR["fg"], "other classes"),
            line(COLOR["random"], "random", ls=":"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.13),
        ncol=5,
        columnspacing=1.0,
    )
    label(fig, 0.02, 1.89, "b", "CIFAR-10 CNN: pruning one orientation sub-factor at conv4")
    return fig


@figure("fig5_subcircuits", reads=["appendix", "nb03_circuits"], mode="paper")
def fig5_subcircuits(R):
    """Main-text figure, one column: the first MLP panel and the third CNN panel of figR_subcircuits."""
    S, G = R["sub_mlp"], R["sub_cnn"]["ship"]
    D = figdata.load("nb03_circuits")
    fig = style.paper(1.46, width="half")
    y0, pw, ph = 0.23, 1.2, 0.95
    xa, xb = 0.4, 2.03

    # (a) MLP: prune the 0 sub-circuit of the 784 -> 8 layer, drop per digit
    fr = np.asarray(S["fractions"], float)
    digits = [int(d) for d in S["digits"]]
    ax = ax_in(fig, xa, y0, pw, ph)
    for q, d in enumerate(digits):
        ax.plot(
            fr,
            100 * S["0_not_4"]["factor_own"][:, q],
            color=digit_color(d),
            lw=1.1,
            marker="o",
            ms=2,
        )
    ax.plot(fr, 100 * S["0_not_4"]["attr_own"][:, 0], color=digit_color(0), lw=0.8, ls=DASH)
    ax.plot(fr, 100 * S["0_not_4"]["random"].max(1), color=COLOR["random"], lw=0.9, ls=":")
    ax.axvline(0.05, ymax=0.55, color=COLOR["grid"], lw=0.6, zorder=0)
    frac_axis(ax, [0.01, 0.03, 0.1, 0.3], ["1", "3", "10", "30"])
    ax.set_xlim(0.009, 0.33)
    ax.set_ylim(-3, 100)
    ax.set_yticks([0, 50, 100])
    axes_style(ax, xlabel=f"pruned $W_1$ weights ({pct()})", ylabel="accuracy drop (pp)")
    legend(
        ax,
        [line(digit_color(d), f"digit {d}") for d in digits]
        + [
            line(digit_color(0), "attribution", ls=DASH, lw=0.8),
            line(COLOR["random"], "random", ls=":"),
        ],
        loc="upper left",
        ncol=2,
        columnspacing=0.8,
        labelspacing=0.25,
    )
    label(fig, 0.02, 0.03, "a", "MLP: prune the 0 sub-circuit")

    # (b) CNN: prune the bow-left conv4 sub-factor of the ship circuit, drop per orientation group
    k = int(G["a"])
    node = nodes_by_path(D)[(int(G["node"]),)]
    tone = [COLOR["ours"], tint(COLOR["ours"], 0.45)]
    ax = ax_in(fig, xb, y0, pw, ph)
    oriented_lines(ax, np.asarray(G["fractions"], float), G, "own", tone)
    ax.axvline(0.02, ymax=0.4, color=COLOR["grid"], lw=0.6, zorder=0)
    frac_axis(ax, [0.001, 0.01, 0.1], ["0.1", "1", "10"])
    ax.set_xlim(0.0009, 0.11)
    ax.set_ylim(-2, 70)
    ax.set_yticks([0, 35, 70])
    axes_style(ax, xlabel=f"pruned conv4 weights ({pct()})")
    ins = ax.inset_axes([0.03, 0.5, 0.4, 0.48])
    ins.imshow(montage(D, top_stims(D, node, k), 2, 2), interpolation="nearest")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_color(tone[0])
        sp.set_linewidth(1.0)
    legend(
        ax,
        [
            line(tone[0], "bow left"),
            line(tone[1], "bow right"),
            line(COLOR["fg"], "mirrored", ls=DASH, lw=0.8),
            line(COLOR["fg"], "other classes"),
            line(COLOR["random"], "random", ls=":"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.45, 1.0),
        labelspacing=0.25,
        handlelength=1.1,
    )
    label(fig, xb - 0.33, 0.03, "b", f"CNN: prune ship $f_{{{k}}}$ (bow left)")
    return fig


# ---------------------------------------------------------------- baselines and tau
@figure("figR_baselines_tau", reads=["appendix"], mode="appendix")
def figR_baselines_tau(R):
    B, T = R["baselines"], R["tau"]
    fig = style.paper(1.85, mode="appendix")

    # (a) class specificity of each ranking, whole network
    meth = list(B["methods"])
    bars = [
        ("bft", None, COLOR["ours"], "BFT"),
        ("magnitude", None, COLOR["magnitude"], "$|W|$"),
        ("wxa", "wxa_ctr", COLOR["baseline"], "$|W a|$"),
        ("taylor", "taylor_ctr", COLOR["taylor"], "Taylor"),
        ("lrp", "lrp_ctr", COLOR["lrp"], "LRP"),
        ("random", None, COLOR["random"], "random"),
    ]
    ax = ax_in(fig, 0.5, 0.42, 2.75, 1.1)
    bw = 0.13
    for g, (model, _) in enumerate(MODELS):
        v = np.asarray(B[model], float)
        for q, (m, ctr, c, _) in enumerate(bars):
            x = g + (q - 2.5) * (bw + 0.01)
            ax.bar(x, max(v[meth.index(m)], 0.006), bw, color=c)
            if ctr:
                ax.plot(x, v[meth.index(ctr)], marker="_", ms=5, mew=1.1, color=COLOR["fg"])
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for _, n in MODELS])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    axes_style(ax, ylabel="class specificity")
    legend(
        ax,
        [patch(c, lab) for _, _, c, lab in bars]
        + [line(COLOR["fg"], "contrastive", marker="_", ms=5, mew=1.1, ls="none")],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=7,
        columnspacing=0.7,
        handlelength=0.8,
    )
    label(fig, 0.02, 0.03, "a", "class specificity of each ranking")

    # (b, c) tau sweep: class pruning and fingerprint silhouette
    shade = {"mlp_even_odd": 1.0, "mlp_digit": 0.7, "cnn_cifar": 0.42}
    for i, (xl, ylab) in enumerate(((3.85, "accuracy drop"), (5.65, "fingerprint silhouette"))):
        ax = ax_in(fig, xl, 0.42, 1.25, 1.1)
        for model, name in MODELS:
            S = T[model]
            t = np.asarray(S["taus"], float)
            c = tint(COLOR["ours"], shade[model])
            ys = (
                [(S["target"], "-"), (S["bystander"], "--")] if i == 0 else [(S["silhouette"], "-")]
            )
            for y, ls in ys:
                y = np.asarray(y, float)
                ax.plot(t, y, ls=ls, color=c, lw=1.0, marker="o", ms=2)
                p = int(np.argmin(np.abs(t - float(S["paper_tau"]))))
                ax.plot(t[p], y[p], "o", ms=5, mfc="none", mec=COLOR["fg"], mew=0.7)
        ax.set_xlim(-0.05, 0.95)
        ax.set_xticks([0, 0.5, 0.9])
        ax.set_xticklabels(["0", "0.5", "0.9"])
        ax.set_ylim(-0.05, 1.0)
        ax.set_yticks([0, 0.5, 1])
        axes_style(ax, xlabel=r"gate $\tau$", ylabel=ylab)
    ax_b, ax_c = fig.axes[-2], fig.axes[-1]
    legend(
        ax_b,
        [line(COLOR["fg"], "target"), line(COLOR["fg"], "other classes", ls="--")]
        + [
            line(COLOR["fg"], r"published $\tau$", marker="o", ms=5, mfc="none", mew=0.7, ls="none")
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.3),
        handlelength=1.6,
    )
    legend(
        ax_c,
        [line(tint(COLOR["ours"], shade[m]), n, marker="o", ms=2) for m, n in MODELS],
        loc="center",
        bbox_to_anchor=(0.5, 0.3),
    )
    label(fig, 3.4, 0.03, "b", r"class pruning vs. $\tau$")
    label(fig, 5.1, 0.03, "c", r"fingerprint vs. $\tau$")
    return fig


# ---------------------------------------------------------------- ImageNet
@figure("figR_imagenet", reads=["appendix", "appendix_stats"], mode="appendix")
def figR_imagenet(R):
    I, T = R["imagenet"], R["imagenet_traced"]
    M = figdata.load("appendix_stats")["class_mix"]
    fig = style.paper(2.75, mode="appendix")

    # (a) frozen tree vs the network on held-out pools
    ax = ax_in(fig, 0.42, 0.55, 1.75, 1.42)
    names = {"traced": "traced", "val_rest": "val\nrest", "val_new": "val\nnew", "train16": "train"}
    x = np.arange(len(I["pools"]))
    for off, key, c, lab in (
        (-0.19, "tree", COLOR["ours"], "BFT root call"),
        (0.19, "network", COLOR["baseline"], "network"),
    ):
        m, lo, hi = np.asarray(I[key], float).T
        ax.bar(
            x + off,
            m,
            0.36,
            color=c,
            label=lab,
            yerr=[m - lo, hi - m],
            error_kw=dict(ecolor=COLOR["fg"], lw=0.6, capsize=1.2),
        )
    ax.axhline(float(I["chance"]), color=COLOR["muted"], lw=0.6, ls=(0, (3, 2)))
    ax.text(
        4.25,
        float(I["chance"]) + 0.02,
        "chance",
        fontsize=SMALL,
        color=COLOR["muted"],
        ha="right",
        va="bottom",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{names[p]}\n{n}" for p, n in zip(I["pools"], I["n"])], linespacing=1.0)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 4.25)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1])
    axes_style(ax, ylabel="super-category accuracy")
    legend(
        ax,
        [patch(COLOR["ours"], "BFT root call"), patch(COLOR["baseline"], "network")],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        handlelength=0.8,
    )
    label(fig, 0.02, 0.03, "a", "frozen tree on held-out images")

    # (b) fine-class profile of the 16 root factors, classes grouped by category
    fine_ids = list(np.asarray(M["fine_ids"]))
    fine_names = list(T["fine_names"])
    cat_names = list(T["category_names"])
    cat_of = dict(zip(np.asarray(T["fine"]).tolist(), np.asarray(T["cat"]).tolist()))
    comp_cat = [
        cat_names[c] for c in np.asarray(M["category"])
    ]  # category ids sorted = names order
    cat_order = list(dict.fromkeys(comp_cat))
    cols = [f for c in cat_order for f in sorted(fine_ids) if cat_names[cat_of[f]] == c]
    P = np.asarray(M["fine_profile"], float)[:, [fine_ids.index(f) for f in cols]]
    ax = ax_in(fig, 3.0, 0.55, 2.0, 1.55)
    im = ax.imshow(P, cmap=cmap_ours(), vmin=0, vmax=0.65, aspect="auto", interpolation="nearest")
    for r, c in enumerate(comp_cat):
        j = 2 * cat_order.index(c)
        ax.add_patch(Rectangle((j - 0.5, r - 0.5), 2, 1, fc="none", ec=COLOR["fg"], lw=0.5))
    for j in range(2, 16, 2):
        ax.axvline(j - 0.5, color=COLOR["edge"], lw=0.4)
    ax.set_xticks(range(16))
    ax.set_xticklabels(
        [
            FINE_SHORT.get(fine_names[fine_ids.index(f)], fine_names[fine_ids.index(f)])
            for f in cols
        ],
        rotation=90,
        fontsize=SMALL,
    )
    ax.set_yticks(range(16))
    ax.set_yticklabels([f"{k}" for k in range(16)], fontsize=SMALL)
    heat_frame(ax)
    ax.set_ylabel("root factor ($\\lambda$ order)", fontsize=SMALL, labelpad=2)
    for g, c in enumerate(cat_order):
        ax.text(2 * g + 0.5, -0.8, c, fontsize=SMALL, ha="center", va="bottom", rotation=90)
    cax = ax_in(fig, 5.06, 0.55, 0.06, 1.0)
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.3, 0.6])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=SMALL, length=2, pad=1)
    cb.set_label("loading share", fontsize=SMALL, labelpad=2)
    label(fig, 2.35, 0.03, "b", "fine classes of the root factors")

    # (c) coarse purity of the true categories against every pairing of the 16 classes
    ax = ax_in(fig, 6.0, 0.55, 0.9, 1.55)
    q = np.asarray(M["null_quantiles"], float)
    ax.plot([0, 0], [q[0], q[-1]], color=COLOR["random"], lw=4, solid_capstyle="butt")
    for v, s in zip(q, ("50", "95", "99", "99.9")):
        ax.plot([-0.12, 0.12], [v, v], color=COLOR["fg"], lw=0.6)
        ax.text(0.17, v, s + pct(), fontsize=SMALL, va="center", color=COLOR["muted"])
    ax.plot(1, float(M["purity_coarse"]), "D", ms=4, color=COLOR["ours"])
    ax.text(
        1,
        float(M["purity_coarse"]) - 0.008,
        f"purest of\n{int(M['n_pairings']):,}",
        fontsize=SMALL,
        ha="center",
        va="top",
        color=COLOR["muted"],
        linespacing=1.0,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["random", "true"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.75, 1.55)
    ax.set_ylim(0.44, 0.6)
    ax.set_yticks([0.45, 0.5, 0.55, 0.6])
    axes_style(ax, xlabel="pairing of the 16 classes", ylabel="category purity")
    label(fig, 5.45, 0.03, "c", "purity vs. random pairings")
    return fig
