"""Paper figure of the TinyViT: figG_vit_circuits."""

from __future__ import annotations


import matplotlib.pyplot as plt
import numpy as np

from figures import figstyle
from figures.style import figure
from src.export.figstats import (
    top_stims,
    unit,
)
from figures.panels import (
    PANEL_LABEL,
    row_label,
    seq_cmap,
    show_map,
    style_matrix_axes,
    tint,
)


def _vit_stages(NODES):
    """Trace nodes grouped by layer, in backward (trace) order."""
    order, groups = [], {}
    for n in NODES:
        if n["layer_name"] not in groups:
            order.append(n["layer_name"])
            groups[n["layer_name"]] = []
        groups[n["layer_name"]].append(n)
    return [(name, groups[name]) for name in order]


def _parity_bars(ax, profile, digits, c_even, c_odd, *, xticks=True, ylab=None):
    """Per-digit loading of one factor, colored by the parity of the digit."""
    cols = [c_even if int(d) % 2 == 0 else c_odd for d in digits]
    ax.bar(
        np.arange(len(digits)), profile, color=cols, edgecolor="0.25", linewidth=0.25, width=0.85
    )
    ax.set_xlim(-0.7, len(digits) - 0.3)
    ax.set_ylim(0, max(profile.max() * 1.12, 1e-6))
    ax.set_xticks(np.arange(len(digits)))
    ax.set_xticklabels([str(int(d)) for d in digits] if xticks else [], fontsize=6)
    ax.set_yticks([])
    ax.tick_params(length=0, pad=0.6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if ylab:
        ax.set_ylabel(ylab, labelpad=1, fontsize=6)


@figure("figG_vit_circuits", reads=["nb04_circuits"], mode="appendix")
def figG_vit_circuits(D):
    NODES, CIRC = D["nodes"], D["circuits"]
    DIGITS = [int(d) for d in D["digits"]]
    C_EVEN, C_ODD = figstyle.color("even"), figstyle.color("odd")
    C_BFT = figstyle.color("ours")
    CMAP = seq_cmap(C_BFT, "bft")
    STAGES = _vit_stages(NODES)
    FFN1 = [n for n in NODES if n["layer_name"] == "B0-FFN1"]
    ATTN = [n for n in NODES if n["layer_type"] == "attn"]
    n_c = len(CIRC)
    side = int(np.sqrt(ATTN[0]["attn_mean"].shape[1] - 1))  # 4x4 patch grid

    anchors = {}
    figstyle.apply(
        venue="aaai2024",
        width="full",
        nrows=3,
        ncols=3,
        mode="appendix",
        height_to_width_ratio=0.80,
    )
    fig = plt.figure()
    fig.set_layout_engine("constrained", h_pad=0.012, w_pad=0.012, hspace=0.03, wspace=0.02)
    # thin spacer rows reserve room for the panel labels added after the freeze
    gs = fig.add_gridspec(6, 1, height_ratios=[0.10, 1.15, 0.11, 1.45, 0.11, 1.10], hspace=0.03)
    spacers = [fig.add_subplot(gs[r]) for r in (0, 2, 4)]
    for sp in spacers:
        sp.set_axis_off()
    gs_top = gs[1].subgridspec(1, 3, width_ratios=[1.55, 1.0, 1.0])
    gs_bot = gs[5].subgridspec(1, 2, width_ratios=[1.15, 1.0])

    # ── (a) informativity spectrum of every node, by layer of the block ──────
    gsa = gs_top[0, 0].subgridspec(1, len(STAGES))
    for i, (name, nodes) in enumerate(STAGES):
        ax = fig.add_subplot(gsa[0, i])
        # nodes at a layer can have different K (AutoNMF prunes per node), so the
        # lam_share vectors are ragged — pad to the max with NaN and use nanmean.
        _lams = [np.asarray(n["lam_share"], float) for n in nodes]
        _K = max(len(v) for v in _lams)
        L = np.full((len(_lams), _K), np.nan)
        for _r, _v in enumerate(_lams):
            L[_r, : len(_v)] = _v
        x = np.arange(_K)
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
                _m = ~np.isnan(row)
                ax.scatter(x[_m], row[_m], s=1.6, color=C_BFT, zorder=2, edgecolor="none")
        ax.set_ylim(0, 0.72)
        ax.set_yticks([0, 0.25, 0.5])
        ax.set_yticklabels(["0", "", ".5"] if i == 0 else [])
        ax.set_xticks(x)
        ax.set_xticklabels(x, fontsize=6)
        ax.tick_params(length=1.5, pad=1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(
            f"{name}\n({len(nodes)} node{'s' if len(nodes) > 1 else ''})",
            pad=1.5,
            fontsize=6.5,
            linespacing=1.1,
        )
        ax.set_xlabel("factor $f$", labelpad=1)
        if i == 0:
            ax.set_ylabel(r"$\lambda$ share", labelpad=1)
            anchors["a"] = ax

    # ── (b) what each output-layer circuit responds to: digits and parity ────
    gsb = gs_top[0, 1].subgridspec(1, 2, width_ratios=[1.0, 0.30])
    ax_b = fig.add_subplot(gsb[0, 0])
    Mprof = np.stack([c["digit_profile"] for c in CIRC])
    ax_b.imshow(Mprof, cmap=CMAP, aspect="auto", vmin=0, vmax=Mprof.max(), interpolation="nearest")
    ax_b.set_xticks(range(len(DIGITS)))
    ax_b.set_xticklabels(DIGITS, fontsize=6)
    ax_b.set_yticks(range(n_c))
    ax_b.set_yticklabels([rf"$f_{{{int(c['k'])}}}$" for c in CIRC])
    ax_b.set_xlabel("digit", labelpad=1)
    ax_b.set_ylabel("output factor", labelpad=1)
    style_matrix_axes(ax_b)
    anchors["b"] = ax_b
    ax_bp = fig.add_subplot(gsb[0, 1])  # parity share of each circuit
    for i, c in enumerate(CIRC):
        ev, od = float(c["profile"][0]), float(c["profile"][1])
        ax_bp.barh(i, ev, color=C_EVEN, edgecolor="none", height=0.7)
        ax_bp.barh(i, od, left=ev, color=C_ODD, edgecolor="none", height=0.7)
        ax_bp.text(
            0.5, i, f"{max(ev, od):.2f}", ha="center", va="center", fontsize=6, color="white"
        )
    ax_bp.set_xlim(0, 1)
    ax_bp.set_ylim(n_c - 0.5, -0.5)
    ax_bp.set_xticks([])
    ax_bp.set_yticks([])
    for s in ax_bp.spines.values():
        s.set_visible(False)
    ax_bp.set_xlabel("parity", labelpad=1, fontsize=6)
    ax_bp.set_title("even / odd", pad=1.5, fontsize=6, color="0.35")

    # ── (c) which FFN units each circuit recruits ────────────────────────────
    ax_c = fig.add_subplot(gs_top[0, 2])
    Use = NODES[0]["conn"]["in_mass"]  # (n_circuits, ffn_dim)
    Un = Use / (Use.max(1, keepdims=True) + 1e-12)
    order_u = np.argsort(-Un.mean(0))
    ax_c.imshow(Un[:, order_u], cmap=CMAP, aspect="auto", vmin=0, vmax=1, interpolation="nearest")
    Uu = unit(Use)
    ov = (Uu @ Uu.T)[np.triu_indices(n_c, 1)].mean()
    ax_c.set_xticks([])
    ax_c.set_yticks(range(n_c))
    ax_c.set_yticklabels([rf"$f_{{{int(c['k'])}}}$" for c in CIRC])
    ax_c.set_xlabel(f"{Use.shape[1]} FFN units, sorted by mean use", labelpad=2)
    style_matrix_axes(ax_c)
    ax_c.text(
        0.98,
        0.06,
        f"mean overlap {ov:.2f}",
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
        color="0.15",
        bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0),
    )
    anchors["c"] = ax_c

    # ── (d) the FFN1 sub-factors of each circuit: driving input and digits ───
    # five circuits per row; under every tile its per-digit loading and, as the
    # axis label, the digit it loads most
    PER_ROW = 5
    n_k = max(n["digit_profile"].shape[0] for n in FFN1)
    n_rows_d = -(-n_c // PER_ROW)
    widths, gap = [], 0.45
    for j in range(PER_ROW):
        widths += [1.0] * n_k + ([gap] if j < PER_ROW - 1 else [])
    gsd = gs[3].subgridspec(
        3 * n_rows_d, len(widths), width_ratios=widths, height_ratios=[0.30, 1.0, 0.62] * n_rows_d
    )
    img_first = {}
    for j, node in enumerate(FFN1):
        r, col = divmod(j, PER_ROW)
        base = col * (n_k + 1)
        head = fig.add_subplot(gsd[3 * r, base : base + n_k])
        head.set_axis_off()
        head.text(
            0.5,
            0.0,
            rf"circuit $f_{{{int(CIRC[j]['k'])}}}$",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=C_EVEN if CIRC[j]["profile"][0] > 0.5 else C_ODD,
        )
        for k in range(node["digit_profile"].shape[0]):
            ax = fig.add_subplot(gsd[3 * r + 1, base + k])
            ax.imshow(node["wavg"][k, 0], cmap="gray_r", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("0.6")
                s.set_linewidth(0.4)
            if k == 0:
                img_first[j] = ax
            prof = node["digit_profile"][k]
            top = int(np.argmax(prof))
            ax_p = fig.add_subplot(gsd[3 * r + 2, base + k])
            _parity_bars(ax_p, prof, DIGITS, C_EVEN, C_ODD, xticks=False)
            ax_p.set_xlabel(
                str(top),
                labelpad=0.5,
                fontsize=6.5,
                fontweight="bold",
                color=C_EVEN if top % 2 == 0 else C_ODD,
            )
    anchors["d"] = img_first[0]

    # ── (e) CLS attention: shared across factors ─────────────────────────────
    # ragged K per node -> concatenate the (K_i, T) maps and track node offsets
    _am = [np.asarray(n["attn_mean"], float) for n in ATTN]  # each (K_i, T)
    _starts = np.cumsum([0] + [a.shape[0] for a in _am])[:-1]  # first-row of each node
    A_flat = np.concatenate(_am, axis=0)  # (sum K, T)
    A_flat = A_flat / A_flat.sum(1, keepdims=True)
    Ua = unit(A_flat)
    cos_min = (Ua @ Ua.T).min()
    n_dev = len(ATTN)
    gse = gs_bot[0, 0].subgridspec(1, n_dev + 2, width_ratios=[1.0, 0.30] + [1] * n_dev)
    ax_e = fig.add_subplot(gse[0, 0])
    mean_patch = A_flat[:, 1:].mean(0)
    show_map(ax_e, mean_patch.reshape(side, side), CMAP, pct=100, gamma=1.0)
    ax_e.set_title("mean", pad=1.5, fontsize=6.5)
    anchors["e"] = ax_e
    fig.add_subplot(gse[:, 1]).set_axis_off()
    dev = A_flat[:, 1:] - mean_patch
    vmax = np.abs(dev).max()
    for i, node in enumerate(ATTN):
        ax = fig.add_subplot(gse[0, i + 2])
        ax.imshow(
            dev[_starts[i]].reshape(side, side),
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            interpolation="nearest",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_color("0.6")
            s_.set_linewidth(0.4)
        p = node["path"]
        ax.set_title(rf"$f_{{{int(p[0])}}}b_{{{int(p[1])}}}$", pad=1.5, fontsize=6, color="0.35")
    attn_caption = (
        f"CLS-token weight {A_flat[:, 0].mean():.3f}; deviation of each "
        rf"leaf $k_0$ from the mean" + "\n"
        rf"(all {len(A_flat)} factor maps: pairwise $\cos\geq{cos_min:.2f}$)"
    )

    # ── (f) the strongest real stimuli of each output circuit ────────────────
    n_top = min(8, np.asarray(NODES[0]["top_idx"]).shape[1])
    gsf = gs_bot[0, 1].subgridspec(n_c, n_top + 1, width_ratios=[0.42] + [1] * n_top)
    for j, c in enumerate(CIRC):
        row_label(
            fig,
            gsf[j, 0],
            rf"$f_{{{int(c['k'])}}}$",
            color=C_EVEN if c["profile"][0] > 0.5 else C_ODD,
        )
        for t in range(n_top):
            ax = fig.add_subplot(gsf[j, t + 1])
            ax.imshow(top_stims(D, NODES[0], j)[t, 0], cmap="gray_r", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("0.6")
                s.set_linewidth(0.4)
            if j == 0 and t == 0:
                anchors["f"] = ax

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

    _label("a", 0, "(a) informativity spectra, by layer of the block", dx=-0.030)
    _label("b", 0, "(b) output circuits", dx=-0.028)
    _label("c", 0, "(c) FFN units per circuit", dx=-0.020)
    _label(
        "d",
        1,
        "(d) $L_{\\mathrm{FFN1}}$ sub-factors $f_0$ to $f_6$ of each output circuit — "
        "weighted-average input, per-digit loading (blue even, red odd), dominant digit",
        dx=-0.006,
    )
    _label("e", 2, "(e) CLS attention per factor", dx=-0.022)
    p_e = ax_e.get_position()
    fig.text(
        max(p_e.x0 - 0.022, 0.002),
        p_e.y0 - 0.028,
        attn_caption,
        ha="left",
        va="top",
        fontsize=6,
        color="0.35",
        linespacing=1.25,
    )
    _label("f", 2, "(f) strongest stimuli per circuit", dx=-0.030)
    return fig
