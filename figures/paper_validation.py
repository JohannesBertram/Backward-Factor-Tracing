"""Paper figure of the cross-model validation: figP_validation."""

from __future__ import annotations

import re

import matplotlib
import matplotlib.patches
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np

from figures import figstyle
from figures.style import figure
from figures.panels import (
    PANEL_LABEL,
    tint,
)


def _causal_r2(d):
    """The causal-reconstruction R² of one node or control: 1 - ||z - z_hat||² / ||z - z_mean||²
    on the true pre-activation scale, as the paper defines it ('preact_r2')."""
    return float(d["preact_r2"])


def _val_causal_nodes(D):
    """(layer index, pre-activation R²) for every causally reconstructed node.

    S2 walks the traced tree; FU2 covers fc nodes S2 could not reach, which in
    layer-dict mode (ViT) is the only causal measurement there is. Node ids carry
    the layer as their 'L<i>:' prefix.
    """
    if isinstance(D.get("recon"), dict):
        nodes = D["recon"]["per_node"]
        return (
            np.array([int(n["layer_idx"]) for n in nodes]),
            np.array([_causal_r2(n) for n in nodes]),
            "S2",
        )
    fu2 = D.get("FU2_recon_fc")
    if isinstance(fu2, dict) and fu2:
        items = sorted(fu2.items())
        return (
            np.array([int(re.match(r"L(\d+)", k).group(1)) for k, _ in items]),
            np.array([_causal_r2(v) for _, v in items]),
            "FU2",
        )
    return None, None, None


def _layer_shades(n, base):
    """Input layer darkest -> output layer lightest, so depth is readable."""
    return [tint(base, 0.62 * i / max(n - 1, 1)) for i in range(n)]


def _faith_row(name, D):
    """One model's faithfulness numbers from its nb09 bundle: causal
    reconstruction (with its random-rank floor and exact ceiling), NNLS
    round-trip, and NMF-seed stability. A metric a model cannot supply is None
    (no causal reconstruction for the pretrained SqueezeNet, no round-trip for
    the ViT's attention nodes)."""
    caps = D["caps"]
    li, r2, src = _val_causal_nodes(D)
    rc = D.get("recon_controls", {})  # empty for models with no fc-root controls

    def cv(key):
        vs = [_causal_r2(n[key]) for n in rc.values() if key in n] if isinstance(rc, dict) else []
        return float(np.mean(vs)) if vs else None

    stab = D["stability"]["per_layer"]
    rt = D.get("roundtrip")
    return dict(
        name=name,
        src=src,
        recon=float(np.median(r2)) if li is not None else None,
        floor=cv("random_R"),
        ceil=cv("exact"),
        rt=(float(rt["median"]) if caps["roundtrip"] and isinstance(rt, dict) else None),
        stab=float(np.mean([stab[k]["mean"] for k in stab])),
        stab_sd=float(np.std([stab[k]["mean"] for k in stab])),
    )


@figure(
    "figP_validation",
    reads=[
        "nb09_mlp_even_odd_validation",
        "nb09_mlp_digit_validation",
        "nb09_cnn_cifar_validation",
        "nb09_vit_mnist_validation",
        "nb09_imagenet_cnn_validation",
    ],
    mode="appendix",
)
def figP_validation(D):
    """Message: the cross-model validation figure — on every model the
    decomposition is faithful (a–c: causal reconstruction between a random-rank
    floor and the exact ceiling, NNLS round-trip, NMF-seed stability), the BFT
    fingerprint is the more class-separable code (d,e: it out-silhouettes the
    full-concatenation activation baseline at both native and matched dimension
    and a random-projection null, and the weight term earns its place), and the
    factors are a property of the arbor rather than the exact NMF rank (f,g:
    K*±1 robustness and the rank sweep). Merges the former Figs. P/Q/R; the two
    honest gaps in (a,b) are shown as n/a rather than hidden.

    Ignores its D argument: loads all five nb09 validation bundles once and reads
    faithfulness (a–c), separability (d,e) and rank robustness (f,g) from them."""
    from src import figdata

    Ds = [(name, figdata.load(b)) for name, b in _VAL_MODELS]
    frows = [_faith_row(name, Dm) for name, Dm in Ds]
    srows = [_sil_row(name, Dm) for name, Dm in Ds]
    n = len(Ds)

    C_BFT, C_ACT = figstyle.color("ours"), figstyle.color("baseline")
    C_RAND, C_CEIL = figstyle.color("random"), figstyle.color("ceiling")
    y = np.arange(n)[::-1]

    # row heights in inches — generous, so nothing is squished (four bands:
    # faithfulness bars, separability bars, rank sensitivity, rank sweep)
    W = 6.975
    H = [
        0.24,  # 0  faithfulness legend
        1.42,  # 1  band A — (a–c) faithfulness, 3 horizontal-bar panels
        0.22,  # 2  spacer
        1.74,  # 3  band B — (d,e) separability, 2 grouped-bar panels
        0.24,  # 4  spacer
        0.16,  # 5  label (f)
        1.08,  # 6  band C — (f) rank sensitivity, 5 small multiples
        0.16,  # 7  label (g)
        1.12,
    ]  # 8  band D — (g) rank sweep, 5 small multiples
    figstyle.apply(
        venue="aaai2024",
        width="full",
        nrows=1,
        ncols=1,
        mode="appendix",
        height_to_width_ratio=sum(H) / W,
    )
    fig = plt.figure()
    fig.set_layout_engine("constrained", h_pad=0.03, w_pad=0.05, hspace=0.03, wspace=0.06)
    gs = fig.add_gridspec(len(H), 1, height_ratios=H, hspace=0.0)
    sp = {r: fig.add_subplot(gs[r]) for r in (0, 2, 4, 5, 7)}
    for s_ in sp.values():
        s_.set_axis_off()

    # ── (a–c) the decomposition is faithful ──────────────────────────────────
    gsa = gs[1].subgridspec(1, 3, width_ratios=[1.32, 1.0, 1.0], wspace=0.08)
    ax_r, ax_t, ax_s = [fig.add_subplot(gsa[0, c]) for c in range(3)]

    def barpanel(ax, key, title, *, gate=None, left=False, err_key=None):
        for yi, r in zip(y, frows):
            v = r[key]
            if v is None:
                ax.text(
                    0.03,
                    yi,
                    "n/a",
                    va="center",
                    ha="left",
                    fontsize=6.4,
                    color="0.6",
                    style="italic",
                )
                continue
            ax.barh(yi, v, height=0.62, color=C_BFT, edgecolor="0.25", lw=0.3, zorder=3)
            if err_key is not None and r.get(err_key):
                ax.errorbar(
                    v,
                    yi,
                    xerr=r[err_key],
                    fmt="none",
                    ecolor="0.2",
                    elinewidth=0.7,
                    capsize=1.6,
                    capthick=0.7,
                    zorder=4,
                )
            ax.text(
                min(v, 1.0) + 0.02,
                yi,
                f"{v:.2f}",
                va="center",
                ha="left",
                fontsize=6.4,
                color="0.3",
            )
        if gate is not None:
            ax.axvline(gate, color="0.4", lw=0.8, ls=":", zorder=2)
            ax.text(
                gate - 0.03,
                -0.55,
                f"{gate:g} gate",
                ha="right",
                va="center",
                fontsize=6.0,
                color="0.4",
            )
        ax.set_xlim(0, 1.2)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "", "1"])
        ax.set_ylim(-0.8, n - 0.2)
        ax.set_title(title, fontsize=PANEL_LABEL, pad=3, fontweight="bold")
        ax.tick_params(length=1.5, pad=1.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_yticks(y)
        ax.set_yticklabels([r["name"] for r in frows] if left else [], fontsize=6.6)

    barpanel(ax_r, "recon", r"(a) causal recon. $R^2$", left=True)
    for yi, r in zip(y, frows):
        if r["recon"] is None:
            continue
        if r["floor"] is not None:
            ax_r.scatter(
                max(r["floor"], 0.0), yi, marker="|", s=46, color=C_RAND, linewidths=1.2, zorder=5
            )
        if r["ceil"] is not None:
            ax_r.scatter(
                min(r["ceil"], 1.19), yi, marker="|", s=46, color=C_CEIL, linewidths=1.2, zorder=5
            )
    barpanel(ax_t, "rt", "(b) NNLS round-trip")
    barpanel(ax_s, "stab", "(c) NMF-seed stability", gate=0.85, err_key="stab_sd")

    handles = [
        matplotlib.patches.Patch(fc=C_BFT, ec="0.25", lw=0.3, label="BFT"),
        matplotlib.lines.Line2D(
            [], [], color=C_RAND, lw=1.2, marker="|", ls="none", ms=7, label="random-rank floor (a)"
        ),
        matplotlib.lines.Line2D(
            [], [], color=C_CEIL, lw=1.2, marker="|", ls="none", ms=7, label="exact ceiling (a)"
        ),
        matplotlib.lines.Line2D(
            [], [], color="0.4", lw=0.8, ls=":", label="0.85 stability gate (c)"
        ),
    ]
    sp[0].legend(
        handles=handles,
        loc="center",
        ncol=4,
        fontsize=6.8,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.6,
        borderpad=0.0,
    )

    # ── (d,e) the fingerprint is the more class-separable code ───────────────
    gsb = gs[3].subgridspec(1, 2, wspace=0.14)
    ax_d, ax_e = fig.add_subplot(gsb[0, 0]), fig.add_subplot(gsb[0, 1])
    xg = np.arange(n)
    wbar = 0.36

    from math import comb

    def _sign_p(n_pos, n_tot):  # one-sided sign test p-value
        return sum(comb(n_tot, k) for k in range(n_pos, n_tot + 1)) / 2**n_tot

    def grouped(ax, k0, k1, c0, c1, l0, l1):
        top = max(max(r[k0], r[k1]) for r in srows)
        ax.bar(
            xg - wbar / 2,
            [r[k0] for r in srows],
            wbar,
            color=c0,
            edgecolor="0.25",
            lw=0.3,
            zorder=3,
            label=l0,
        )
        ax.bar(
            xg + wbar / 2,
            [r[k1] for r in srows],
            wbar,
            color=c1,
            edgecolor="0.25",
            lw=0.3,
            zorder=3,
            label=l1,
        )
        ax.set_ylim(0, top * 1.20)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_ylabel("cosine silhouette", fontsize=7, labelpad=2)
        ax.set_xticks(xg)
        ax.set_xticklabels([r["name"] for r in srows], fontsize=6.4, rotation=20, ha="right")
        ax.tick_params(length=1.5, pad=1.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.legend(
            fontsize=6.6,
            frameon=False,
            loc="upper right",
            handlelength=0.9,
            handletextpad=0.35,
            borderpad=0.1,
            labelspacing=0.25,
        )
        n_pos = int(sum(r[k0] > r[k1] for r in srows))
        ax.text(
            0.02,
            0.98,
            f"{n_pos}/{len(srows)} models,\n$p$={_sign_p(n_pos, len(srows)):.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.0,
            color="0.2",
            linespacing=1.1,
        )

    # (d) the fingerprint against the full-concatenation activation baseline
    # (every spanned layer's input; conv maps average-pooled over space, attn
    # tokens collapsed by the CLS weighting the arbor uses) at its native width
    # and PCA-reduced to the fingerprint dimension, plus a random-projection null
    # at that matched width.  Native ~ matched on both sides, so the fingerprint's
    # lead is not a dimensionality artifact.  Shuffled-label floor (~0) dotted.
    DBARS = [
        ("fp_sil", C_BFT, "BFT fingerprint"),
        ("act_raw_sil", C_ACT, "concat. act. (native)"),
        ("act_sil", tint(C_ACT, 0.45), "concat. act. (matched)"),
        ("act_rand_sil", "0.72", "random proj. (matched)"),
    ]
    nb_d = len(DBARS)
    dw = 0.84 / nb_d
    dtop = max(max((r[k] for k, _, _ in DBARS if r.get(k) is not None), default=0.0) for r in srows)
    for j, (key, col, lab) in enumerate(DBARS):
        xoff = (j - (nb_d - 1) / 2) * dw
        pts = [(xi + xoff, r[key]) for xi, r in zip(xg, srows) if r.get(key) is not None]
        ax_d.bar(
            [p[0] for p in pts],
            [p[1] for p in pts],
            dw,
            color=col,
            edgecolor="0.25",
            lw=0.3,
            zorder=3,
            label=lab,
        )
    ax_d.axhline(0.0, color="0.55", lw=0.6, ls=":", zorder=2)
    ax_d.set_ylim(min(0.0, min(r["shuf_sil"] for r in srows)) - 0.01, dtop * 1.38)
    ax_d.set_yticks([0, 0.2, 0.4])
    ax_d.set_ylabel("cosine silhouette", fontsize=7, labelpad=2)
    ax_d.set_xticks(xg)
    ax_d.set_xticklabels([r["name"] for r in srows], fontsize=6.4, rotation=20, ha="right")
    ax_d.tick_params(length=1.5, pad=1.5)
    for s_ in ("top", "right"):
        ax_d.spines[s_].set_visible(False)
    ax_d.legend(
        fontsize=6.0,
        frameon=False,
        loc="upper right",
        ncol=2,
        handlelength=0.9,
        handletextpad=0.35,
        borderpad=0.1,
        labelspacing=0.2,
        columnspacing=0.9,
    )
    n_pos_d = int(sum(r["fp_sil"] > r["act_sil"] for r in srows))
    ax_d.text(
        0.015,
        0.98,
        f"fp $>$ matched act\n{n_pos_d}/{len(srows)}, $p$={_sign_p(n_pos_d, len(srows)):.3f}",
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=6.0,
        color="0.2",
        linespacing=1.1,
    )
    ax_d.set_title(
        "(d) fingerprint vs. activation baselines", fontsize=7.5, pad=3, fontweight="bold"
    )
    grouped(
        ax_e,
        "arbor_nmf",
        "act_nmf",
        C_BFT,
        tint(C_ACT, 0.5),
        r"arbor NMF ($W\!\cdot\!a$)",
        "activation-only NMF",
    )
    ax_e.set_title("(e) the weight term earns its place", fontsize=7.5, pad=3, fontweight="bold")

    # ── (f) sensitivity to the rank, (g) rank vs. arbor reconstruction ───────
    gsc = gs[6].subgridspec(1, n, wspace=0.10)
    gsd = gs[8].subgridspec(1, n, wspace=0.10)
    for c, (name, Dm) in enumerate(Ds):
        ac = fig.add_subplot(gsc[0, c])
        _draw_ranksens(ac, Dm, ylab=(c == 0))
        ac.set_title(name, fontsize=7, pad=2)
        ad = fig.add_subplot(gsd[0, c])
        _draw_ranksweep(ad, Dm, ylab=(c == 0))

    figstyle.freeze(fig)
    for row, txt in (
        (
            5,
            r"(f) sensitivity to the rank ($K^{*}\!\pm\!1$; each dot a "
            r"node, bar the median)",
        ),
        (7, "(g) rank vs. arbor reconstruction (dot: rank used, line shade: layer depth)"),
    ):
        fig.text(
            0.006,
            sp[row].get_position().y0,
            txt,
            ha="left",
            va="bottom",
            fontsize=PANEL_LABEL,
            fontweight="bold",
        )
    return fig


def _draw_ranksens(ax, D, *, ylab=False):
    """Panel-e drawing for one model: how close the re-run factors stay to the
    K* factors when the rank is set to K*-1, K* and K*+1 — the factors are a
    property of the arbor, not of the exact rank."""
    C_BFT = figstyle.color("ours")
    ks = D["stability"]["k_sensitivity"]
    COLS = [
        (r"$-1$", np.asarray(ks["k_minus1"]), tint(C_BFT, 0.45)),
        (r"$K^{*}$", np.asarray(ks["k_star"]), C_BFT),
        (r"$+1$", np.asarray(ks["k_plus1"]), tint(C_BFT, 0.45)),
    ]
    rng = np.random.default_rng(1)
    for i, (lab, v, col) in enumerate(COLS):
        x = i + (rng.random(len(v)) - 0.5) * 0.3
        ax.scatter(x, v, s=7, color=col, edgecolor="none", alpha=0.8, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color="0.2", lw=0.9, zorder=4)
    ax.set_xticks(range(3))
    ax.set_xticklabels([c[0] for c in COLS], fontsize=6)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", ".5", "1"] if ylab else [])
    ax.tick_params(length=1.5, pad=1.5)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    if ylab:
        ax.set_ylabel(r"cosine to $K^{*}$", fontsize=6.5, labelpad=1)


def _draw_ranksweep(ax, D, *, ylab=False):
    """Panel-f drawing for one model: arbor reconstruction R^2 against the NMF
    rank K for every layer (dot: the rank used) — the choice sits on a plateau,
    not a cliff."""
    C_BFT = figstyle.color("ours")
    fu = D["FU1_rank_sweep"]["per_layer"]
    fkeys = sorted(fu, key=int)
    fshades = _layer_shades(len(fkeys), C_BFT)
    for k, col in zip(fkeys, fshades):
        sw = fu[k]["sweep"]
        K = np.array([s["K"] for s in sw])
        R = np.array([s["recon_r2"] for s in sw])
        ax.plot(K, R, color=col, lw=0.8, alpha=0.9, zorder=2)
        dk = int(fu[k]["default_k"])
        if dk in K:
            ax.scatter(
                [dk],
                [R[list(K).index(dk)]],
                s=11,
                color=col,
                zorder=4,
                edgecolor="white",
                linewidth=0.4,
            )
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", ".5", "1"] if ylab else [])
    ax.tick_params(length=1.5, pad=1.5)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.set_xlabel(r"rank $K$", fontsize=6.5, labelpad=1)
    if ylab:
        ax.set_ylabel(r"arbor $R^2$", fontsize=6.5, labelpad=1)


_VAL_MODELS = [
    ("MLP even/odd", "nb09_mlp_even_odd_validation"),
    ("MLP digit", "nb09_mlp_digit_validation"),
    ("CIFAR-10 CNN", "nb09_cnn_cifar_validation"),
    ("TinyViT", "nb09_vit_mnist_validation"),
    ("ImageNet", "nb09_imagenet_cnn_validation"),
]


def _sil_row(name, D):
    """One model's silhouette numbers from its nb09 bundle: the BFT fingerprint
    against the full-concatenation activation baseline — at its native width, then
    PCA-reduced to the fingerprint dimension (the separability claim), a
    random-projection null at that same width, and the shuffled-label floor — plus
    the weight-term advantage (the same NMF run on the arbor $W\\!\\cdot\\!a$ vs on
    the activations alone).

    `act_rand_sil` is None for the models whose concatenated activations are already
    no wider than the fingerprint (no dimensions to project away)."""
    sep = D["separability"]
    bf = sep["by_fine"]

    def g(k):
        return float(bf[k]["silhouette"]) if k in bf else None

    a1 = D["A1_weight_vs_activation"]["fingerprint_separability"]
    return dict(
        name=name,
        fp_sil=g("bft_fingerprint"),
        act_raw_sil=g("raw_activations"),  # full-concat, native width
        act_sil=g("act_matched"),  # full-concat, PCA-matched
        act_rand_sil=g("act_randproj"),  # random-projection null
        shuf_sil=float(sep["null_shuffled_labels"]["silhouette"]),
        arbor_nmf=float(a1["arbor_nmf"]["silhouette"]),
        act_nmf=float(a1["activation_nmf"]["silhouette"]),
    )
