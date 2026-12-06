"""Tables of the pruning baselines: BFT against magnitude, weight x activation, Taylor and LRP.

Paper: App. C.11 (Pruning Baselines): the specificities of Fig. 9a and the paired Wilcoxon tests
(n = 10 observations) of the text; the per-layer tables give the "pruning one layer at a time"
ranks. build_appendix_bundle.py reads metrics() from here for Fig. 9a.

Per observation (seed x target class), over the log-spaced fraction grid (0.1 to 20%; for the
whole-network runs of the CNN from 0.01%):
  target     mean relative target-accuracy drop, (base - acc) / base (necessity, an AUC)
  bystander  the same for the mean of the other classes
  spec       target - bystander (class specificity, the paper's selectivity claim)
  rho50      smallest fraction that halves target accuracy (log-interpolated)
  bys@rho50  relative bystander accuracy kept at rho50
Each baseline is reported in its better normalization (per-layer min-max or global, chosen by
mean spec), and the paired Wilcoxon tests compare BFT with that variant over observations.

Usage: summarize_prune_baselines.py [model ...] [--out DIR]
"""

import argparse
import json

import numpy as np
from scipy.stats import wilcoxon

# two values of an observation closer than this count as equal (a tie)
TIE = 1e-9
MODELS = ("mlp_even_odd", "mlp_digit", "cnn_cifar")
BASELINES = (
    "bft_kstar",
    "magnitude",
    "wxa",
    "wxa_ctr",
    "taylor",
    "taylor_ctr",
    "lrp",
    "lrp_ctr",
)
LABEL = {
    "bft_kstar": "BFT k* path (variant)",
    "magnitude": "|W|",
    "wxa": "|W a|",
    "wxa_ctr": "|W a| contrast",
    "taylor": "Taylor |W dz/dW|",
    "taylor_ctr": "Taylor contrast",
    "lrp": "LRP",
    "lrp_ctr": "LRP contrast",
    "random": "random",
    "bft": "BFT",
}
METRIC_KEYS = ("target", "bystander", "spec", "rho50", "bys50")


def metrics(o, m, fr):
    """Pruning metrics of one observation and ranking over the fraction grid.

    Paper: App. C.11, specificity = mean relative target drop minus mean relative bystander drop
    over the fraction grid. The bystander accuracy is the mean over the other classes, divided by
    their mean baseline. rho50 and bys50 are not reported in the paper.

    Parameters
    ----------
    o : dict, one observation of the results JSON (target_class, baseline, curves)
    m : str, the ranking (a key of o['curves'])
    fr : list of float, the fraction grid, ascending

    Returns
    -------
    dict with target and bystander (mean relative accuracy drop over the grid), spec
    (target - bystander), rho50 (smallest fraction that halves the target accuracy,
    interpolated in log10 of the fraction; NaN when no fraction does) and bys50 (relative
    bystander accuracy kept at rho50)
    """
    d, cl = str(o["target_class"]), list(o["baseline"])
    oth = [c for c in cl if c != d]
    bt = o["baseline"][d]
    bb = np.mean([o["baseline"][c] for c in oth])
    t = np.array([o["curves"][m][str(f)][d] for f in fr]) / bt
    b = np.array([np.mean([o["curves"][m][str(f)][c] for c in oth]) for f in fr]) / bb
    lf = np.log10(fr)
    if t[0] <= 0.5:
        r50, k50 = fr[0], b[0]
    elif t.min() > 0.5:
        r50, k50 = np.nan, np.nan
    else:
        i = int(np.argmax(t <= 0.5))
        w = (t[i - 1] - 0.5) / (t[i - 1] - t[i])
        r50 = 10 ** (lf[i - 1] + w * (lf[i] - lf[i - 1]))
        k50 = b[i - 1] + w * (b[i] - b[i - 1])
    return dict(
        target=1 - t.mean(),
        bystander=1 - b.mean(),
        spec=b.mean() - t.mean(),
        rho50=r50,
        bys50=k50,
    )


def p_or_nan(a, b):
    """p-value of the paired Wilcoxon test, NaN when no pair differs by more than TIE.

    Paper: App. C.11 (and App. C.8): two-sided paired Wilcoxon signed-rank test over observations.
    """
    if not (np.abs(np.asarray(a) - np.asarray(b)) > TIE).any():
        return float("nan")
    return float(wilcoxon(a, b).pvalue)


def load(name, per_layer=False):
    """The results of a model (whole network or per layer), None when they are not there."""
    # imported here so that metrics stays importable without torch (the bundle builder uses it)
    from common import results_dir

    path = results_dir() / (
        f"prune_baselines_{name}" + ("_perlayer" if per_layer else "") + ".json"
    )
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def table(R, tag=""):
    """Print the table of one pool and return its metrics.

    Parameters
    ----------
    R : dict, a results JSON
    tag : '' for the whole network, '/L<l>' for one layer's pool

    Returns
    -------
    {ranking: {metric: (n_obs,) array}}, rankings named without the tag
    """
    fr, obs = R["fractions"], R["per_obs"]
    M = {}
    for m in R["methods"]:
        if not (m.endswith(tag) if tag else "/L" not in m):
            continue
        per_obs = [metrics(o, m, fr) for o in obs]
        M[m[: len(m) - len(tag)]] = {k: np.array([v[k] for v in per_obs]) for k in METRIC_KEYS}

    def row(m):
        return (
            f"{np.nanmean(M[m]['target']):.2f} | {np.nanmean(M[m]['bystander']):.2f} | "
            f"{np.nanmean(M[m]['spec']):.2f} | {100 * np.nanmedian(M[m]['rho50']):.2g} | "
            f"{np.nanmean(M[m]['bys50']):.2f}"
        )

    print(
        "\n| ranking | norm | target drop | bystander drop | specificity | rho50 (%) "
        "| bystander kept at rho50 | BFT spec > (obs) | p spec | p target |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    print(f"| BFT | layer | {row('bft')} | — | — | — |")
    best = {}
    # App. C.11: each baseline in the better of its two normalizations (by mean specificity)
    for b in BASELINES:
        variants = [v for v in (b, b + "@global") if v in M]
        m = max(variants, key=lambda v: np.mean(M[v]["spec"]))
        best[b] = m
        bs, ms = M["bft"]["spec"], M[m]["spec"]
        print(
            f"| {LABEL[b]} | {'global' if '@' in m else 'layer'} | {row(m)} | "
            f"{int((bs > ms + TIE).sum())}/{int((np.abs(bs - ms) > TIE).sum())} | "
            f"{p_or_nan(bs, ms):.2g} | {p_or_nan(M['bft']['target'], M[m]['target']):.2g} |"
        )
    print(f"| random | — | {row('random')} | — | — | — |")
    strongest = max(best.values(), key=lambda v: np.mean(M[v]["spec"]))
    print(
        f"\nstrongest baseline by specificity: {strongest} "
        f"({np.mean(M[strongest]['spec']):.2f} vs BFT {np.mean(M['bft']['spec']):.2f})"
    )
    return M


def summarize(name):
    """Print the whole-network table of a model and, when they exist, its per-layer tables."""
    R = load(name)
    if R is None:
        print(f"\n## {name}: no results yet")
    else:
        print(
            f"\n## {name}, whole network (paper protocol): {len(R['per_obs'])} observations, "
            f"fractions {R['fractions'][0]:g}-{R['fractions'][-1]:g}"
        )
        table(R)
    R = load(name, per_layer=True)
    if R is None:
        return
    Ms = []
    for layer, layer_name in enumerate(R["layer_names"]):
        print(f"\n### {name}, layer {layer} ({layer_name}) only")
        Ms.append(table(R, f"/L{layer}"))
    meths = ["bft", *BASELINES, "random"]
    print(
        f"\n### {name}, specificity per layer "
        f"(BFT rank among the {len(meths) - 2} non-variant rankings)"
    )
    print("| layer | " + " | ".join(LABEL[m] for m in meths) + " | BFT rank |")
    print("|---" * (len(meths) + 2) + "|")
    for layer, M in enumerate(Ms):
        sp = {m: np.mean(M[m]["spec"]) for m in meths}
        # BFT's rank against the 8 other rankings, random included (so 1 to 9); random is
        # never above BFT in a layer where a ranking is class-specific, so in those layers it
        # is the rank among the eight rankings of App. C.11
        rank = 1 + sum(sp[m] > sp["bft"] for m in meths if m not in ("bft", "bft_kstar"))
        print(f"| {layer} | " + " | ".join(f"{sp[m]:.2f}" for m in meths) + f" | {rank} |")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("models", nargs="*", help=f"default: {', '.join(MODELS)}")
    parser.add_argument("--out", help="read the results of a check run under this folder")
    args = parser.parse_args(argv)
    # imported here so that metrics stays importable without torch (the bundle builder uses it)
    from common import use_output_dir

    use_output_dir(args.out)
    for name in args.models or MODELS:
        summarize(name)


if __name__ == "__main__":
    main()
