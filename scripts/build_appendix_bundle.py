#!/usr/bin/env python3
"""Pack the results of the appendix experiments into the bundles appendix and appendix_stats.

    python scripts/build_appendix_bundle.py

Reads the stored JSONs of ``logs/results/appendix/`` (written by the scripts in
``scripts/appendix/``, see its README) and writes ``figures/figdata/appendix.{npz,json}``, so the
``figR_*`` figures (``figures/paper_appendix.py``) draw these results without the experiment code.
Nothing is re-run. Sections:

- ``link_mlp`` / ``link_cnn``: drop of every parent factor when a child's top weights are pruned
  (8x4x2 MLP L2 -> L1 at 1% of W1; CIFAR-10 CNN classifier -> conv4 at 0.5% of conv4).
  Paper: App. C.9, Fig. 7a,b (the paper's measure M2; M4 in the scripts).
- ``sub_mlp``: per-digit accuracy drop when a digit sub-circuit of the 784 -> 8 layer is pruned.
  Paper: App. C.10, Fig. 8a (and Fig. 3).
- ``sub_cnn``: per-group accuracy drop when a conv4 orientation sub-factor is pruned.
  Paper: App. C.10, Fig. 8b (and Fig. 3).
- ``baselines``: class specificity of BFT vs magnitude / |Wa| / Taylor / LRP pruning.
  Paper: App. C.11, Fig. 9a.
- ``imagenet``: the frozen ImageNet tree on random held-out images. Paper: App. C.13, Fig. 10a.
- ``tau``: pruning and fingerprint separability across the gate tau. Paper: App. C.12, Fig. 9b,c.
- ``imagenet_traced``: the traced ImageNet population: fine labels, categories, root loadings.

``appendix_stats`` holds ``class_mix``, the ImageNet class mix and its pairing null
(``figstats.imagenet_class_mix``). Paper: App. C.14, Fig. 10b,c.
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXPS = REPO / "scripts" / "appendix"
RES = REPO / "logs" / "results" / "appendix"
sys.path[:0] = [str(REPO), str(EXPS)]

from src import figdata  # noqa: E402
from src.export import figstats  # noqa: E402
from summarize_prune_baselines import metrics  # noqa: E402
from summarize_tau import prune_drops  # noqa: E402

CIFAR = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def read(name):
    return json.load(open(RES / f"{name}.json"))


def link_mlp():
    """8x4x2 MLP, L2 -> L1: rows = pruned child, columns = parent factor (odd, 4, 0).

    Paper: Fig. 7a,c (App. C.9): the first count, 1% of W_1, dominant-set drops, positive
    importance.
    """
    (R,) = read("link_mlp0").values()
    m4 = R["M4"]["pos"]
    n = str(m4["counts"][0])
    perm = [np.mean([r[i] for r in m4["perm"][n][i]]) for i in range(len(m4["perm"][n]))]
    return {
        "drop": np.asarray(m4["actual"][n]),
        "random": np.asarray(m4["random"][n]["mean"]),
        "perm_own": np.asarray(perm),
        "labels": ["odd", "4", "0"],
        "frac": int(n) / m4["n_weights"],
    }


def link_cnn():
    """CIFAR-10 CNN, classifier -> conv4: 13 x 13, labeled by each root factor's top class.

    Paper: Fig. 7b,c (App. C.9): the first count, 0.5% of conv4.
    """
    R = read("link_cnn")
    n = str(R["M4"]["counts"][0])
    M = R["M4"][n]
    A = np.asarray(M["actual"])
    perm = [np.mean([r[i] for r in M["perm"][i]]) for i in range(len(A))]
    return {
        "drop": A,
        "random": np.asarray(M["random_mean"]),
        "perm_own": np.asarray(perm),
        "top_class": np.array([m["top_class"] for m in R["M0"]]),
        "class_names": CIFAR,
        "frac": int(n) / R["M4"]["n_weights"],
    }


def sub_mlp():
    """Accuracy drop per digit (0, 4, 1, 3) for each destroyed digit sub-circuit of L0, test set.

    Paper: Fig. 8a (App. C.10); L0 is the paper's L1 (input layer).
    """
    R = read("subcircuit_prune_mlp")
    base, fr, dig = R["baseline"]["test"], R["fractions"], ["0", "4", "1", "3"]
    out = {"fractions": np.asarray(fr), "digits": np.array([0, 4, 1, 3])}
    for key in ("0_not_4", "4_not_0", "1_not_3", "3_not_1"):
        runs = R["runs"][f"{key}|L0"]
        out[key] = {
            m: np.array([[base[d] - runs[m]["test"][str(f)][d] for d in dig] for f in fr])
            for m in ("factor_own", "attr_own", "random")
        }
    return out


def sub_cnn():
    """Accuracy drop per orientation group for the horse (f1 vs f2) and ship (f1 vs f3) pairs.

    Paper: Fig. 8b (App. C.10).

    Columns: own orientation = mean(a, flip_b), mirror orientation = mean(b, flip_a), other
    classes. Rows of 'own' prune sub-factor a, rows of 'sibling' prune b (so for b the 'own'
    orientation is the second column). '<ranking>_groups' holds the four groups unpooled, columns
    a, flip_b (both in a's orientation), b, flip_a (both in b's): flip_x is group x mirrored.
    """
    out = {}
    for name, run in (("horse", "cnn_conv4_prune_2_1v2"), ("ship", "cnn_conv4_prune_10_1v3")):
        R = read(run)
        base = R["baseline"]
        fr = sorted(R["runs"]["own"], key=float)

        def drops(m):
            """(pooled (n_fractions, 3), unpooled (n_fractions, 4)) drops of ranking m."""
            pooled, groups = [], []
            for f in fr:
                d = {g: base[g] - v for g, v in R["runs"][m][f].items()}
                pooled.append(
                    [(d["a"] + d["flip_b"]) / 2, (d["b"] + d["flip_a"]) / 2, d["other_classes"]]
                )
                groups.append([d["a"], d["flip_b"], d["b"], d["flip_a"]])
            return np.array(pooled), np.array(groups)

        out[name] = {
            "node": R["node"],
            "a": R["a"],
            "b": R["b"],
            "fractions": np.array(fr, float),
        }
        for m in ("own", "sibling", "class", "random"):
            out[name][m], out[name][f"{m}_groups"] = drops(m)
    return out


def baselines():
    """Whole-network specificity (target - bystander drop) per model, each baseline in its better
    normalization, as in summarize_prune_baselines.py.

    Paper: Fig. 9a (App. C.11).
    """
    out = {
        "methods": [
            "bft",
            "magnitude",
            "wxa",
            "wxa_ctr",
            "taylor",
            "taylor_ctr",
            "lrp",
            "lrp_ctr",
            "random",
        ]
    }
    for model in ("mlp_even_odd", "mlp_digit", "cnn_cifar"):
        R = read(f"prune_baselines_{model}")
        fr, obs = R["fractions"], R["per_obs"]
        spec = {
            m: np.mean([metrics(o, m, fr)["spec"] for o in obs])
            for m in R["methods"]
            if "/L" not in m
        }
        out[model] = np.array(
            [max(spec[v] for v in (m, m + "@global") if v in spec) for m in out["methods"]]
        )
    return out


def imagenet():
    """Root call and network category accuracy per pool, Fig. 10a (App. C.13)."""
    R = read("imagenet_heldout")
    pools = ["traced", "val_rest", "val_new", "train16"]

    def get(key):
        return np.array([R["pools"][p][key] for p in pools])  # (pool, mean/lo/hi)

    return {
        "pools": pools,
        "n": np.array([R["pools"][p]["n"] for p in pools]),
        "network": get("net_cat_acc"),
        "tree": get("root_call_acc"),
        "chance": 1 / 8,
    }


def tau():
    """Target / bystander drops (Fig. 9b) and task-label silhouette (Fig. 9c) per tau, App. C.12."""
    out = {}
    for model in ("mlp_even_odd", "mlp_digit", "cnn_cifar"):
        R = read(f"tau_sensitivity_{model}")
        taus = [str(t) for t in R["taus"]]

        def per(f):
            return np.array([np.mean([f(r, r["per_tau"][t]) for r in R["runs"]]) for t in taus])

        rnd = np.mean(
            [
                np.mean(
                    [
                        r["baseline"][c] - np.mean([r["random"][f][c] for f in r["random"]])
                        for c in r["baseline"]
                    ]
                )
                for r in R["runs"]
            ]
        )
        out[model] = {
            "taus": np.asarray(R["taus"]),
            "paper_tau": R["paper_tau"],
            "target": per(lambda r, x: prune_drops(r, x)[0]),
            "bystander": per(lambda r, x: prune_drops(r, x)[1]),
            "silhouette": per(lambda r, x: x["separability"]["task"]["silhouette"]),
            "random": float(rnd),
        }
    return out


def imagenet_traced():
    """The traced ImageNet population, the input of the class mix (App. C.14, Fig. 10b,c)."""
    R = read("imagenet_traced")
    return {
        "fine": np.asarray(R["fine"]),
        "cat": np.asarray(R["cat"]),
        "root_W": np.asarray(R["root_W"]),
        "lam": np.asarray(R["lam"]),
        "fine_ids": np.asarray(R["fine_ids"]),
        "fine_names": R["fine_names"],
        "category_names": R["category_names"],
    }


if __name__ == "__main__":
    traced = imagenet_traced()
    figdata.save(
        "appendix",
        {
            "link_mlp": link_mlp(),
            "link_cnn": link_cnn(),
            "sub_mlp": sub_mlp(),
            "sub_cnn": sub_cnn(),
            "baselines": baselines(),
            "imagenet": imagenet(),
            "tau": tau(),
            "imagenet_traced": traced,
        },
    )
    class_mix = figstats.imagenet_class_mix(
        traced["root_W"], traced["lam"], traced["fine"], traced["cat"]
    )
    figdata.save("appendix_stats", {"class_mix": class_mix})
