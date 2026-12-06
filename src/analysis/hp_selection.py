"""Hyperparameter (per-layer rank) selection by held-out arbor reconstruction.

Paper: App. C.5 (Selecting the Rank Bounds); its output is the k_max and B of Table 1
(App. C.4). The pipeline runs it as the rank_check stage on the final tree's own arbors (the
consistency check of App. C.5). Fig. 6g is not drawn from this module but from the in-sample
sweep of analysis.validation._fu1.

The held-out rank selection, as a library. Selects each layer's NMF rank as the
smallest K whose *held-out* arbor reconstruction R² is within ``plateau_eps`` of that
layer's best, then imposes three structural constraints so the circuit tree exposes
the class structure:

  1. output-layer rank >= n_classes + last_extra;
  2. every output factor is traced (n_branches[out] = k_max[out]);
  3. every output factor splits one layer back (n_branches[out-1] >= 2).

(App. C.5: output rank floored at n_classes + 4, +2 for the two binary models; B_L = k_max^L;
B_{L-1} >= 2, 3 on CIFAR-10.)

The rule reads no fingerprint / separability metric, so selecting on it cannot
inflate the reported separability. Held-out ≈ in-sample in practice (the arbor NMF
does not overfit at these ranks); the held-out split is what *demonstrates* that.

``select_ranks`` consumes arbors already built by the caller (via
``src.core.arbors.node_pos_arbor``),
keeping this module free of model/context specifics.
"""

import numpy as np
from sklearn.decomposition import MiniBatchNMF

from ..core.factorize import _safe_init


def stratified_split(y, frac, seed=0):
    """Disjoint (fit, holdout) row indices, stratified so every class is in both.

    Paper: App. C.5: the split is stratified by class, the only place labels enter the
    selection. A class with a single row goes to the fit split only.
    """
    rng = np.random.default_rng(seed)
    fit, ho = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_ho = max(1, int(round(frac * len(idx)))) if len(idx) > 1 else 0
        ho.extend(idx[:n_ho])
        fit.extend(idx[n_ho:])
    return np.sort(np.array(fit, int)), np.sort(np.array(ho, int))


def _mb_nmf(X, K, max_iter):
    """MiniBatchNMF with the solver settings of App. C.6, Table 2 (max_iter passed in).

    Init nndsvda with random fallback, batch size max(64, min(1024, S // 4)), tol 1e-3,
    patience 5, l1_ratio 0. The sweep passes max_iter=300 (App. C.7: 300 iterations for
    auxiliary refits).
    """
    n_s, n_f = X.shape
    return MiniBatchNMF(
        n_components=K,
        init=_safe_init(K, n_s, n_f),
        random_state=0,
        max_iter=max_iter,
        batch_size=max(64, min(1024, n_s // 4)),
        tol=1e-3,
        max_no_improvement=5,
        l1_ratio=0,
    )


def _k_grid(cap, n_cols, wide_thresh=100_000):
    """Ranks to sweep: 1..cap, or the coarse grid 1, 2, 3, 4, 6, 8, ..., 16 for arbors with more
    than 100,000 columns (App. C.5: CIFAR-10 conv4 and the SqueezeNet classifier). The entries
    20 and 24 lie above every cap the paper uses."""
    if n_cols < wide_thresh:
        return list(range(1, cap + 1))
    coarse = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24]
    return [k for k in coarse if k <= cap] or [cap]


def heldout_curve(
    X, y, cap, max_iter=300, holdout_frac=0.30, sweep_rows=900, max_cols=None, split_seed=0
):
    """Per-K in-sample and held-out arbor reconstruction R² on one positive arbor.

    Paper: App. C.5: at most 900 rows (sweep_rows), split 70/30 stratified by class; NMF fit on
    the 70% and scored by reconstruction R^2 on the held-out 30%.

    Returns (rows, meta). Each row: {K, heldout_r2, insample_r2, heldout_rel_err}.
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    rng = np.random.default_rng(split_seed)
    sub_cols = None
    # Not in the paper: optional random column subsample (max_cols; None in the pipeline)
    if max_cols and X.shape[1] > max_cols:
        cols = np.sort(rng.choice(X.shape[1], max_cols, replace=False))
        X, sub_cols = X[:, cols], int(max_cols)
    # App. C.5: at most 900 rows, drawn stratified by class
    if X.shape[0] > sweep_rows:
        keep, _ = stratified_split(y, 1.0 - sweep_rows / X.shape[0], split_seed)
        X, y = X[keep], y[keep]

    # App. C.5: 70% fit / 30% held-out, stratified by class
    fit, ho = stratified_split(y, holdout_frac, split_seed)
    if len(ho) < 4 or len(fit) < 4:
        return [], {
            "sub_cols": sub_cols,
            "n_fit": len(fit),
            "n_ho": len(ho),
            "skipped": "too few rows to split",
        }
    Xf, Xh = X[fit], X[ho]
    ss_h = float(((Xh - Xh.mean()) ** 2).sum())
    ss_f = float(((Xf - Xf.mean()) ** 2).sum())
    rows = []
    # Sweep K = 1..k_cap (rank also kept below min(Xf.shape), a guard not in the paper)
    for K in _k_grid(min(cap, min(Xf.shape) - 1), X.shape[1]):
        if K < 1:
            continue
        # Fit H_conn on the fit split; held-out loadings are solved with H_conn fixed, and
        # R^2 = 1 - ||X - W H^T||_F^2 / ||X - mean(X)||_F^2 (one grand mean)
        m = _mb_nmf(Xf, K, max_iter)
        Wf = m.fit_transform(Xf)
        Wh = m.transform(Xh)
        res_h = float(((Xh - Wh @ m.components_) ** 2).sum())
        res_f = float(((Xf - Wf @ m.components_) ** 2).sum())
        rows.append(
            {
                "K": int(K),
                "heldout_r2": 1.0 - res_h / ss_h if ss_h > 0 else float("nan"),
                "insample_r2": 1.0 - res_f / ss_f if ss_f > 0 else float("nan"),
                "heldout_rel_err": float(np.sqrt(res_h) / (np.linalg.norm(Xh) + 1e-12)),
            }
        )
    return rows, {
        "sub_cols": sub_cols,
        "n_fit": int(len(fit)),
        "n_ho": int(len(ho)),
        "n_cols": int(X.shape[1]),
    }


def pool_curves(curves):
    """Average several nodes' curves at each K they share.

    Paper: App. C.5: the curves of up to two nodes per layer are pooled (the rank_check stage
    passes at most two nodes per layer).
    """
    if not curves:
        return []
    common = sorted(set.intersection(*[{r["K"] for r in c} for c in curves]))
    out = []
    for K in common:
        vals = [[r for r in c if r["K"] == K][0] for c in curves]
        out.append(
            {
                "K": K,
                "heldout_r2": float(np.mean([v["heldout_r2"] for v in vals])),
                "insample_r2": float(np.mean([v["insample_r2"] for v in vals])),
                "n_nodes": len(vals),
            }
        )
    return out


def pick_K(curve, plateau_eps=0.01, r2_targets=(0.90, 0.95)):
    """Smallest K within ``plateau_eps`` of the best held-out R², plus alternatives.

    Paper: App. C.5: K*(l) is the smallest rank whose held-out R^2 is within 0.01 of the
    layer's best. selected_at_sweep_cap / still_rising flag the layers whose curve had not
    plateaued by the ceiling (App. C.5: they take K* = k_cap). K_argmax and the K_at_r2_*
    targets are diagnostics not used in the paper.
    """
    if not curve:
        return {"K": None, "reason": "empty curve"}
    r2 = np.array([r["heldout_r2"] for r in curve], float)
    Ks = np.array([r["K"] for r in curve], int)
    best = float(np.nanmax(r2))
    within = Ks[r2 >= best - plateau_eps]
    out = {
        "K": int(within.min()),
        "best_heldout_r2": best,
        "K_argmax": int(Ks[int(np.nanargmax(r2))]),
        "selected_at_sweep_cap": bool(int(within.min()) == int(Ks.max())),
        "still_rising": bool(len(r2) >= 2 and (r2[-1] - r2[-2]) > plateau_eps),
    }
    for t in r2_targets:
        hit = Ks[r2 >= t]
        out[f"K_at_r2_{int(t * 100)}"] = int(hit.min()) if len(hit) else None
    return out


def build_profile(k_sel, n_classes, layer_ids, last_extra=4, b_second_last=2, cap_hit=()):
    """Assemble (k_max, n_branches) from per-layer K*, applying the 3 constraints.

    Paper: App. C.5, the three structural constraints that turn K*(l) into the profile of
    Table 1. last_extra is 4 (2 for the two binary models). b_second_last is 3 in the CIFAR-10
    profile of Table 1 and 2 otherwise (the default, which the rank_check stage uses).
    """
    k_sel = [int(k) if k else 1 for k in k_sel]
    k_max = list(k_sel)
    notes = []
    L = len(layer_ids) - 1
    # Constraint 1: output rank floored at n_classes + last_extra
    floor = int(n_classes + last_extra)
    output_floor_applied = k_max[L] < floor
    if output_floor_applied:
        notes.append(f"output k_max {k_max[L]} -> {floor} (n_classes {n_classes} + {last_extra})")
        k_max[L] = floor
    else:
        notes.append(f"output k_max {k_max[L]} from criterion (>= floor {floor})")
    # Constraint 2: B_L = k_max^L (every output factor traced); all other entries 1 ...
    n_branches = [1] * len(layer_ids)
    n_branches[L] = k_max[L]
    notes.append(f"n_branches[out] = k_max[out] = {k_max[L]} (every output factor traced)")
    # ... except constraint 3: B_{L-1} >= 2 (every circuit branches once one layer back)
    if L - 1 >= 0:
        n_branches[L - 1] = max(2, int(b_second_last))
        notes.append(f"n_branches[out-1] = {n_branches[L - 1]} (every circuit splits)")
    return {
        "k_max": k_max,
        "n_branches": n_branches,
        "k_from_criterion": k_sel,
        "notes": notes,
        "output_floor_applied": bool(output_floor_applied),
        "k_cap_hit": list(cap_hit),
    }


def select_ranks(
    arbors_by_layer,
    labels,
    k_cap,
    *,
    n_classes,
    last_extra=4,
    b_second_last=2,
    max_iter=300,
    holdout_frac=0.30,
    sweep_rows=900,
    max_cols=None,
    plateau_eps=0.01,
    split_seed=0,
):
    """Full held-out rank selection over all layers.

    Paper: App. C.5 (Selecting the Rank Bounds). The caller passes each setup's
    analysis["k_cap"] (src/pipeline/setups/).

    Parameters
    ----------
    arbors_by_layer : {layer_idx: [positive arbor (N, features), ...]}  (1+ nodes/layer)
    labels          : (N,) class labels aligned to the arbor rows
    k_cap           : sweep ceiling
    n_classes       : for the output-rank floor

    Returns a dict with per-layer sweep + selection, and the assembled ``profile``.
    """
    labels = np.asarray(labels)
    layer_ids = sorted(arbors_by_layer)
    sweep, k_sel, cap_hit = {}, [], []
    for li in layer_ids:
        curves = []
        for X in arbors_by_layer[li]:
            # Not in the paper: drop all-zero rows (stimuli zeroed by the tau gate) first
            keep = np.where(np.abs(X).sum(1) > 0)[0]
            if len(keep) < 8:
                continue
            c, _ = heldout_curve(
                X[keep],
                labels[keep],
                k_cap,
                max_iter,
                holdout_frac,
                sweep_rows,
                max_cols,
                split_seed,
            )
            if c:
                curves.append(c)
        pooled = pool_curves(curves)
        sel = pick_K(pooled, plateau_eps)
        sweep[li] = {"curve": pooled, "selection": sel, "n_nodes": len(curves)}
        k_sel.append(sel.get("K"))
        if sel.get("selected_at_sweep_cap") or sel.get("still_rising"):
            cap_hit.append(li)
    profile = build_profile(k_sel, n_classes, layer_ids, last_extra, b_second_last, cap_hit)
    return {"sweep": sweep, "profile": profile, "layer_ids": layer_ids}
