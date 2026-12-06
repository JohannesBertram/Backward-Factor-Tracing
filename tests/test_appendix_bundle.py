"""Tests for figstats.imagenet_class_mix and scripts/build_appendix_bundle.py.

Expected values come from the definitions of the class mix computed independently: the profiles
from figexport.class_profile (the reference for a factor's class profile), the pairing null by
enumerating pairings with itertools and scoring each by relabeling every stimulus with its pair
and taking class_profile again (the true pairing reproduces the mean over the category's
stimuli), and planted loadings whose purity, split and n_ge follow by hand.
"""

import itertools
import json
import os
import subprocess
import sys
from math import prod
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.export import figdata
from src.export.figexport import class_profile
from src.export.figstats import _pairing_purity, _pairings, imagenet_class_mix, lam_weighted

REPO = Path(__file__).resolve().parents[1]
SCALAR_KEYS = (
    "purity_coarse",
    "purity_fine",
    "split_weighted",
    "n_pairings",
    "n_ge",
    "p_pairing",
    "null_mean",
    "null_max",
    "chance_coarse",
    "chance_fine",
)
ARRAY_KEYS = (
    "fine_ids",
    "fine_profile",
    "coarse_profile",
    "category",
    "split",
    "lam_share",
    "null_quantiles",
)


# ------------------------------------------------------------------- data


def _population(F=8, K=5, seed=0, fine_ids=None, cat_ids=None):
    """Random root loadings over F fine classes in F/2 categories, unequal counts per class.

    Fine class j (id fine_ids[j]) belongs to category j // 2 (id cat_ids[j // 2]).
    """
    rng = np.random.default_rng(seed)
    fine_ids = np.arange(F) * 7 + 100 if fine_ids is None else np.asarray(fine_ids)
    cat_ids = np.arange(F // 2) * 3 - 5 if cat_ids is None else np.asarray(cat_ids)
    counts = rng.integers(4, 15, size=F)
    j = np.repeat(np.arange(F), counts)
    rng.shuffle(j)
    W = rng.gamma(0.6, size=(len(j), K)) * rng.random((1, F))[:, j].T
    lam = rng.random(K) + 0.1
    return W, lam, fine_ids[j], cat_ids[j // 2]


def _node(W):
    return SimpleNamespace(img_factors=np.asarray(W, float), neg_img_factors=None)


def _all_pairings(F):
    """Every split of range(F) into unordered pairs, as a set of frozensets (brute force)."""
    out = set()
    for perm in itertools.permutations(range(F)):
        out.add(frozenset(frozenset(perm[i : i + 2]) for i in range(0, F, 2)))
    return out


def _brute_null(W, lam, fine):
    """Purity of every pairing: relabel each stimulus with its pair, class_profile, lambda mean.

    Returns (purities, index of the true pairing is not known here) as a dict pairing -> purity.
    """
    ids = np.unique(fine)
    j = np.searchsorted(ids, fine)
    out = {}
    for pairing in _all_pairings(len(ids)):
        group = np.empty(len(ids), int)
        for g, pair in enumerate(sorted(pairing, key=min)):
            group[list(pair)] = g
        prof = class_profile(_node(W), group[j], range(len(pairing)))
        out[pairing] = lam_weighted(prof.max(1), np.asarray(lam, float))
    return out


def _true_pairing(fine, cat):
    ids = np.unique(fine)
    return frozenset(
        frozenset(int(v) for v in np.searchsorted(ids, np.unique(fine[cat == c])))
        for c in np.unique(cat)
    )


def _same(a, b, rtol=1e-9, atol=1e-12):
    """Every key of two class-mix results equal (numbers to float tolerance, ints exactly)."""
    assert a.keys() == b.keys()
    for k in a:
        if k in ("n_ge", "n_pairings", "category", "fine_ids"):
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        else:
            np.testing.assert_allclose(a[k], b[k], rtol=rtol, atol=atol, err_msg=k)


# ------------------------------------------------------------------- _pairings


@pytest.mark.parametrize("n", [2, 4, 6, 8, 10])
def test_pairings_count_is_double_factorial(n):
    """Must hold: n_pairings is (F - 1)!! (3 for F = 4); every pairing covers each class once."""
    P = np.asarray(_pairings(n))
    assert P.shape == (prod(range(n - 1, 0, -2)), n // 2, 2)
    for p in P:
        assert sorted(p.ravel().tolist()) == list(range(n))


@pytest.mark.parametrize("n", [4, 6, 8])
def test_pairings_are_all_distinct_pairings(n):
    """_pairings docstring: every split of 0..n-1 into unordered pairs, each exactly once."""
    P = np.asarray(_pairings(n))
    got = [frozenset(frozenset(map(int, pr)) for pr in p) for p in P]
    assert len(set(got)) == len(got)
    assert set(got) == _all_pairings(n)


def test_pairings_order_convention():
    """_pairings docstring: pairs ordered by first class, each pair holds its smaller class first."""
    P = np.asarray(_pairings(8))
    assert (P[..., 0] < P[..., 1]).all()
    assert (np.diff(P[..., 0], axis=1) > 0).all()


def test_pairing_purity_matches_relabeled_class_profile():
    """_pairing_purity: lambda-weighted coarse purity per pairing, a pair's mean the mean over its
    stimuli (the count-weighted mean of the two fine means)."""
    W, lam, fine, _ = _population(F=6, K=4, seed=3)
    ids = np.unique(fine)
    j = np.searchsorted(ids, fine)
    M = np.stack([W[j == f].mean(0) for f in range(6)], axis=1)
    counts = np.bincount(j).astype(float)
    w = lam / lam.sum()
    P = np.asarray(_pairings(6))
    got = _pairing_purity(M, counts, w, P)
    ref = _brute_null(W, lam, fine)
    want = [ref[frozenset(frozenset(map(int, pr)) for pr in p)] for p in P]
    np.testing.assert_allclose(got, want, rtol=1e-10)


# ------------------------------------------------------------------- profiles


def test_profiles_rows_sum_to_one_and_split_in_range():
    """Must hold: rows of fine_profile and coarse_profile sum to 1; split lies in [0, 0.5]."""
    for seed in range(4):
        R = imagenet_class_mix(*_population(F=8, K=6, seed=seed))
        np.testing.assert_allclose(R["fine_profile"].sum(1), 1, atol=1e-10)
        np.testing.assert_allclose(R["coarse_profile"].sum(1), 1, atol=1e-10)
        assert (R["split"] >= 0).all() and (R["split"] <= 0.5).all()


def test_coarse_profile_and_purity_match_reference():
    """Must hold: coarse_profile equals figexport.class_profile(W, cat) and purity_coarse equals
    lam_weighted(coarse_profile.max(1), lam)."""
    W, lam, fine, cat = _population(F=8, K=5, seed=1)
    R = imagenet_class_mix(W, lam, fine, cat)
    ref = class_profile(_node(W), cat, np.unique(cat))
    np.testing.assert_allclose(R["coarse_profile"], ref, atol=1e-10)
    assert R["purity_coarse"] == pytest.approx(lam_weighted(ref.max(1), lam), rel=1e-10)


def test_fine_profile_purity_fine_and_chances():
    """Returns: fine_ids sorted, fine_profile the class profile over fine ids, purity_fine its
    lambda-weighted max, lam_share = lam / sum, chance_coarse 1/C, chance_fine 1/F."""
    W, lam, fine, cat = _population(F=8, K=5, seed=2)
    R = imagenet_class_mix(W, lam, fine, cat)
    ids = np.unique(fine)
    np.testing.assert_array_equal(R["fine_ids"], ids)
    ref = class_profile(_node(W), fine, ids)
    np.testing.assert_allclose(R["fine_profile"], ref, atol=1e-10)
    np.testing.assert_allclose(R["lam_share"], lam / lam.sum(), rtol=1e-12)
    assert R["purity_fine"] == pytest.approx(lam_weighted(ref.max(1), lam), rel=1e-10)
    assert R["chance_coarse"] == pytest.approx(1 / 4)
    assert R["chance_fine"] == pytest.approx(1 / 8)


def test_category_split_and_split_weighted():
    """Returns: category is the largest coarse-profile entry (index among sorted category ids);
    split is the smaller of the two fine means of that category over their sum; split_weighted
    its lam_share-weighted mean."""
    W, lam, fine, cat = _population(F=8, K=6, seed=4)
    R = imagenet_class_mix(W, lam, fine, cat)
    cats = np.unique(cat)
    prof = class_profile(_node(W), cat, cats)
    np.testing.assert_array_equal(R["category"], prof.argmax(1))
    for k, c in enumerate(R["category"]):
        two = np.unique(fine[cat == cats[c]])
        m = np.array([W[fine == f, k].mean() for f in two])
        assert R["split"][k] == pytest.approx(m.min() / m.sum(), rel=1e-10)
    assert R["split_weighted"] == pytest.approx(
        float((R["split"] * lam).sum() / lam.sum()), rel=1e-10
    )


# ------------------------------------------------------------------- the pairing null


@pytest.mark.parametrize("F,seed", [(4, 0), (6, 1), (6, 2), (8, 3)])
def test_null_matches_brute_force(F, seed):
    """Returns: n_pairings, n_ge (pairings with purity >= the true one, itself included),
    p_pairing = n_ge / n_pairings, null_mean, null_max and null_quantiles over all pairings."""
    W, lam, fine, cat = _population(F=F, K=4, seed=seed)
    R = imagenet_class_mix(W, lam, fine, cat)
    ref = _brute_null(W, lam, fine)
    vals = np.array(list(ref.values()))
    true = ref[_true_pairing(fine, cat)]
    assert true == pytest.approx(R["purity_coarse"], rel=1e-10)
    assert R["n_pairings"] == len(ref)
    assert R["n_ge"] == int((vals >= true - 1e-12).sum())
    assert R["p_pairing"] == pytest.approx(R["n_ge"] / len(ref))
    assert R["null_mean"] == pytest.approx(vals.mean(), rel=1e-10)
    assert R["null_max"] == pytest.approx(vals.max(), rel=1e-10)
    np.testing.assert_allclose(
        R["null_quantiles"], np.quantile(vals, [0.5, 0.95, 0.99, 0.999]), rtol=1e-10
    )


def test_n_pairings_three_for_four_classes_and_p_bounds():
    """Must hold: n_pairings is 3 for F = 4; 1 / n_pairings <= p_pairing <= 1."""
    for F in (4, 6, 8):
        for seed in range(5):
            R = imagenet_class_mix(*_population(F=F, K=3, seed=seed))
            if F == 4:
                assert R["n_pairings"] == 3
            assert 1 / R["n_pairings"] <= R["p_pairing"] <= 1
            assert 1 <= R["n_ge"] <= R["n_pairings"]


def test_chunk_size_changes_nothing():
    """Docstring: chunk is the number of pairings scored at once, memory only."""
    pop = _population(F=8, K=5, seed=5)
    base = imagenet_class_mix(*pop)
    for chunk in (1, 7, 104, 105, 10_000):
        _same(imagenet_class_mix(*pop, chunk=chunk), base, rtol=0, atol=0)


# ------------------------------------------------------------------- invariances


def test_reordering_stimuli_changes_nothing():
    """Must hold: reordering the stimuli (rows of W with fine and cat) changes nothing."""
    W, lam, fine, cat = _population(F=8, K=5, seed=6)
    base = imagenet_class_mix(W, lam, fine, cat)
    o = np.random.default_rng(1).permutation(len(W))
    _same(imagenet_class_mix(W[o], lam, fine[o], cat[o]), base)


def test_relabeling_changes_only_column_order():
    """Must hold: renaming the categories or the fine ids (one-to-one) changes no number except
    the order of columns; purity_*, split, n_ge and p_pairing are unchanged."""
    W, lam, fine, cat = _population(F=8, K=5, seed=7)
    base = imagenet_class_mix(W, lam, fine, cat)
    rng = np.random.default_rng(2)
    old_f, old_c = np.unique(fine), np.unique(cat)
    new_f = rng.permutation(1000)[: len(old_f)] - 300  # arbitrary, order scrambled
    new_c = rng.permutation(50)[: len(old_c)] * -2
    f2 = new_f[np.searchsorted(old_f, fine)]
    c2 = new_c[np.searchsorted(old_c, cat)]
    R = imagenet_class_mix(W, lam, f2, c2)

    np.testing.assert_array_equal(R["fine_ids"], np.sort(new_f))
    col_f = np.searchsorted(np.sort(new_f), new_f)  # old column j -> new column col_f[j]
    col_c = np.searchsorted(np.sort(new_c), new_c)
    np.testing.assert_allclose(R["fine_profile"][:, col_f], base["fine_profile"], atol=1e-12)
    np.testing.assert_allclose(R["coarse_profile"][:, col_c], base["coarse_profile"], atol=1e-12)
    np.testing.assert_array_equal(R["category"], col_c[base["category"]])
    for k in ("purity_coarse", "purity_fine", "split_weighted", "null_mean", "null_max"):
        assert R[k] == pytest.approx(base[k], rel=1e-10), k
    np.testing.assert_allclose(R["split"], base["split"], rtol=1e-10)
    np.testing.assert_allclose(R["null_quantiles"], base["null_quantiles"], rtol=1e-10)
    assert R["n_ge"] == base["n_ge"]
    assert R["p_pairing"] == base["p_pairing"]
    assert R["n_pairings"] == base["n_pairings"]


def test_relabeling_only_categories():
    """Must hold: renaming only the categories leaves purity, split, n_ge and p_pairing."""
    W, lam, fine, cat = _population(F=6, K=4, seed=8)
    base = imagenet_class_mix(W, lam, fine, cat)
    old_c = np.unique(cat)
    new_c = np.array([40, -1, 7])
    R = imagenet_class_mix(W, lam, fine, new_c[np.searchsorted(old_c, cat)])
    col_c = np.searchsorted(np.sort(new_c), new_c)
    np.testing.assert_allclose(R["coarse_profile"][:, col_c], base["coarse_profile"], atol=1e-12)
    np.testing.assert_allclose(R["fine_profile"], base["fine_profile"], atol=1e-12)
    np.testing.assert_allclose(R["split"], base["split"], rtol=1e-10)
    assert R["purity_coarse"] == pytest.approx(base["purity_coarse"], rel=1e-10)
    assert (R["n_ge"], R["p_pairing"]) == (base["n_ge"], base["p_pairing"])


def test_scaling_lam_changes_nothing():
    """Must hold: multiplying lam by a positive constant changes nothing."""
    W, lam, fine, cat = _population(F=8, K=5, seed=9)
    base = imagenet_class_mix(W, lam, fine, cat)
    for c in (1e-3, 3.7, 250.0):
        _same(imagenet_class_mix(W, lam * c, fine, cat), base)


def test_scaling_one_column_of_W_changes_nothing():
    """Must hold: multiplying one column of W by a positive constant changes nothing (each
    factor's profile is normalized)."""
    W, lam, fine, cat = _population(F=8, K=5, seed=10)
    base = imagenet_class_mix(W, lam, fine, cat)
    for k, c in ((0, 1e-3), (2, 17.0), (4, 0.25)):
        W2 = W.copy()
        W2[:, k] *= c
        _same(imagenet_class_mix(W2, lam, fine, cat), base, rtol=1e-8)


# ------------------------------------------------------------------- planted structure


def _planted(F, K, rule, seed=0, equal_counts=False):
    """Loadings that are positive only where rule(factor, fine column) is true."""
    rng = np.random.default_rng(seed)
    counts = np.full(F, 6) if equal_counts else rng.integers(3, 9, size=F)
    j = np.repeat(np.arange(F), counts)
    fine = 50 + 3 * j
    cat = 9 - j // 2
    mask = np.array([[rule(k, f) for k in range(K)] for f in j], float)
    lam = rng.random(K) + 0.2
    return j, mask, lam, fine, cat


def _single_fine(F, equal_counts):
    """Every factor loads on one fine class only (random positive loadings there)."""
    K = F + 2
    j, mask, lam, fine, cat = _planted(
        F, K, lambda k, f: f == (5 * k) % F, equal_counts=equal_counts
    )
    W = mask * np.random.default_rng(1).gamma(1.0, size=mask.shape)
    return j, W, lam, fine, cat


@pytest.mark.parametrize("F", [4, 6, 8])
def test_single_fine_class_factors_equal_counts_give_p_one(F):
    """Must hold: if every factor loads on one fine class only, split is 0; with equal stimulus counts per fine class the ties are exact and p_pairing is 1."""
    _, W, lam, fine, cat = _single_fine(F, equal_counts=True)
    R = imagenet_class_mix(W, lam, fine, cat)
    np.testing.assert_allclose(R["split"], 0, atol=1e-12)
    assert R["purity_coarse"] == pytest.approx(1)
    assert R["purity_fine"] == pytest.approx(1)
    assert R["null_mean"] == pytest.approx(1) and R["null_max"] == pytest.approx(1)
    np.testing.assert_allclose(R["null_quantiles"], 1)
    assert R["n_ge"] == R["n_pairings"]
    assert R["p_pairing"] == 1


@pytest.mark.parametrize("F", [4, 6, 8])
def test_single_fine_class_factors_unequal_counts_purity_one_up_to_rounding(F):
    """Must hold: if every factor loads on one fine class only, split is 0 and every pairing gives purity 1 up to float rounding; with unequal counts the
    ties may break (about 1e-12), so n_ge is not pinned beyond 1 <= n_ge <= n_pairings."""
    j, W, lam, fine, cat = _single_fine(F, equal_counts=False)
    assert len(set(np.bincount(j).tolist())) > 1, "the counts must be unequal"
    R = imagenet_class_mix(W, lam, fine, cat)
    np.testing.assert_allclose(R["split"], 0, atol=1e-12)
    assert R["purity_coarse"] == pytest.approx(1, abs=1e-9)
    assert R["purity_fine"] == pytest.approx(1, abs=1e-9)
    assert R["null_mean"] == pytest.approx(1, abs=1e-9)
    assert R["null_max"] == pytest.approx(1, abs=1e-9)
    np.testing.assert_allclose(R["null_quantiles"], 1, atol=1e-9)
    # every pairing's purity, from its definition (relabel by pair, class_profile)
    vals = np.array(list(_brute_null(W, lam, fine).values()))
    np.testing.assert_allclose(vals, 1, atol=1e-9)
    # and from the scorer the null uses (its docstring: purity per pairing)
    M = np.stack([W[j == f].mean(0) for f in range(F)], axis=1)
    scored = _pairing_purity(M, np.bincount(j).astype(float), lam / lam.sum(), _pairings(F))
    np.testing.assert_allclose(scored, 1, atol=1e-9)
    assert 1 <= R["n_ge"] <= R["n_pairings"]


@pytest.mark.parametrize("F", [4, 6, 8])
def test_category_balanced_factors_single_out_true_pairing(F):
    """Must hold: if each factor loads equally on the two fine classes of one category and on
    nothing else, split is 0.5, purity_coarse is 1 and the true pairing is the only one with
    purity 1 (n_ge = 1)."""
    K = F // 2 + 1
    j, mask, lam, fine, cat = _planted(F, K, lambda k, f: f // 2 == k % (F // 2), seed=F)
    W = mask * 2.5  # equal mean loading on both fine classes, despite unequal counts
    R = imagenet_class_mix(W, lam, fine, cat)
    np.testing.assert_allclose(R["split"], 0.5, rtol=1e-12)
    assert R["split_weighted"] == pytest.approx(0.5)
    assert R["purity_coarse"] == pytest.approx(1)
    assert R["purity_fine"] == pytest.approx(0.5)
    assert R["n_ge"] == 1
    assert R["p_pairing"] == pytest.approx(1 / R["n_pairings"])
    assert R["null_max"] == pytest.approx(1)


@pytest.mark.slow
def test_sixteen_fine_classes():
    """Must hold: n_pairings is 2,027,025 for F = 16; with category-balanced factors only the
    true pairing reaches purity 1 (n_ge = 1), so p_pairing = 1 / n_pairings."""
    F = 16
    j, mask, lam, fine, cat = _planted(F, F // 2, lambda k, f: f // 2 == k, seed=16)
    R = imagenet_class_mix(mask, lam, fine, cat)
    assert R["n_pairings"] == 2_027_025
    assert R["n_ge"] == 1
    assert R["p_pairing"] == pytest.approx(1 / 2_027_025)
    assert R["purity_coarse"] == pytest.approx(1)
    assert R["null_mean"] < 1


# ------------------------------------------------------------------- input checks


def test_raises_category_with_three_fine_classes():
    """Must hold: raises if a category does not hold exactly two fine classes (here 3 and 1)."""
    W, lam, fine, cat = _population(F=8, K=3, seed=11)
    j = np.searchsorted(np.unique(fine), fine)
    cat = np.where(j == 2, cat[j == 0][0], cat)  # fine column 2 joins category 0
    with pytest.raises(ValueError):
        imagenet_class_mix(W, lam, fine, cat)


def test_raises_category_with_one_fine_class():
    """Must hold: raises if a category does not hold exactly two fine classes (here 1 each)."""
    W, lam, fine, _ = _population(F=4, K=3, seed=12)
    with pytest.raises(ValueError):
        imagenet_class_mix(W, lam, fine, fine.copy())


def test_raises_fine_class_in_two_categories_counts_off():
    """Must hold: raises if a fine class appears in two categories (here fine 0 split between
    categories A and B, so B holds three fine classes)."""
    W, lam, fine, cat = _population(F=4, K=3, seed=13)
    j = np.searchsorted(np.unique(fine), fine)
    cat = cat.copy()
    first0 = np.flatnonzero(j == 0)[:2]
    cat[first0] = cat[j == 2][0]
    with pytest.raises(ValueError):
        imagenet_class_mix(W, lam, fine, cat)


def test_raises_fine_class_in_two_categories_each_two():
    """Must hold: raises if a fine class appears in two categories, also when every category
    still holds exactly two fine classes: fine 0 and 1 in A, 1 and 2 in B, 3 and 0 in C."""
    rng = np.random.default_rng(14)
    # (fine column, category) per group of stimuli
    groups = [(0, 0), (1, 0), (1, 1), (2, 1), (3, 2), (0, 2)]
    fine = np.concatenate([np.full(5, f) for f, _ in groups])
    cat = np.concatenate([np.full(5, c) for _, c in groups])
    W = rng.random((len(fine), 3))
    # passes only through numpy's unrelated broadcast ValueError ("operands could not be
    # broadcast"), not the overlap check, which misses this case (see the function's Notes)
    with pytest.raises(ValueError):
        imagenet_class_mix(W, np.ones(3), fine, cat)


# ------------------------------------------------------------------- the bundle builder


def _flat(name, root):
    """Every leaf of a bundle as {key: value}, read straight from the npz and json."""
    p = Path(root) / name
    with np.load(p.with_suffix(".npz")) as z:
        out = {k: z[k] for k in z.files}
    out.update(json.loads(p.with_suffix(".json").read_text()))
    return out


def _equal(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    return a == b


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Run the builder twice, each into its own BFT_OUTPUT_DIR, so the tracked bundles stay."""
    roots = []
    for i in range(2):
        out = tmp_path_factory.mktemp(f"build{i}")
        env = {**os.environ, "BFT_OUTPUT_DIR": str(out)}
        subprocess.run(
            [sys.executable, str(REPO / "scripts" / "build_appendix_bundle.py")],
            cwd=REPO,
            env=env,
            check=True,
            capture_output=True,
        )
        roots.append(out / "figdata")
    return roots


@pytest.mark.slow
def test_builder_is_deterministic(built):
    """Must hold (builder): a second run writes identical appendix and appendix_stats bundles."""
    for name in ("appendix", "appendix_stats"):
        a, b = _flat(name, built[0]), _flat(name, built[1])
        assert a.keys() == b.keys(), name
        changed = sorted(k for k in a if not _equal(a[k], b[k]))
        assert not changed, (name, changed)


@pytest.mark.slow
def test_builder_imagenet_traced_section(built):
    """Builder: imagenet_traced holds fine (544,) int, cat (544,) int, root_W (544, 16),
    lam (16,), fine_ids (16,) int, fine_names 16 str, category_names 8 str, read from
    imagenet_traced.json without change (floats as the bundle's float32)."""
    T = figdata.load("appendix", root=built[0])["imagenet_traced"]
    src = json.loads((REPO / "logs/results/appendix/imagenet_traced.json").read_text())
    shapes = {"fine": (544,), "cat": (544,), "root_W": (544, 16), "lam": (16,), "fine_ids": (16,)}
    for k, shape in shapes.items():
        assert np.shape(T[k]) == shape, k
    for k in ("fine", "cat", "fine_ids"):
        assert np.asarray(T[k]).dtype.kind in "iu", k
        np.testing.assert_array_equal(T[k], np.asarray(src[k]), err_msg=k)
    for k in ("root_W", "lam"):
        np.testing.assert_array_equal(T[k], np.asarray(src[k]).astype(np.float32), err_msg=k)
    assert T["fine_names"] == src["fine_names"] and len(T["fine_names"]) == 16
    assert T["category_names"] == src["category_names"] and len(T["category_names"]) == 8
    assert all(isinstance(s, str) for s in T["fine_names"] + T["category_names"])


@pytest.mark.slow
def test_builder_class_mix(built):
    """Builder: appendix_stats.class_mix is imagenet_class_mix(root_W, lam, fine, cat)
    with every key its docstring returns; its purity_coarse equals depth.purity_weighted[0] of
    imagenet_cnn_stats (0.573)."""
    S = figdata.load("appendix_stats", root=built[0])
    assert set(S) == {"class_mix"}
    C = S["class_mix"]
    assert set(C) == set(SCALAR_KEYS + ARRAY_KEYS)
    T = figdata.load("appendix", root=built[0])["imagenet_traced"]
    W = np.asarray(T["root_W"], float)
    ref = class_profile(_node(W), T["cat"], np.unique(T["cat"]))
    np.testing.assert_allclose(C["coarse_profile"], ref, atol=1e-5)
    np.testing.assert_array_equal(C["fine_ids"], np.unique(T["fine"]))
    np.testing.assert_array_equal(C["fine_ids"], T["fine_ids"])
    assert C["purity_coarse"] == pytest.approx(lam_weighted(ref.max(1), T["lam"]), abs=1e-5)
    assert C["n_pairings"] == 2_027_025
    assert C["p_pairing"] == pytest.approx(C["n_ge"] / C["n_pairings"])
    assert 1 / C["n_pairings"] <= C["p_pairing"] <= 1
    assert C["chance_coarse"] == pytest.approx(1 / 8)
    assert C["chance_fine"] == pytest.approx(1 / 16)
    paper = figdata.load("imagenet_cnn_stats")["depth"]["purity_weighted"][0]
    assert C["purity_coarse"] == pytest.approx(float(paper), abs=1e-4)
    assert round(C["purity_coarse"], 3) == 0.573


@pytest.mark.slow
def test_committed_bundles_match_a_fresh_build(built):
    """The committed appendix and appendix_stats bundles are what the builder writes (follows
    from the builder having no randomness and nothing re-run): every key of the committed
    bundles keeps its value exactly."""
    for name in ("appendix", "appendix_stats"):
        a, b = _flat(name, built[0]), _flat(name, REPO / "figures" / "figdata")
        assert a.keys() == b.keys(), name
        changed = sorted(k for k in a if not _equal(a[k], b[k]))
        assert not changed, (name, changed)
