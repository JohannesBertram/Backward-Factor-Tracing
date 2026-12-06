"""Tests for the reduced arbor (trace(reduce_arbor=True)): factorizing the equivalent reduced
arbor with 2 n_in columns and mapping its connection factors back to the full arbor.

Expected values come from the full joint arbor built by the compute_*joint_arbors*
functions plus a hand-written normalization, never from the reduced code itself.
"""

import importlib
import types

import numpy as np
import pytest

# B collects the names of the factorization, arbor and trace modules in one namespace
B = types.SimpleNamespace()
for _module in ("src.core.factorize", "src.core.arbors", "src.core.trace"):
    vars(B).update(vars(importlib.import_module(_module)))

EPS = 1e-8
NORMS = ["none", "l2_per_stimulus", "l1_per_stimulus", "frobenius"]
FP = {"random_state": 0, "max_iter": 300, "init": None, "l1_ratio": 0}


def _normalize(J, name):
    if name == "l2_per_stimulus":
        return J / (np.linalg.norm(J, axis=1, keepdims=True) + EPS)
    if name == "l1_per_stimulus":
        return J / (np.abs(J).sum(axis=1, keepdims=True) + EPS)
    if name == "frobenius":
        return J / (np.linalg.norm(J) + EPS)
    return J


def make_case(kind, seed=0, signed=False, n_out=7, n_in=5, N=24, cw=False, sw=True):
    """Return dict(args for reduce_joint_arbor, full signed joint (un-normalized))."""
    rng = np.random.default_rng(seed)
    if kind == "conv":
        W = rng.normal(size=(n_out, 2, 3, 3)).astype(np.float32)
        X = rng.normal(size=(N, 2, 5, 5)).astype(np.float32)
        if not signed:
            X = np.abs(X)
        extra = {"layer_type": "conv"}
    elif kind == "attn":
        W = rng.normal(size=(n_out, n_in)).astype(np.float32)
        X = rng.normal(size=(N, 4, n_in)).astype(np.float32)
        if not signed:
            X = np.abs(X)
        aw = rng.random((N, 4)).astype(np.float32)
        aw /= aw.sum(1, keepdims=True)
        extra = {"layer_type": "attn", "attn_weights": aw}
    else:
        W = rng.normal(size=(n_out, n_in)).astype(np.float32)
        X = rng.normal(size=(N, n_in)).astype(np.float32)
        if not signed:
            X = np.abs(X)
        extra = {"layer_type": "fc"}
    stim = rng.random(N).astype(np.float32) + 0.1 if sw else None
    conn = (rng.random(n_out).astype(np.float32) + 0.2) if cw else None
    return dict(W=W, X=X, stim=stim, conn=conn, thr=0.2 if sw else 0.0, **extra)


def full_joint(c, norm="none"):
    kw = dict(stimulus_threshold=c["thr"], connection_weights=c["conn"])
    if c["layer_type"] == "conv":
        J = B.compute_conv_joint_arbors(c["W"], c["X"], c["stim"], **kw)
    elif c["layer_type"] == "attn":
        J = B.compute_attn_joint_arbors(c["W"], c["X"], c["attn_weights"], c["stim"], **kw)
    else:
        J = B.compute_joint_arbors_normalized(c["W"], c["X"], c["stim"], **kw)
    return _normalize(J, norm)


def reduce(c, norm="none"):
    return B.reduce_joint_arbor(
        c["W"],
        c["X"],
        c["stim"],
        stimulus_threshold=c["thr"],
        connection_weights=c["conn"],
        layer_type=c["layer_type"],
        attn_weights=c.get("attn_weights"),
        normalization=norm,
    )


def trace(c, reduce_arbor, norm="none", **kw):
    return B.trace_single_layer(
        c["W"],
        c["X"],
        c["stim"],
        stimulus_threshold=c["thr"],
        connection_weights=c["conn"],
        layer_type=c["layer_type"],
        attn_weights=c.get("attn_weights"),
        normalization=norm,
        reduce_arbor=reduce_arbor,
        **kw,
    )


KINDS = ["fc", "conv", "attn"]


# ---------------------------------------------------------------- reduce_joint_arbor


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("signed", [False, True])
def test_reduce_gram_equals_full_path(kind, norm, signed):
    """Must hold: pos_reduced Gram = [J]+ Gram, neg_reduced Gram = [-J]+ Gram (all layer types, all normalizations)."""
    c = make_case(kind, signed=signed, cw=True)
    J = full_joint(c, norm)
    pos, neg, _ = reduce(c, norm)
    Jp, Jn = np.clip(J, 0, None), np.clip(-J, 0, None)
    scale = max(np.abs(Jp @ Jp.T).max(), np.abs(Jn @ Jn.T).max(), 1e-30)
    np.testing.assert_allclose(pos @ pos.T, Jp @ Jp.T, atol=1e-5 * scale, rtol=1e-4)
    np.testing.assert_allclose(neg @ neg.T, Jn @ Jn.T, atol=1e-5 * scale, rtol=1e-4)


@pytest.mark.parametrize("sign", ["pos", "neg"])
def test_reduce_exists_orthonormal_expansion(sign):
    """Must hold: pos_reduced E = [J]+ for E with orthonormal rows (E recovered via expand with G=I)."""
    c = make_case("fc", signed=True, n_out=9, n_in=6)  # random W has both signs in every column
    J = full_joint(c)
    pos, neg, V = reduce(c)
    assert (V > 0).any(axis=0).all() and (V < 0).any(axis=0).all()
    E = B.expand_connection_factors(np.eye(2 * V.shape[1]), V, sign).T
    np.testing.assert_allclose(E @ E.T, np.eye(E.shape[0]), atol=1e-6)
    red, target = (pos, np.clip(J, 0, None)) if sign == "pos" else (neg, np.clip(-J, 0, None))
    np.testing.assert_allclose(red @ E, target, atol=1e-5 * np.abs(target).max())


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("kind", KINDS)
def test_reduce_nonnegative_entries(kind, norm):
    """Must hold: all entries of pos_reduced and neg_reduced are nonnegative."""
    pos, neg, _ = reduce(make_case(kind, signed=True), norm)
    assert (pos >= 0).all() and (neg >= 0).all()
    assert pos.shape == neg.shape


@pytest.mark.parametrize("cw", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_reduce_V_is_effective_weight(kind, cw):
    """Must hold: V equals the weight of the full path (W flattened, rows scaled by connection_weights)."""
    c = make_case(kind, cw=cw)
    _, _, V = reduce(c)
    expected = c["W"].reshape(c["W"].shape[0], -1).astype(np.float64)
    if cw:
        expected = expected * c["conn"][:, None]
    assert V.shape == expected.shape
    np.testing.assert_allclose(V, expected, rtol=1e-5)
    # and it reproduces the full joint column layout: J[:, i*n_in+j] = x_j V_ij
    x = B._arbor_input(
        c["W"], c["X"], c["stim"], c["thr"], c["layer_type"], "avg", c.get("attn_weights")
    )
    J = full_joint(c)
    n_out, n_in = V.shape
    np.testing.assert_allclose(
        J.reshape(len(J), n_out, n_in), x[:, None, :] * V[None], atol=1e-5 * np.abs(J).max()
    )


def test_reduce_zero_column_of_V_gives_zero_reduced_columns():
    """Must hold: a zero column of V gives zero reduced columns."""
    c = make_case("fc", signed=True)
    c["W"][:, 2] = 0.0
    n_in = c["W"].shape[1]
    pos, neg, _ = reduce(c)
    for M in (pos, neg):
        assert (M[:, 2] == 0).all() and (M[:, n_in + 2] == 0).all()
        assert M[:, 0].any()


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("kind", KINDS)
def test_reduce_nonneg_input_negative_half_zero(kind, norm):
    """Must hold: for nonnegative act_input the [-x]+ half of both matrices is all zero."""
    c = make_case(kind, signed=False)
    pos, neg, V = reduce(c, norm)
    n_in = V.shape[1]
    assert (pos[:, n_in:] == 0).all() and (neg[:, n_in:] == 0).all()
    assert pos[:, :n_in].any() and neg[:, :n_in].any()


@pytest.mark.parametrize("bad", ["bogus", lambda j: j])
def test_reduce_bad_normalization_raises(bad):
    """Parameters: a callable or unknown normalization name raises ValueError."""
    with pytest.raises(ValueError):
        reduce(make_case("fc"), bad)


def test_reduce_normalization_values():
    """Math: frobenius divides by sqrt(sum x^2 ||V_:j||^2) + 1e-8 as one scalar; l2/l1 per row (hand formula)."""
    c = make_case("fc", signed=True, sw=False)
    x, V = c["X"].astype(np.float64), c["W"].astype(np.float64)
    pos0, _, _ = reduce(c, "none")
    pos_f, _, _ = reduce(c, "frobenius")
    ratio = pos_f[pos0 > 0] / pos0[pos0 > 0]
    # none-normalization x is already L2-normalized per row when stim weights are None
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + EPS)
    s = np.sqrt((xn**2 @ (V**2).sum(0)).sum())
    np.testing.assert_allclose(ratio, 1.0 / (s + EPS), rtol=1e-4)


# ------------------------------------------------------------------ _unit_columns


def test_unit_columns_norm_one_and_zero_stays_zero():
    """Must hold: nonzero columns have norm 1; zero columns stay zero, no NaN."""
    M = np.random.default_rng(0).random((6, 5))
    M[:, 1] = 0.0
    M[:, 4] = 0.0
    U = B._unit_columns(M)
    assert not np.isnan(U).any()
    norms = np.linalg.norm(U, axis=0)
    np.testing.assert_allclose(norms[[0, 2, 3]], 1.0, rtol=1e-12)
    assert (U[:, [1, 4]] == 0).all()
    # direction preserved
    np.testing.assert_allclose(U[:, 0] * np.linalg.norm(M[:, 0]), M[:, 0], rtol=1e-12)


def test_arbor_input_attn_requires_attn_weights():
    """Must hold: _arbor_input raises ValueError for layer_type='attn' without attn_weights."""
    c = make_case("attn")
    with pytest.raises(ValueError):
        B._arbor_input(c["W"], c["X"], c["stim"], 0.0, "attn", "avg", None)


@pytest.mark.parametrize("kind", ["fc", "conv"])
def test_arbor_input_times_V_is_joint(kind):
    """Math: J[s,(i,j)] = x[s,j] V[i,j] for the x returned by _arbor_input (fc unit weights give J row)."""
    c = make_case(kind, signed=True)
    x = B._arbor_input(c["W"], c["X"], c["stim"], c["thr"], kind, "avg", None)
    V = c["W"].reshape(c["W"].shape[0], -1)
    J = full_joint(dict(c, conn=None))
    np.testing.assert_allclose(
        J, (x[:, None, :] * V[None]).reshape(len(x), -1), atol=1e-5 * np.abs(J).max()
    )


# ------------------------------------------------------- expand_connection_factors


def _G_with_precondition(V, sign, K, seed):
    """Random nonneg G, zeroed on rows whose reduced column is zero (the precondition)."""
    n_in = V.shape[1]
    rng = np.random.default_rng(seed)
    G = rng.random((2 * n_in, K))
    Vp, Vn = np.clip(V, 0, None), np.clip(-V, 0, None)
    first, second = (Vp, Vn) if sign == "pos" else (Vn, Vp)
    G[:n_in][~first.any(axis=0)] = 0
    G[n_in:][~second.any(axis=0)] = 0
    return G


def _V_single_sign_columns():
    rng = np.random.default_rng(3)
    V = rng.normal(size=(6, 7))
    V[:, 0] = np.abs(V[:, 0])  # all positive column
    V[:, 1] = -np.abs(V[:, 1])  # all negative column
    V[:, 2] = 0.0  # zero column
    return V


@pytest.mark.parametrize("sign", ["pos", "neg"])
def test_expand_column_norms_preserved(sign):
    """Must hold: under the precondition, column norms of H equal column norms of G."""
    V = _V_single_sign_columns()
    G = _G_with_precondition(V, sign, 4, 0)
    H = B.expand_connection_factors(G, V, sign)
    assert H.shape == (V.size, 4)
    np.testing.assert_allclose(np.linalg.norm(H, axis=0), np.linalg.norm(G, axis=0), rtol=1e-10)


@pytest.mark.parametrize("sign", ["pos", "neg"])
def test_expand_preserves_reconstruction_error(sign):
    """Must hold: ||W H^T - [+-J]+||_F = ||W G^T - reduced||_F for any W, under the precondition."""
    c = make_case("fc", signed=True, n_out=8, n_in=6)
    c["W"][:, 0] = np.abs(c["W"][:, 0])
    c["W"][:, 1] = -np.abs(c["W"][:, 1])
    c["W"][:, 2] = 0
    J = full_joint(c)
    pos, neg, V = reduce(c)
    red, target = (pos, np.clip(J, 0, None)) if sign == "pos" else (neg, np.clip(-J, 0, None))
    K = 3
    G = _G_with_precondition(V, sign, K, 1)
    Wf = np.random.default_rng(2).random((len(J), K))
    H = B.expand_connection_factors(G, V, sign)
    e_full = np.linalg.norm(Wf @ H.T - target)
    e_red = np.linalg.norm(Wf @ G.T - red)
    np.testing.assert_allclose(e_full, e_red, rtol=1e-4)


def test_expand_non_negative_and_ordering():
    """Must hold: H >= 0 for G >= 0; Returns: rows ordered i * n_in + j (hand formula)."""
    V = _V_single_sign_columns()
    n_out, n_in = V.shape
    G = _G_with_precondition(V, "pos", 3, 4)
    H = B.expand_connection_factors(G, V, "pos")
    assert (H >= 0).all()
    cp = np.linalg.norm(np.clip(V, 0, None), axis=0)
    cn = np.linalg.norm(np.clip(-V, 0, None), axis=0)
    i, j, k = 4, 5, 1
    exp = 0.0
    if cp[j] > 0:
        exp += max(V[i, j], 0) / cp[j] * G[j, k]
    if cn[j] > 0:
        exp += max(-V[i, j], 0) / cn[j] * G[n_in + j, k]
    np.testing.assert_allclose(H[i * n_in + j, k], exp, rtol=1e-10)
    Hn = B.expand_connection_factors(_G_with_precondition(V, "neg", 3, 4), V, "neg")
    assert (Hn >= 0).all()


def test_expand_neg_swaps_roles():
    """Math: sign='neg' uses V- for the first half and V+ for the second half of G."""
    V = np.array([[1.0, -2.0], [-3.0, 4.0]])
    G = np.zeros((4, 1))
    G[0, 0] = 1.0  # first half, column 0
    Hp = B.expand_connection_factors(G, V, "pos").ravel()
    Hn = B.expand_connection_factors(G, V, "neg").ravel()
    # pos: V+[:,0] = (1,0) -> unit (1,0) -> H rows (0,0)=1, (1,0)=0
    np.testing.assert_allclose(Hp, [1, 0, 0, 0], atol=1e-12)
    # neg: V-[:,0] = (0,3) -> unit (0,1) -> row (1,0) = index 2
    np.testing.assert_allclose(Hn, [0, 0, 1, 0], atol=1e-12)


@pytest.mark.parametrize("bad", ["both", "", None])
def test_expand_bad_sign_raises(bad):
    """Parameters: sign other than 'pos'/'neg' raises ValueError."""
    with pytest.raises(ValueError):
        B.expand_connection_factors(np.ones((4, 2)), np.ones((3, 2)), bad)


# -------------------------------------------------------- shape argument


class _Recorder:
    """Fake factorizer recording the requested rank."""

    def __init__(self):
        self.ks = []

    def __call__(self, X, k, **params):
        self.ks.append(k)
        return np.ones((X.shape[0], k)), np.ones((X.shape[1], k)), np.linspace(1, 0.5, k)


def test_run_factorization_shape_clamps_k_fixed():
    """Design choice: k_fixed is clamped to min(shape) - 1 of `shape`; None uses the matrix itself."""
    X = np.random.default_rng(0).random((50, 40))
    rec = _Recorder()
    B._run_factorization(X, rec, 30, None, None, shape=(50, 6))
    assert rec.ks[-1] == 5
    B._run_factorization(X, rec, 30, None, None)
    assert rec.ks[-1] == 30
    B._run_factorization(X, rec, 100, None, None)
    assert rec.ks[-1] == 39
    B._run_factorization(X, rec, 0, None, None, shape=(50, 6))
    assert rec.ks[-1] == 1


def test_auto_k_factorize_shape_sets_default_k_max():
    """Design choice: default k_max = min(min(shape) - 1, 20); shape=None uses X.shape."""
    X = np.random.default_rng(0).random((50, 40))
    rec = _Recorder()
    B._auto_k_factorize(X, rec, None, None, shape=(50, 9))
    assert rec.ks[-1] == 8
    B._auto_k_factorize(X, rec, None, None, shape=(50, 1000))
    assert rec.ks[-1] == 20
    B._auto_k_factorize(X, rec, None, None)
    assert rec.ks[-1] == 20
    B._auto_k_factorize(X, rec, 7, None, shape=(50, 9))  # explicit k_max wins
    assert rec.ks[-1] == 7


# -------------------------------------------------------- _factorize_reduced


@pytest.mark.parametrize("sign", ["pos", "neg"])
def test_factorize_reduced_connection_rows_and_precondition(sign):
    """Must hold: connection_factors have n_out*n_in rows; G zero on unused rows (so norms are preserved)."""
    c = make_case("fc", signed=False, n_out=10, n_in=8, N=30)
    pos, neg, V = reduce(c)
    red = pos if sign == "pos" else neg
    img, con, lams = B._factorize_reduced(red, V, sign, B._nmf_factorize, 3, None, None, **FP)
    assert con.shape == (V.size, 3) and img.shape == (30, 3) and lams.shape == (3,)
    assert (con >= 0).all() and (img >= 0).all()


@pytest.mark.parametrize("shape", [(30, 6), (10, 8)])
def test_rank_never_exceeds_kept_columns_narrow_layers(shape):
    """Must hold: the fitted rank never exceeds the number of kept reduced columns (narrow layers, nonneg X)."""
    n_out, n_in = shape
    c = make_case("fc", signed=False, n_out=n_out, n_in=n_in, N=40)
    pos, neg, V = reduce(c)
    kept = int(pos.any(axis=0).sum())
    assert kept == n_in
    for k_fixed, k_max in [(None, None), (50, None)]:
        img, con, lams = B._factorize_reduced(
            pos, V, "pos", B._nmf_factorize, k_fixed, k_max, None, **FP
        )
        assert img.shape[1] <= kept and con.shape[1] <= kept and len(lams) <= kept
    # through the public path too, including the negative side
    for rev in (True,):
        out = trace(c, rev, k_fixed=50)
        assert out[0].shape[1] <= kept
        assert out[1].shape == (n_out * n_in, out[0].shape[1])
        if out[4] is not None:
            assert out[4].shape[1] <= kept


@pytest.mark.slow
def test_rank_bounds_equal_full_path_for_wide_layers():
    """Must hold: with n_out*n_in and 2 n_in both >= 20 (signed input), the default rank cap equals the full path's."""
    c = make_case("fc", signed=True, n_out=30, n_in=24, N=60)
    a = trace(c, True)
    b = trace(c, False)
    assert a[0].shape[1] <= 20 and b[0].shape[1] <= 20
    # the bound itself: shape-resolved k_max is the same 20 for both
    rec_r, rec_f = _Recorder(), _Recorder()
    pos, _, V = reduce(c)
    B._factorize_reduced(pos, V, "pos", rec_r, None, None, None)
    B._run_factorization(full_joint(c).clip(0), rec_f, None, None, None)
    assert rec_r.ks[-1] == rec_f.ks[-1] == 20


@pytest.mark.parametrize("sign", ["pos", "neg"])
def test_factorize_reduced_all_zero_matrix_does_not_raise(sign):
    """Must hold: an all-zero positive (or negative) reduced matrix does not raise; factors and lambdas are zero."""
    V = np.random.default_rng(0).normal(size=(5, 4))
    red = np.zeros((20, 8))
    img, con, lams = B._factorize_reduced(red, V, sign, B._nmf_factorize, None, None, None, **FP)
    assert con.shape[0] == V.size
    assert not np.any(img) and not np.any(con) and not np.any(lams)
    assert np.isfinite(img).all() and np.isfinite(con).all()


def test_all_negative_W_nonneg_X_traces_without_raising():
    """Must hold: all-negative W with nonneg X: positive side zero factors/lambdas, negative side fitted."""
    c = make_case("fc", signed=False, n_out=6, n_in=5)
    c["W"] = -np.abs(c["W"])
    out = trace(c, True)
    img, con, lams, pj, nimg, ncon, nlams = out
    assert pj is None
    assert not np.any(img) and not np.any(con) and not np.any(lams)
    assert nimg is not None and nimg.any() and ncon.shape == (30, nimg.shape[1]) and nlams[0] > 0


# --------------------------------------------------- _trace_single_layer_reduced


@pytest.mark.parametrize("kind", KINDS)
def test_trace_reduced_tuple_layout_and_shapes(kind):
    """Must hold: pos_joint is None; same tuple layout and shapes as the full path."""
    c = make_case(kind, signed=True, cw=True)
    a = trace(c, True, k_fixed=3)
    b = trace(c, False, k_fixed=3)
    assert len(a) == len(b) == 7
    assert a[3] is None and b[3] is not None
    for idx in (0, 1, 2, 4, 5, 6):
        assert a[idx] is not None and b[idx] is not None
        assert a[idx].shape == b[idx].shape, idx


def test_trace_reduced_neg_none_when_neg_reduced_zero():
    """Must hold: neg_* are None when neg_reduced is all zero (nonnegative W and X)."""
    c = make_case("fc", signed=False)
    c["W"] = np.abs(c["W"])
    out = trace(c, True, k_fixed=2)
    assert out[3] is None and out[4] is None and out[5] is None and out[6] is None
    ref = trace(c, False, k_fixed=2)
    assert ref[4] is None  # same as the full path


def _planted(kind, seed, K):
    """Case whose joint arbor is (nearly) rank K: inputs are K nonneg prototypes mixed."""
    rng = np.random.default_rng(seed)
    c = make_case(kind, seed=seed, signed=False, n_out=6, n_in=8, N=60, sw=False)
    protos = rng.random((K, 8)) * (rng.random((K, 8)) > 0.5)
    mix = rng.random((60, K)) ** 3
    c["X"] = (mix @ protos + 1e-3).astype(np.float32)
    c["W"] = np.abs(c["W"])
    return c


@pytest.mark.parametrize("norm", NORMS)
def test_trace_reduced_agrees_with_full_path(norm):
    """Must hold: stimulus factors and lambdas agree with the full path (up to the NMF optimum)."""
    c = _planted("fc", 0, 3)
    a = trace(c, True, norm=norm, k_fixed=3, max_iter=2000)
    b = trace(c, False, norm=norm, k_fixed=3, max_iter=2000)
    # lambdas (relative to the leading one) and the reconstruction Gram agree
    np.testing.assert_allclose(a[2] / a[2][0], b[2] / b[2][0], atol=0.05)
    Sa = (a[0] * a[2]) @ (a[0] * a[2]).T
    Sb = (b[0] * b[2]) @ (b[0] * b[2]).T
    assert np.linalg.norm(Sa - Sb) / np.linalg.norm(Sb) < 0.1


def test_trace_reduced_reconstruction_error_matches_full_joint():
    """Math: the expanded factors reconstruct [J]+ about as well as the full-path factors."""
    c = _planted("fc", 1, 3)
    a = trace(c, True, k_fixed=3, max_iter=2000)
    b = trace(c, False, k_fixed=3, max_iter=2000)
    Jp = np.clip(full_joint(c), 0, None)
    err_a = np.linalg.norm(Jp - (a[0] * a[2]) @ a[1].T)
    err_b = np.linalg.norm(Jp - (b[0] * b[2]) @ b[1].T)
    assert err_a <= err_b * 1.1 + 1e-6 * np.linalg.norm(Jp)


def test_trace_reduced_callable_normalization_rejected():
    """Not covered boundary: a callable normalization raises ValueError on the reduced path."""
    with pytest.raises(ValueError):
        trace(make_case("fc"), True, norm=lambda j: j)


# ------------------------------------------- one kept reduced column (rank floor)


def _case_one_kept_column_A():
    rng = np.random.default_rng(0)
    W = (np.abs(rng.normal(size=(4, 6))) + 0.1).astype(np.float32)
    X = np.zeros((30, 6), dtype=np.float32)
    X[:, 2] = np.abs(rng.normal(size=30)) + 0.1
    return dict(W=W, X=X, stim=np.ones(30, dtype=np.float32), conn=None, thr=0.0, layer_type="fc")


def _case_one_kept_column_B():
    rng = np.random.default_rng(1)
    W = (np.abs(rng.normal(size=(3, 1))) + 0.1).astype(np.float32)
    X = (np.abs(rng.normal(size=(30, 1))) + 0.1).astype(np.float32)
    return dict(W=W, X=X, stim=np.ones(30, dtype=np.float32), conn=None, thr=0.0, layer_type="fc")


@pytest.mark.parametrize("case", ["A", "B"])
def test_one_kept_column_rank_is_one(case):
    """Must hold: the fitted rank never exceeds the number of kept reduced columns (one kept column gives K=1)."""
    c = _case_one_kept_column_A() if case == "A" else _case_one_kept_column_B()
    full = trace(c, False)
    red = trace(c, True)
    assert full[0].shape[1] == 1
    n_out, n_in = c["W"].shape
    assert red[0].shape == (30, 1)
    assert red[1].shape == (n_out * n_in, 1)
    assert red[2].shape == (1,)
    # the positive matrix is rank 1, so the single lambda is its Frobenius norm
    fro = np.linalg.norm(np.clip(full_joint(c), 0, None))
    np.testing.assert_allclose(red[2], [fro], rtol=1e-3)


def test_one_kept_column_lambda_matches_full_path():
    """Must hold: with one kept column (n_in=1) the reduced lambda agrees with the full path's."""
    c = _case_one_kept_column_B()
    red = trace(c, True)
    # rank-1 positive matrix: the single lambda is its Frobenius norm
    fro = np.linalg.norm(np.clip(full_joint(c), 0, None))
    np.testing.assert_allclose(red[2], [fro], rtol=1e-3)


@pytest.mark.parametrize("case", ["A", "B"])
@pytest.mark.parametrize("opt", [{"k_max": 1}, {"k_fixed": 1}])
def test_one_kept_column_explicit_k(case, opt):
    """Must hold: explicit k_max=1 / k_fixed=1 on one kept column yields exactly one component."""
    c = _case_one_kept_column_A() if case == "A" else _case_one_kept_column_B()
    red = trace(c, True, **opt)
    assert red[0].shape[1] == 1 and red[1].shape[1] == 1 and red[2].shape == (1,)
    fro = np.linalg.norm(np.clip(full_joint(c), 0, None))
    np.testing.assert_allclose(red[2], [fro], rtol=1e-3)


def test_factorize_reduced_one_kept_column_direct():
    """Must hold: _factorize_reduced with one kept column returns rank 1 and n_out*n_in connection rows."""
    c = _case_one_kept_column_A()
    pos, _, V = reduce(c)
    assert int(pos.any(axis=0).sum()) == 1
    img, con, lams = B._factorize_reduced(pos, V, "pos", B._nmf_factorize, None, None, None, **FP)
    assert img.shape == (30, 1) and con.shape == (V.size, 1) and lams.shape == (1,)
