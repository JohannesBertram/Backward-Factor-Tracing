"""Tests for LayerRecord, Activations and collect().

Expected values come from running the synthetic models directly in torch (the reference) on
stimuli whose labels are planted, never from the collection code. These tests do not pin three
behaviors: the confidence rule for raw logits, the values of the input of the '<name>:O' record,
and what the arbor does with the conv geometry.
"""

import copy
import dataclasses

import numpy as np
import pytest
import torch
import torch.nn as nn
from threadpoolctl import threadpool_limits

from src.core.collect import collect
from src.types import Activations, LayerRecord

RAISES = (ValueError, TypeError, RuntimeError, NotImplementedError)
N_CLASSES = 3


@pytest.fixture(autouse=True, scope="module")
def _one_thread():
    """One BLAS and torch thread: the arrays are tiny, thread start-up would dominate the run."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        yield
    torch.set_num_threads(before)


# ------------------------------------------------------------------- models


class MLP(nn.Module):
    """Three Linear layers with relu between them; returns raw logits."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(6, 8)
        self.fc2 = nn.Linear(8, 5)
        self.fc3 = nn.Linear(5, N_CLASSES)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    def inputs(self, x):
        """Reference: the input each Linear receives, by name."""
        h1 = torch.relu(self.fc1(x))
        return {"fc1": x, "fc2": h1, "fc3": torch.relu(self.fc2(h1))}


class LogProbMLP(MLP):
    """MLP returning log-probabilities."""

    def forward(self, x):
        return torch.log_softmax(super().forward(x), dim=1)


class ProbMLP(MLP):
    """MLP returning probabilities."""

    def forward(self, x):
        return torch.softmax(super().forward(x), dim=1)


class TupleMLP(MLP):
    """MLP returning (scores, hidden)."""

    def forward(self, x):
        return super().forward(x), x


class DropoutMLP(MLP):
    """MLP with dropout on the first hidden layer: train and eval mode differ."""

    def __init__(self):
        super().__init__()
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(self.drop(torch.relu(self.fc1(x))))))


class ReorderedMLP(nn.Module):
    """Registers its Linear layers as fc3, fc1, fc2 but runs fc1, fc2, fc3."""

    def __init__(self):
        super().__init__()
        self.fc3 = nn.Linear(5, N_CLASSES)
        self.fc1 = nn.Linear(6, 8)
        self.fc2 = nn.Linear(8, 5)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


class ResidualMLP(nn.Module):
    """fc1 -> fc2 with a skip connection around fc2 -> fc3: still a chain."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(6, 8)
        self.fc2 = nn.Linear(8, 8)
        self.fc3 = nn.Linear(8, N_CLASSES)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        return self.fc3(h + torch.relu(self.fc2(h)))


class ParallelNet(nn.Module):
    """stem -> (branch_a + branch_b) -> head: two parallel traced branches."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(6, 8)
        self.branch_a = nn.Linear(8, 5)
        self.branch_b = nn.Linear(8, 5)
        self.head = nn.Linear(5, N_CLASSES)

    def forward(self, x):
        h = torch.relu(self.stem(x))
        return self.head(torch.relu(self.branch_a(h) + self.branch_b(h)))


class TwiceNet(nn.Module):
    """Calls the module 'shared' twice in one forward pass."""

    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(6, 6)
        self.head = nn.Linear(6, N_CLASSES)

    def forward(self, x):
        return self.head(torch.relu(self.shared(torch.relu(self.shared(x)))))


class UnusedNet(MLP):
    """MLP with a Linear ('unused_fc') that never runs and a ReLU module ('relu_mod')."""

    def __init__(self):
        super().__init__()
        self.unused_fc = nn.Linear(6, 4)
        self.relu_mod = nn.ReLU()

    def forward(self, x):
        return self.fc3(self.relu_mod(self.fc2(self.relu_mod(self.fc1(x)))))


class ConvNet(nn.Module):
    """Two convs (the second with stride 2) and two Linear layers on 2x8x8 inputs."""

    def __init__(self, **conv2_kwargs):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 4, 3, padding=1)
        self.conv2 = nn.Conv2d(4, 4, 3, stride=2, padding=1, **conv2_kwargs)
        self.fc1 = nn.Linear(4 * 4 * 4, 10)
        self.fc2 = nn.Linear(10, N_CLASSES)

    def forward(self, x):
        h = torch.relu(self.conv2(torch.relu(self.conv1(x))))
        return self.fc2(torch.relu(self.fc1(h.flatten(1))))

    def inputs(self, x):
        h1 = torch.relu(self.conv1(x))
        h2 = torch.relu(self.conv2(h1)).flatten(1)
        return {"conv1": x, "conv2": h1, "fc1": h2, "fc2": torch.relu(self.fc1(h2))}


class TokenNet(nn.Module):
    """Self-attention on (B, T, d) tokens, a token-wise feed-forward pair, a head on row 0."""

    def __init__(self, d=8, heads=2, **attn_kwargs):
        super().__init__()
        attn_kwargs.setdefault("batch_first", True)
        self.attn = nn.MultiheadAttention(d, heads, **attn_kwargs)
        self.ffn1 = nn.Linear(d, 12)
        self.ffn2 = nn.Linear(12, d)
        self.head = nn.Linear(d, N_CLASSES)

    def forward(self, x):
        a, _ = self.attn(x, x, x, need_weights=False)
        h = x + a
        h = h + self.ffn2(torch.relu(self.ffn1(h)))
        return self.head(h[:, 0])

    def reference(self, x):
        """Reference tensors from the module itself, with per-head attention weights."""
        a, w = self.attn(x, x, x, need_weights=True, average_attn_weights=False)
        h = x + a
        mid = torch.relu(self.ffn1(h))
        h2 = h + self.ffn2(mid)
        return {"attn_out": a, "attn_per_head": w, "ffn1": h, "ffn2": mid, "head": h2[:, 0]}


class CrossAttnNet(TokenNet):
    """Attention called with a key/value tensor other than the query."""

    def forward(self, x):
        a, _ = self.attn(x, x + 1.0, x + 1.0, need_weights=False)
        return self.head((x + a)[:, 0])


class Linear4dNet(nn.Module):
    """Applies the Linear 'fc4d' to a (B, 2, 3, 6) input."""

    def __init__(self):
        super().__init__()
        self.fc4d = nn.Linear(6, 5)
        self.head = nn.Linear(5, N_CLASSES)

    def forward(self, x):
        return self.head(torch.relu(self.fc4d(x)).mean(dim=(1, 2)))


class EmbeddingNet(nn.Module):
    """Integer inputs through an embedding, then two Linear layers."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(11, 6)
        self.fc1 = nn.Linear(6, 8)
        self.fc2 = nn.Linear(8, N_CLASSES)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(self.emb(x))))


# ------------------------------------------------------------------ helpers


def _model(cls, seed=0, **kwargs):
    torch.manual_seed(seed)
    return cls(**kwargs).eval()


def _scores(model, x):
    with torch.no_grad():
        out = model(x)
    return out[0] if isinstance(out, tuple) else out


def _planted(model, shape, n=20, wrong=(2, 3, 7, 8, 9, 10, 11, 15), seed=1, x=None):
    """Stimuli whose label is the model's own prediction, except the rows in `wrong`.

    Returns x (n, *shape), y (n,), keep (n,) bool: the rows a correctness filter must keep.
    """
    gen = torch.Generator().manual_seed(seed)
    if x is None:
        x = torch.randn((n, *shape), generator=gen)
    pred = _scores(model, x).argmax(dim=1)
    keep = np.ones(len(x), dtype=bool)
    keep[list(wrong)] = False
    y = torch.where(torch.from_numpy(keep), pred, (pred + 1) % N_CLASSES)
    return x, y, keep


def _batches(x, y, sizes=(7, 5, 8)):
    """A list loader with unequal batch sizes; rows 7..11 (all planted wrong) form batch 2."""
    assert sum(sizes) == len(x)
    out, start = [], 0
    for size in sizes:
        out.append((x[start : start + size], y[start : start + size]))
        start += size
    return out


def _n_hooks(model):
    return sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
        for m in model.modules()
    )


def _state(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def _assert_state_equal(model, state):
    now = model.state_dict()
    assert now.keys() == state.keys()
    for key, value in state.items():
        assert torch.equal(now[key], value), key


def _names(acts):
    return [rec.name for rec in acts.layers]


def _record(acts, name):
    (rec,) = [rec for rec in acts.layers if rec.name == name]
    return rec


def _hand_activations(n=9, seed=0):
    """An Activations built by hand with an fc, a conv and an attn record, outputs stored."""
    rng = np.random.default_rng(seed)
    layers = [
        LayerRecord(
            name="conv",
            module="conv",
            kind="conv",
            weight=rng.normal(size=(3, 2, 3, 3)),
            input=rng.normal(size=(n, 2, 4, 4)),
            geometry={"stride": (1, 1), "padding": (1, 1), "dilation": (1, 1)},
            output=rng.normal(size=(n, 3, 4, 4)),
        ),
        LayerRecord(
            name="blk:V",
            module="blk",
            kind="attn",
            weight=rng.normal(size=(5, 5)),
            input=rng.normal(size=(n, 4, 5)),
            attn_weights=rng.random((n, 4)),
            output=rng.normal(size=(n, 5)),
        ),
        LayerRecord(
            name="ffn",
            module="ffn",
            kind="fc",
            weight=rng.normal(size=(6, 5)),
            input=rng.normal(size=(n, 5)),
            token=0,
        ),
        LayerRecord(
            name="fc",
            module="fc",
            kind="fc",
            weight=rng.normal(size=(3, 6)),
            input=rng.normal(size=(n, 6)),
            output=rng.normal(size=(n, 3)),
        ),
    ]
    return Activations(
        layers=layers,
        images=rng.normal(size=(n, 2, 4, 4)).astype(np.float32),
        targets=rng.integers(0, 3, n),
        labels_raw=rng.integers(0, 10, n),
        confidences=rng.random(n).astype(np.float32),
        index=np.arange(n) * 2 + 1,
    )


_STIMULUS_FIELDS = ("images", "targets", "labels_raw", "confidences", "index")
_RECORD_ROW_FIELDS = ("input", "attn_weights", "output")
_RECORD_SHARED_FIELDS = ("weight", "name", "module", "kind", "token", "geometry")


def _assert_rows(result, source, idx):
    """Every per-stimulus array of result is rows idx of source."""
    idx = np.asarray(idx)
    for name in _STIMULUS_FIELDS:
        got = getattr(result, name)
        assert got.shape[0] == len(idx), name
        np.testing.assert_array_equal(got, getattr(source, name)[idx], err_msg=name)
    assert len(result.layers) == len(source.layers)
    for got_rec, src_rec in zip(result.layers, source.layers):
        for name in _RECORD_ROW_FIELDS:
            src = getattr(src_rec, name)
            got = getattr(got_rec, name)
            if src is None:
                assert got is None, (src_rec.name, name)
                continue
            assert got.shape[0] == len(idx), (src_rec.name, name)
            np.testing.assert_array_equal(got, src[idx], err_msg=f"{src_rec.name}.{name}")


# --------------------------------------------------------- Activations.select


@pytest.mark.parametrize(
    "idx",
    [[4, 0, 7], [8, 7, 6, 5, 4, 3, 2, 1, 0], [2, 2, 5, 2], [3], np.array([1, 8, 1, 0])],
    ids=["subset", "reversed", "repeated", "single", "ndarray"],
)
def test_select_rows_are_source_rows(idx):
    """Must hold: every per-stimulus array has first dimension len(idx) and row i equals row idx[i] of the source."""
    acts = _hand_activations()
    out = acts.select(idx)
    assert isinstance(out, Activations)
    assert out.n == len(idx)
    _assert_rows(out, acts, idx)


def test_select_shares_weights_and_descriptions():
    """select Returns: weight, name, module, kind, token, geometry are shared unchanged."""
    acts = _hand_activations()
    out = acts.select([5, 1])
    for got_rec, src_rec in zip(out.layers, acts.layers):
        assert got_rec.weight is src_rec.weight
        for name in _RECORD_SHARED_FIELDS[1:]:
            assert getattr(got_rec, name) == getattr(src_rec, name), name


def test_select_arange_gives_equal_arrays():
    """Must hold: select(arange(N)) gives equal arrays."""
    acts = _hand_activations()
    out = acts.select(np.arange(acts.n))
    assert out.n == acts.n == 9
    _assert_rows(out, acts, np.arange(acts.n))


def test_select_composes():
    """Must hold: a.select(i).select(j) equals a.select(i[j])."""
    acts = _hand_activations()
    i = np.array([6, 0, 3, 8, 2, 2])
    j = np.array([5, 1, 1, 3])
    twice = acts.select(i).select(j)
    once = acts.select(i[j])
    _assert_rows(twice, once, np.arange(len(j)))
    _assert_rows(twice, acts, i[j])


def test_select_does_not_modify_source():
    """Must hold: the source object is not modified."""
    acts = _hand_activations()
    before = copy.deepcopy(acts)
    layers_before = list(acts.layers)
    out = acts.select([7, 2, 2])
    # also writing into the result's stimulus arrays must not reach the source
    out.images[...] = 0
    out.layers[0].input[...] = 0
    assert acts.n == before.n
    assert all(a is b for a, b in zip(acts.layers, layers_before))
    _assert_rows(acts, before, np.arange(before.n))
    for got_rec, src_rec in zip(acts.layers, before.layers):
        np.testing.assert_array_equal(got_rec.weight, src_rec.weight)
        for name in _RECORD_SHARED_FIELDS[1:]:
            assert getattr(got_rec, name) == getattr(src_rec, name)


@pytest.mark.parametrize("idx", [[0, 9], [100], [-10]])
def test_select_out_of_range_raises_index_error(idx):
    """Must hold: an idx out of range raises IndexError."""
    with pytest.raises(IndexError):
        _hand_activations(n=9).select(idx)


def test_n_is_number_of_stimuli():
    """Activations fields: n is N, the number of kept stimuli."""
    assert _hand_activations(n=9).n == 9
    assert _hand_activations(n=9).select([1, 1, 4]).n == 3


# ------------------------------------------------- collect: which stimuli


def test_index_is_position_in_loader_order():
    """Must hold: index is the position of each kept stimulus in loader order (only_correct keeps argmax == target)."""
    model = _model(MLP)
    x, y, keep = _planted(model, (6,))
    acts = collect(model, _batches(x, y))
    expected = np.flatnonzero(keep)
    np.testing.assert_array_equal(acts.index, expected)
    assert np.all(np.diff(acts.index) > 0)
    assert acts.n == len(expected) == 12
    np.testing.assert_array_equal(acts.images, x.numpy()[expected])
    np.testing.assert_array_equal(acts.targets, y.numpy()[expected])
    np.testing.assert_array_equal(acts.labels_raw, y.numpy()[expected])
    assert acts.images.dtype == np.float32
    assert acts.confidences.shape == (12,)
    for rec in acts.layers:
        assert len(rec.input) == 12


def test_only_correct_false_keeps_everything_in_order():
    """Must hold: with only_correct=False index is arange(N); design choice: every stimulus is kept."""
    model = _model(MLP)
    x, y, _ = _planted(model, (6,))
    acts = collect(model, _batches(x, y), only_correct=False)
    assert acts.n == 20
    np.testing.assert_array_equal(acts.index, np.arange(20))
    np.testing.assert_array_equal(acts.images, x.numpy())
    np.testing.assert_array_equal(acts.targets, y.numpy())
    np.testing.assert_array_equal(acts.labels_raw, y.numpy())


def test_label_transform_sets_targets_and_keeps_raw_labels():
    """Parameters: label_transform maps loader labels to targets; kept = argmax equals the transformed target."""
    model = _model(MLP)
    x, y, keep = _planted(model, (6,))
    # raw labels in 0..8 whose residue mod 3 is the planted target
    shift = torch.from_numpy(np.random.default_rng(0).integers(0, 3, len(y))) * N_CLASSES
    y_raw = y + shift
    assert (y_raw != y).any()
    acts = collect(model, _batches(x, y_raw), label_transform=lambda labels: labels % N_CLASSES)
    expected = np.flatnonzero(keep)
    np.testing.assert_array_equal(acts.index, expected)
    np.testing.assert_array_equal(acts.targets, y.numpy()[expected])
    np.testing.assert_array_equal(acts.labels_raw, y_raw.numpy()[expected])
    # without the transform the raw labels are compared, so fewer stimuli pass
    plain = collect(model, _batches(x, y_raw))
    np.testing.assert_array_equal(plain.index, np.flatnonzero(keep & (shift.numpy() == 0)))
    np.testing.assert_array_equal(plain.targets, plain.labels_raw)


def test_tuple_output_uses_first_element():
    """Parameters: a model returning a tuple is judged by its first element."""
    model = _model(TupleMLP)
    x, y, keep = _planted(model, (6,))
    acts = collect(model, _batches(x, y))
    np.testing.assert_array_equal(acts.index, np.flatnonzero(keep))
    assert _names(acts) == ["fc1", "fc2", "fc3"]


def test_no_stimulus_kept_raises_value_error():
    """Must hold: no stimulus kept raises ValueError."""
    model = _model(MLP)
    x, y, _ = _planted(model, (6,), wrong=range(20))
    with pytest.raises(ValueError):
        collect(model, _batches(x, y))
    assert _n_hooks(model) == 0


@pytest.mark.parametrize("cls", [LogProbMLP, ProbMLP])
def test_confidence_is_predicted_class_probability(cls):
    """Math: for log-probability or probability outputs, confidence is the predicted class's probability."""
    model = _model(cls)
    x, y, keep = _planted(model, (6,))
    acts = collect(model, _batches(x, y))
    logits = MLP.forward(model, x).detach()
    expected = torch.softmax(logits, dim=1).max(dim=1).values.numpy()[np.flatnonzero(keep)]
    assert acts.confidences.dtype == np.float32
    np.testing.assert_allclose(acts.confidences, expected, rtol=1e-5)
    assert acts.confidences.min() > 0 and acts.confidences.max() <= 1


def test_batching_does_not_change_the_result():
    """Invariance: the same stimuli in one batch or in several give the same kept rows and inputs."""
    model = _model(MLP)
    x, y, _ = _planted(model, (6,))
    one = collect(model, [(x, y)])
    many = collect(model, _batches(x, y, sizes=(1, 2, 9, 8)))
    np.testing.assert_array_equal(one.index, many.index)
    np.testing.assert_array_equal(one.targets, many.targets)
    np.testing.assert_array_equal(one.images, many.images)
    for a, b in zip(one.layers, many.layers):
        assert a.name == b.name
        np.testing.assert_array_equal(a.weight, b.weight)
        np.testing.assert_allclose(a.input, b.input, rtol=1e-5, atol=1e-6)


def test_permuting_the_loader_permutes_the_rows():
    """Invariance: stimuli fed in another order give the same rows, found through index."""
    model = _model(MLP)
    x, y, keep = _planted(model, (6,))
    perm = np.random.default_rng(3).permutation(len(x))
    ref = collect(model, _batches(x, y))
    out = collect(model, _batches(x[perm], y[perm]))
    np.testing.assert_array_equal(out.index, np.flatnonzero(keep[perm]))
    # original position of each kept row, then compare row by row
    original = perm[out.index]
    lookup = {int(pos): row for row, pos in enumerate(ref.index)}
    rows = [lookup[int(pos)] for pos in original]
    np.testing.assert_array_equal(out.images, ref.images[rows])
    for a, b in zip(out.layers, ref.layers):
        np.testing.assert_allclose(a.input, b.input[rows], rtol=1e-5, atol=1e-6)


# ------------------------------------------------------ collect: the records


def test_mlp_records_hold_weight_and_input_of_each_linear():
    """Returns: one record per Linear, kind fc, module == name, weight and input of that layer, token None."""
    model = _model(MLP)
    x, y, keep = _planted(model, (6,))
    acts = collect(model, _batches(x, y))
    rows = np.flatnonzero(keep)
    with torch.no_grad():
        reference = model.inputs(x)
    assert _names(acts) == ["fc1", "fc2", "fc3"]
    for rec in acts.layers:
        assert isinstance(rec, LayerRecord)
        assert rec.kind == "fc" and rec.module == rec.name
        assert rec.token is None and rec.attn_weights is None and rec.geometry is None
        assert rec.output is None  # design choice: outputs are not stored by default
        module = getattr(model, rec.name)
        np.testing.assert_array_equal(rec.weight, module.weight.detach().numpy())
        assert rec.input.shape == (len(rows), module.in_features)
        np.testing.assert_allclose(
            rec.input, reference[rec.name].numpy()[rows], rtol=1e-5, atol=1e-6
        )


def test_conv_records_hold_feature_maps_and_geometry():
    """Returns / LayerRecord fields: a conv record has the 4-d weight, the (N, C_in, H, W) input and its geometry as integer pairs."""
    model = _model(ConvNet)
    x, y, keep = _planted(model, (2, 8, 8))
    acts = collect(model, _batches(x, y))
    rows = np.flatnonzero(keep)
    with torch.no_grad():
        reference = model.inputs(x)
    assert _names(acts) == ["conv1", "conv2", "fc1", "fc2"]
    assert [rec.kind for rec in acts.layers] == ["conv", "conv", "fc", "fc"]
    for rec in acts.layers:
        module = getattr(model, rec.name)
        assert rec.module == rec.name
        np.testing.assert_array_equal(rec.weight, module.weight.detach().numpy())
        np.testing.assert_allclose(
            rec.input, reference[rec.name].numpy()[rows], rtol=1e-5, atol=1e-6
        )
    assert _record(acts, "conv1").weight.shape == (4, 2, 3, 3)
    assert _record(acts, "conv1").input.shape == (len(rows), 2, 8, 8)
    assert _record(acts, "conv2").input.shape == (len(rows), 4, 8, 8)
    assert _record(acts, "fc1").input.shape == (len(rows), 64)
    geometry = _record(acts, "conv2").geometry
    assert tuple(geometry["stride"]) == (2, 2)
    assert tuple(geometry["padding"]) == (1, 1)
    assert tuple(geometry["dilation"]) == (1, 1)
    assert all(isinstance(v, int) for key in geometry for v in geometry[key])
    assert tuple(_record(acts, "conv1").geometry["stride"]) == (1, 1)
    assert _record(acts, "fc1").geometry is None


@pytest.mark.parametrize("token", [0, 2])
def test_attention_records(token):
    """Returns / Math: '<name>:V' (attn) then '<name>:O' (fc); V holds W_V, the tokens, and the head-averaged attention row of `token`."""
    model = _model(TokenNet)
    x, y, keep = _planted(model, (4, 8))
    acts = collect(model, _batches(x, y), token=token)
    rows = np.flatnonzero(keep)
    with torch.no_grad():
        ref = model.reference(x)
    assert _names(acts) == ["attn:V", "attn:O", "ffn1", "ffn2", "head"]
    assert [rec.kind for rec in acts.layers] == ["attn", "fc", "fc", "fc", "fc"]

    value = _record(acts, "attn:V")
    assert value.module == "attn"
    d = 8
    np.testing.assert_array_equal(
        value.weight, model.attn.in_proj_weight.detach().numpy()[2 * d : 3 * d]
    )
    assert value.input.shape == (len(rows), 4, d)
    np.testing.assert_allclose(value.input, x.numpy()[rows], rtol=1e-6)
    per_head = ref["attn_per_head"].numpy()  # (B, H, T, T)
    assert per_head.shape == (20, 2, 4, 4)
    expected = per_head.mean(axis=1)[rows, token, :]
    assert value.attn_weights.shape == (len(rows), 4)
    np.testing.assert_allclose(value.attn_weights, expected, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(value.attn_weights.sum(axis=1), 1.0, rtol=1e-5)
    assert (value.attn_weights >= 0).all()

    out = _record(acts, "attn:O")
    assert out.module == "attn"
    np.testing.assert_array_equal(out.weight, model.attn.out_proj.weight.detach().numpy())
    assert out.input.shape == (len(rows), d)  # its values are not pinned
    assert out.attn_weights is None


@pytest.mark.parametrize("token", [0, 2])
def test_token_linear_contributes_one_token_row(token):
    """Design choice: a Linear whose input is (B, T, d) contributes row `token` only and records the token; a (B, n_in) input has token None."""
    model = _model(TokenNet)
    x, y, keep = _planted(model, (4, 8))
    acts = collect(model, _batches(x, y), token=token)
    rows = np.flatnonzero(keep)
    with torch.no_grad():
        ref = model.reference(x)
    for name, width in [("ffn1", 8), ("ffn2", 12)]:
        rec = _record(acts, name)
        assert rec.token == token
        assert rec.input.shape == (len(rows), width)
        np.testing.assert_allclose(rec.input, ref[name].numpy()[rows, token], rtol=1e-4, atol=1e-5)
        np.testing.assert_array_equal(rec.weight, getattr(model, name).weight.detach().numpy())
    head = _record(acts, "head")
    assert head.token is None
    np.testing.assert_allclose(head.input, ref["head"].numpy()[rows], rtol=1e-4, atol=1e-5)


def test_token_rows_differ_between_tokens():
    """Sanity for the token tests: rows 0 and 2 of the traced inputs are different arrays."""
    model = _model(TokenNet)
    x, y, _ = _planted(model, (4, 8))
    a = collect(model, _batches(x, y), token=0)
    b = collect(model, _batches(x, y), token=2)
    assert not np.allclose(_record(a, "ffn1").input, _record(b, "ffn1").input)
    assert not np.allclose(_record(a, "attn:V").attn_weights, _record(b, "attn:V").attn_weights)
    np.testing.assert_array_equal(_record(a, "attn:V").input, _record(b, "attn:V").input)


def test_record_order_is_execution_order():
    """Must hold: record order is execution order also when modules are registered in another order."""
    model = _model(ReorderedMLP)
    assert [n for n, m in model.named_modules() if isinstance(m, nn.Linear)] == [
        "fc3",
        "fc1",
        "fc2",
    ]
    x, y, _ = _planted(model, (6,))
    acts = collect(model, _batches(x, y))
    assert _names(acts) == ["fc1", "fc2", "fc3"]
    assert [rec.weight.shape for rec in acts.layers] == [(8, 6), (5, 8), (N_CLASSES, 5)]
    assert [rec.input.shape[1] for rec in acts.layers] == [6, 8, 5]


# ------------------------------------------------------ collect: `layers`


def test_layers_none_skips_modules_that_do_not_run():
    """Parameters: layers=None traces every Linear that runs; one that never runs gives no record."""
    model = _model(UnusedNet)
    x, y, _ = _planted(model, (6,))
    assert _names(collect(model, _batches(x, y))) == ["fc1", "fc2", "fc3"]


def test_layers_list_selects_named_modules():
    """Parameters: a list of names traces exactly those modules."""
    model = _model(MLP)
    x, y, keep = _planted(model, (6,))
    acts = collect(model, _batches(x, y), layers=["fc1", "fc3"])
    assert _names(acts) == ["fc1", "fc3"]
    with torch.no_grad():
        reference = model.inputs(x)
    np.testing.assert_allclose(
        _record(acts, "fc3").input, reference["fc3"].numpy()[keep], rtol=1e-5, atol=1e-6
    )


def test_layers_callable_filters_by_name_and_module():
    """Parameters: a callable(name, module) -> bool picks the traced modules."""
    model = _model(ConvNet)
    x, y, _ = _planted(model, (2, 8, 8))
    only_fc = collect(model, _batches(x, y), layers=lambda name, mod: isinstance(mod, nn.Linear))
    assert _names(only_fc) == ["fc1", "fc2"]
    by_name = collect(model, _batches(x, y), layers=lambda name, mod: name in ("conv2", "fc2"))
    assert _names(by_name) == ["conv2", "fc2"]


@pytest.mark.parametrize(
    "order",
    [["fc2", "fc1", "fc3"], ["fc3", "fc2", "fc1"], ["fc1", "fc3", "fc2"]],
)
def test_layers_list_in_non_execution_order_raises(order):
    """Must hold: an explicit layers list in non-execution order raises ValueError."""
    model = _model(MLP)
    x, y, _ = _planted(model, (6,))
    with pytest.raises(ValueError):
        collect(model, _batches(x, y), layers=order)
    assert _n_hooks(model) == 0


def test_layers_list_follows_execution_not_registration_order():
    """Must hold and design choice: for a model registered out of order, the list must be in execution order."""
    model = _model(ReorderedMLP)
    x, y, _ = _planted(model, (6,))
    assert _names(collect(model, _batches(x, y), layers=["fc1", "fc2", "fc3"])) == [
        "fc1",
        "fc2",
        "fc3",
    ]
    with pytest.raises(ValueError):
        collect(model, _batches(x, y), layers=["fc3", "fc1", "fc2"])


# ------------------------------------------------- collect: unsupported cases


def _raises_naming(name, model, shape, **kwargs):
    x, y, _ = _planted(model, shape)
    with pytest.raises(RAISES, match=name):
        collect(model, _batches(x, y), **kwargs)
    assert _n_hooks(model) == 0


def test_module_called_twice_raises_naming_it():
    """Must hold: a traced module called more than once per forward pass raises, naming the layer."""
    _raises_naming("shared", _model(TwiceNet), (6,))
    _raises_naming("shared", _model(TwiceNet), (6,), layers=["shared", "head"])
    _raises_naming("shared", _model(TwiceNet), (6,), check_chain=False)


def test_named_layer_never_called_raises_naming_it():
    """Must hold: a named layer that is never called raises, naming the layer."""
    _raises_naming("unused_fc", _model(UnusedNet), (6,), layers=["fc1", "fc2", "fc3", "unused_fc"])


def test_named_unsupported_module_raises_naming_it():
    """Must hold: a named module that is not a Linear, Conv2d or MultiheadAttention raises, naming the layer."""
    _raises_naming("relu_mod", _model(UnusedNet), (6,), layers=["fc1", "relu_mod", "fc2", "fc3"])


@pytest.mark.parametrize("conv2_kwargs", [{"groups": 2}, {"padding_mode": "reflect"}])
def test_unsupported_conv_raises_naming_it(conv2_kwargs):
    """Must hold: a Conv2d with groups != 1 or a padding_mode other than zeros raises, naming the layer."""
    _raises_naming("conv2", _model(ConvNet, **conv2_kwargs), (2, 8, 8))


def test_attention_not_batch_first_raises_naming_it():
    """Must hold: a MultiheadAttention that is not batch_first raises, naming the layer."""
    _raises_naming("attn", _model(TokenNet, batch_first=False), (4, 8))


def test_cross_attention_raises_naming_it():
    """Must hold: a MultiheadAttention called with query, key and value that are not the same tensor raises, naming the layer."""
    _raises_naming("attn", _model(CrossAttnNet), (4, 8))


def test_linear_with_4d_input_raises_naming_it():
    """Must hold: a Linear input that is neither (B, n_in) nor (B, T, d) raises, naming the layer."""
    _raises_naming("fc4d", _model(Linear4dNet), (2, 3, 6))


# ----------------------------------------------------- collect: chain check


def test_parallel_branches_raise_through_chain_check():
    """Must hold: layers=None on two parallel branches raises through the chain check, naming the pair."""
    model = _model(ParallelNet)
    x, y, _ = _planted(model, (6,))
    with pytest.raises(RAISES) as err:
        collect(model, _batches(x, y))
    assert "branch_a" in str(err.value) and "branch_b" in str(err.value)
    assert _n_hooks(model) == 0


def test_parallel_branches_return_without_chain_check():
    """Must hold: the same call with check_chain=False returns."""
    model = _model(ParallelNet)
    x, y, keep = _planted(model, (6,))
    acts = collect(model, _batches(x, y), check_chain=False)
    assert _names(acts) == ["stem", "branch_a", "branch_b", "head"]
    assert acts.n == keep.sum()
    # both branches received the same input
    np.testing.assert_array_equal(_record(acts, "branch_a").input, _record(acts, "branch_b").input)


def test_one_branch_named_passes_chain_check():
    """Design choice: the chain check looks at consecutive records, so naming one branch is a chain."""
    model = _model(ParallelNet)
    x, y, _ = _planted(model, (6,))
    acts = collect(model, _batches(x, y), layers=["stem", "branch_b", "head"])
    assert _names(acts) == ["stem", "branch_b", "head"]


@pytest.mark.parametrize(
    "cls,shape", [(ResidualMLP, (6,)), (ConvNet, (2, 8, 8)), (TokenNet, (4, 8))]
)
def test_chains_pass_the_chain_check(cls, shape):
    """Design choice: a chain (also with a residual connection, convs, attention) passes the chain check."""
    model = _model(cls)
    x, y, keep = _planted(model, shape)
    with_check = collect(model, _batches(x, y), check_chain=True)
    without = collect(model, _batches(x, y), check_chain=False)
    assert _names(with_check) == _names(without)
    assert with_check.n == keep.sum()
    for a, b in zip(with_check.layers, without.layers):
        np.testing.assert_array_equal(a.input, b.input)


def test_chain_check_skips_with_warning_on_integer_inputs():
    """Design choice: the chain check skips with a warning when the input cannot carry gradients."""
    model = _model(EmbeddingNet)
    x = torch.from_numpy(np.random.default_rng(0).integers(0, 11, 20))
    x, y, keep = _planted(model, (), x=x)
    with pytest.warns(Warning):
        acts = collect(model, _batches(x, y))
    assert _names(acts) == ["fc1", "fc2"]
    np.testing.assert_array_equal(acts.index, np.flatnonzero(keep))
    np.testing.assert_array_equal(acts.images, x.numpy()[keep])


# ---------------------------------------------- collect: leaves the model alone


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize(
    "cls,shape", [(DropoutMLP, (6,)), (ConvNet, (2, 8, 8)), (TokenNet, (4, 8))]
)
def test_hooks_removed_and_training_flag_restored(cls, shape, training):
    """Must hold: all hooks are removed and the training flag is restored."""
    model = _model(cls)
    x, y, _ = _planted(model, shape)
    model.train(training)
    assert _n_hooks(model) == 0
    collect(model, _batches(x, y), store_outputs=True)
    assert _n_hooks(model) == 0
    assert model.training is training
    assert all(m.training is training for m in model.modules())


def _loader_that_breaks(x, y):
    yield x[:5], y[:5]
    raise RuntimeError("loader broke")


@pytest.mark.parametrize("training", [True, False])
def test_hooks_removed_and_training_flag_restored_when_pass_raises(training):
    """Must hold: hooks are removed and the training flag restored also when the pass raises."""
    model = _model(DropoutMLP)
    x, y, _ = _planted(model, (6,), wrong=())
    model.train(training)
    with pytest.raises(RuntimeError, match="loader broke"):
        collect(model, _loader_that_breaks(x, y))
    assert _n_hooks(model) == 0
    assert model.training is training

    # a failure inside the forward pass (module called twice), on a model in the same mode
    twice = _model(TwiceNet)
    x2, y2, _ = _planted(twice, (6,))
    twice.train(training)
    with pytest.raises(RAISES):
        collect(twice, _batches(x2, y2))
    assert _n_hooks(twice) == 0
    assert twice.training is training


def test_pass_runs_in_eval_mode():
    """Design choice: the model is put in eval mode for the pass (dropout off), whatever its flag was."""
    model = _model(DropoutMLP)
    x, y, keep = _planted(model, (6,))  # planted in eval mode
    with torch.no_grad():
        expected = torch.relu(model.fc1(x)).numpy()[keep]  # no dropout
    model.train()
    acts = collect(model, _batches(x, y))
    np.testing.assert_array_equal(acts.index, np.flatnonzero(keep))
    np.testing.assert_allclose(_record(acts, "fc2").input, expected, rtol=1e-5, atol=1e-6)
    assert model.training


@pytest.mark.parametrize("cls,shape", [(MLP, (6,)), (ConvNet, (2, 8, 8)), (TokenNet, (4, 8))])
def test_parameters_and_forward_unchanged(cls, shape):
    """Must hold: the model's parameters and the result of model(x) are unchanged by a call."""
    model = _model(cls)
    x, y, _ = _planted(model, shape)
    state = _state(model)
    requires_grad = [p.requires_grad for p in model.parameters()]
    out_before = _scores(model, x).clone()
    collect(model, _batches(x, y), store_outputs=True)
    _assert_state_equal(model, state)
    assert [p.requires_grad for p in model.parameters()] == requires_grad
    assert torch.equal(_scores(model, x), out_before)


def test_attention_module_call_unchanged_after_collect():
    """Must hold (hooks removed): after a call the attention module no longer returns forced weights."""
    model = _model(TokenNet)
    x, y, _ = _planted(model, (4, 8))
    collect(model, _batches(x, y))
    with torch.no_grad():
        _, weights = model.attn(x, x, x, need_weights=False)
        _, averaged = model.attn(x, x, x, need_weights=True)
    assert weights is None
    assert averaged.shape == (20, 4, 4)  # head-averaged, the module's own default


# ------------------------------------------------------ collect: store_outputs


@pytest.mark.parametrize("cls,shape", [(MLP, (6,)), (ConvNet, (2, 8, 8)), (TokenNet, (4, 8))])
def test_stored_output_is_affine_map_of_input(cls, shape):
    """Must hold: with store_outputs=True, each Linear record with token None satisfies input @ weight.T + bias == output."""
    model = _model(cls)
    x, y, keep = _planted(model, shape)
    acts = collect(model, _batches(x, y), store_outputs=True)
    checked = 0
    for rec in acts.layers:
        module = dict(model.named_modules())[rec.module]
        if not isinstance(module, nn.Linear) or rec.token is not None:
            continue
        expected = rec.input @ rec.weight.T + module.bias.detach().numpy()
        assert rec.output is not None and rec.output.shape == (keep.sum(), module.out_features)
        np.testing.assert_allclose(rec.output, expected, rtol=1e-4, atol=1e-5)
        checked += 1
    assert checked >= 1
    # the last record's output is the model's scores for the kept stimuli
    np.testing.assert_allclose(
        acts.layers[-1].output, _scores(model, x).numpy()[keep], rtol=1e-4, atol=1e-5
    )


def test_stored_conv_output_is_the_convolution():
    """LayerRecord fields: output is the module's output for the kept stimuli (conv)."""
    model = _model(ConvNet)
    x, y, keep = _planted(model, (2, 8, 8))
    acts = collect(model, _batches(x, y), store_outputs=True)
    for name, out_shape in [("conv1", (4, 8, 8)), ("conv2", (4, 4, 4))]:
        rec = _record(acts, name)
        with torch.no_grad():
            expected = getattr(model, name)(torch.from_numpy(rec.input)).numpy()
        assert rec.output.shape == (keep.sum(), *out_shape)
        np.testing.assert_allclose(rec.output, expected, rtol=1e-4, atol=1e-5)


def test_outputs_not_stored_by_default():
    """Design choice: outputs are not stored by default."""
    model = _model(TokenNet)
    x, y, _ = _planted(model, (4, 8))
    acts = collect(model, _batches(x, y))
    assert all(rec.output is None for rec in acts.layers)


def test_select_on_collected_activations():
    """select Must hold on a real collection: rows idx of every record, index still the loader position."""
    model = _model(TokenNet)
    x, y, keep = _planted(model, (4, 8))
    acts = collect(model, _batches(x, y), store_outputs=True)
    idx = np.array([5, 0, 3])
    sub = acts.select(idx)
    _assert_rows(sub, acts, idx)
    np.testing.assert_array_equal(sub.index, np.flatnonzero(keep)[idx])
    np.testing.assert_array_equal(sub.images, x.numpy()[sub.index])
    assert dataclasses.is_dataclass(sub.layers[0])
