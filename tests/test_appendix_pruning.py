"""Tests for the pruning scripts of the appendix experiments (scripts/appendix/README.md says
what each experiment and each result is).

Units: scripts/appendix/summarize_prune_baselines.py (metrics, p_or_nan, load, table),
scripts/appendix/summarize_tau.py (prune_drops, layer_mean, nodes_with_paper_rank, table),
scripts/appendix/prune_baselines.py (test_batches, grad_scores, lrp_scores, class_scores,
to_scores, contrast_scores, bft_kstar_scores, class_rankings, read_full_tree, seed_tree,
run_replicate on a tiny model) and scripts/appendix/tau_sensitivity.py (unit_columns, align,
kept_fraction, purity_by_layer, recon_by_layer, tau_tree, prune, measure_tree on a tiny model).

The expected values come from sources other than the scripts:
- hand computations on small hand-made observations, nodes and trees (stated in the tests);
- references written here from the docstrings: the pruning metrics from arrays with np.interp,
  per-stimulus autograd for the Taylor score, closed-form LRP in numpy (LRP-0 / LRP-eps for
  dense layers, the sign-split z+ rule by loops over positions for conv layers), brute-force
  pruning of a tiny model;
- the committed bundle `appendix`, which was built from the stored JSONs with the two imported
  functions, and the arbor code of src (the tau gate).

The full experiments are not run here (hours); their check is the reproduction of the stored
JSONs. No test needs a checkpoint, a dataset or a GPU.
"""

import copy
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "appendix"))

import common  # noqa: E402
import prune_baselines as pb  # noqa: E402  (as a module: it defines a function `test_batches`)
import summarize_prune_baselines as spb  # noqa: E402
import summarize_tau as st  # noqa: E402
import tau_sensitivity as ts  # noqa: E402

from src.analysis.ablation import all_weight_keys, normalize_scores_per_layer  # noqa: E402
from src.core.arbors import compute_joint_arbors_normalized  # noqa: E402
from src.core.collect import collect  # noqa: E402
from src.core.trace import trace  # noqa: E402
from src.export import figdata  # noqa: E402
from src.io.models import SimpleMLP, SmallCNN  # noqa: E402
from src.pipeline.experiment import EXPERIMENTS  # noqa: E402
from src.types import BFTNode, BFTResult  # noqa: E402

RESULTS = REPO / "logs" / "results" / "appendix"
BASELINE_FILES = [
    "prune_baselines_mlp_even_odd",
    "prune_baselines_mlp_even_odd_perlayer",
    "prune_baselines_mlp_digit",
    "prune_baselines_mlp_digit_perlayer",
    "prune_baselines_cnn_cifar",
    "prune_baselines_cnn_cifar_perlayer",
]
MODELS = ["mlp_even_odd", "mlp_digit", "cnn_cifar"]
CPU = torch.device("cpu")


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    """One torch thread: the models here are tiny and the nodes are shared."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture
def repo_results(monkeypatch):
    """Read the results from the repo, whatever BFT_OUTPUT_DIR says outside the test."""
    monkeypatch.delenv("BFT_OUTPUT_DIR", raising=False)


@pytest.fixture
def out_dir(tmp_path, monkeypatch):
    """A check-run folder: results and caches go under tmp_path until the test ends."""
    monkeypatch.setenv("BFT_OUTPUT_DIR", str(tmp_path))  # restored at teardown
    common.use_output_dir(tmp_path)
    return tmp_path


def _stored(name):
    """A stored results JSON of the repo."""
    path = RESULTS / f"{name}.json"
    if not path.exists():
        pytest.skip(f"{path} is not in this checkout")
    return json.loads(path.read_text())


def _appendix_bundle():
    try:
        return figdata.load("appendix", root=figdata.FIGDATA_DIR)
    except FileNotFoundError:
        pytest.skip("the appendix bundle is not in this checkout")


def _assert_close_or_both_nan(got, want, **tol):
    if np.isnan(want):
        assert np.isnan(got)
    else:
        assert got == pytest.approx(want, **tol)


# ══ summarize_prune_baselines.metrics ═════════════════════════════════════════

HAND_FR = [0.001, 0.01, 0.1]
HAND_BASE = {"0": 0.8, "1": 0.9, "2": 0.5}
# the bystanders (classes 1 and 2, baseline mean 0.7) keep 1, 0.9 and 0.5 of their mean accuracy
# (0.7, 0.63, 0.35); at the last fraction the two classes drop by different factors (0.7 and
# 0.14), so the mean of the per-class ratios (0.42) is not the ratio of the means (0.5)
HAND_BYSTANDERS = [{"1": 0.9, "2": 0.5}, {"1": 0.81, "2": 0.45}, {"1": 0.63, "2": 0.07}]
# ranking -> the target's accuracy at the three fractions (baseline 0.8)
HAND_TARGET = {
    "mid": [0.8, 0.6, 0.2],  # kept 1, 0.75, 0.25: halved halfway between 0.01 and 0.1 (log)
    "quarter": [0.72, 0.48, 0.16],  # kept 0.9, 0.6, 0.2: halved a quarter of the way
    "first": [0.32, 0.24, 0.08],  # kept 0.4, 0.3, 0.1: halved at the first fraction already
    "exact": [0.8, 0.4, 0.2],  # kept 1, 0.5, 0.25: exactly halved at 0.01
    "never": [0.8, 0.72, 0.48],  # kept 1, 0.9, 0.6: never halved
}
HAND_EXPECTED = {
    "mid": dict(target=1 / 3, bystander=0.2, spec=2 / 15, rho50=10**-1.5, bys50=0.7),
    "quarter": dict(target=1.3 / 3, bystander=0.2, spec=0.7 / 3, rho50=10**-1.75, bys50=0.8),
    "first": dict(target=2.2 / 3, bystander=0.2, spec=1.6 / 3, rho50=0.001, bys50=1.0),
    "exact": dict(target=1.25 / 3, bystander=0.2, spec=0.65 / 3, rho50=0.01, bys50=0.9),
    "never": dict(target=0.5 / 3, bystander=0.2, spec=0.5 / 3 - 0.2, rho50=np.nan, bys50=np.nan),
}


def _observation(target, baseline, fractions, target_acc, bystander_acc):
    """An observation as the results JSON stores it (string keys).

    target_acc : {ranking: [accuracy of the target per fraction]}
    bystander_acc : [per fraction: {class: accuracy}], the same for every ranking
    """
    curves = {
        m: {str(f): {str(target): acc[i], **bystander_acc[i]} for i, f in enumerate(fractions)}
        for m, acc in target_acc.items()
    }
    return {"target_class": target, "baseline": dict(baseline), "curves": curves}


def _hand_observation():
    return _observation(0, HAND_BASE, HAND_FR, HAND_TARGET, HAND_BYSTANDERS)


def _ref_metrics(o, m, fr):
    """The metrics of the docstring from arrays; rho50 by walking the grid, np.interp in log10."""
    d = str(o["target_class"])
    others = [c for c in o["baseline"] if c != d]
    acc_t = np.array([o["curves"][m][str(f)][d] for f in fr])
    acc_b = np.array([[o["curves"][m][str(f)][c] for c in others] for f in fr]).mean(1)
    base_t = o["baseline"][d]
    base_b = np.mean([o["baseline"][c] for c in others])
    kept_t, kept_b = acc_t / base_t, acc_b / base_b
    logf = np.log10(fr)
    rho50 = bys50 = np.nan
    for i in range(len(fr)):
        if kept_t[i] > 0.5:
            continue
        if i == 0:
            rho50, bys50 = fr[0], kept_b[0]
        else:
            x = np.interp(0.5, [kept_t[i], kept_t[i - 1]], [logf[i], logf[i - 1]])
            rho50 = 10**x
            bys50 = np.interp(x, logf[i - 1 : i + 1], kept_b[i - 1 : i + 1])
        break
    target = np.mean((base_t - acc_t) / base_t)
    bystander = np.mean((base_b - acc_b) / base_b)
    return dict(
        target=target, bystander=bystander, spec=target - bystander, rho50=rho50, bys50=bys50
    )


@pytest.mark.parametrize("ranking", list(HAND_TARGET))
def test_metrics_hand_computed(ranking):
    """Key metric `prune_baselines_<model>`: target drop, bystander drop, specificity, rho50 (log
    interpolation, the first fraction when it already halves, NaN when none does) and the
    bystander accuracy kept there, on an observation computed by hand."""
    got = spb.metrics(_hand_observation(), ranking, HAND_FR)
    assert set(got) == set(spb.METRIC_KEYS)
    for key, want in HAND_EXPECTED[ranking].items():
        _assert_close_or_both_nan(got[key], want, rel=1e-12, abs=1e-12)


def test_metrics_reference_agrees_with_the_hand_values():
    """The reference used on the stored JSONs gives the hand-computed values too."""
    o = _hand_observation()
    for ranking, expected in HAND_EXPECTED.items():
        ref = _ref_metrics(o, ranking, HAND_FR)
        for key, want in expected.items():
            _assert_close_or_both_nan(ref[key], want, rel=1e-12, abs=1e-12)


def test_metrics_rho50_is_the_first_crossing_of_a_curve_that_recovers():
    """rho50 is the smallest fraction that halves the target accuracy: a curve that dips below
    one half, recovers and dips again is read at its first crossing."""
    fr = [0.001, 0.002, 0.005, 0.01]
    base = {"0": 1.0, "1": 1.0}
    bystanders = [{"1": 1.0}, {"1": 0.5}, {"1": 0.9}, {"1": 0.1}]
    o = _observation(0, base, fr, {"dip": [0.9, 0.4, 0.7, 0.3]}, bystanders)
    got = spb.metrics(o, "dip", fr)
    # kept goes 0.9 -> 0.4 between 0.001 and 0.002: one half is 0.8 of the way in log10
    assert got["rho50"] == pytest.approx(0.001 * 2**0.8, rel=1e-12)
    assert got["bys50"] == pytest.approx(1.0 + 0.8 * (0.5 - 1.0), rel=1e-12)


def test_metrics_no_drop_gives_zeros_and_nan_rho50():
    """Limit: a ranking that changes no accuracy has target = bystander = spec = 0, no rho50."""
    flat = {m: [HAND_BASE["0"]] * 3 for m in ("m",)}
    o = _observation(0, HAND_BASE, HAND_FR, flat, [{"1": 0.9, "2": 0.5}] * 3)
    got = spb.metrics(o, "m", HAND_FR)
    assert got["target"] == pytest.approx(0.0, abs=1e-15)
    assert got["bystander"] == pytest.approx(0.0, abs=1e-15)
    assert got["spec"] == pytest.approx(0.0, abs=1e-15)
    assert np.isnan(got["rho50"]) and np.isnan(got["bys50"])


def test_metrics_spec_is_target_minus_bystander_also_without_rho50():
    """spec = target - bystander stays finite when no fraction halves the target (rho50 NaN)."""
    got = spb.metrics(_hand_observation(), "never", HAND_FR)
    assert np.isfinite([got["target"], got["bystander"], got["spec"]]).all()
    assert got["spec"] == pytest.approx(got["target"] - got["bystander"], abs=1e-15)


def test_metrics_invariant_to_class_order_and_accuracy_scale():
    """Invariance: the metrics are relative to the baseline, so they do not depend on the order
    of the classes in the dicts, nor on a common factor on the target's accuracies (baseline
    and curve) or on the bystanders' accuracies."""
    o = _hand_observation()
    shuffled = {
        "target_class": 0,
        "baseline": {c: o["baseline"][c] for c in ("2", "0", "1")},
        "curves": {
            m: {f: {c: per[c] for c in ("1", "2", "0")} for f, per in curve.items()}
            for m, curve in o["curves"].items()
        },
    }
    scale = {"0": 0.5, "1": 0.25, "2": 0.25}
    scaled = {
        "target_class": 0,
        "baseline": {c: v * scale[c] for c, v in o["baseline"].items()},
        "curves": {
            m: {f: {c: v * scale[c] for c, v in per.items()} for f, per in curve.items()}
            for m, curve in o["curves"].items()
        },
    }
    for ranking in HAND_TARGET:
        want = spb.metrics(o, ranking, HAND_FR)
        for other in (shuffled, scaled):
            got = spb.metrics(other, ranking, HAND_FR)
            for key in spb.METRIC_KEYS:
                _assert_close_or_both_nan(got[key], want[key], rel=1e-12, abs=1e-12)


def test_metrics_reads_only_the_named_ranking():
    """A ranking's metrics do not depend on the other curves of the observation."""
    o = _hand_observation()
    alone = _observation(0, HAND_BASE, HAND_FR, {"mid": HAND_TARGET["mid"]}, HAND_BYSTANDERS)
    assert spb.metrics(o, "mid", HAND_FR) == spb.metrics(alone, "mid", HAND_FR)


@pytest.mark.parametrize("name", BASELINE_FILES)
def test_metrics_on_the_stored_results_equal_the_reference(name):
    """Every observation and ranking of the stored JSON: the metrics equal the reference
    computed here from arrays (NaN in the same places), spec is target - bystander, and rho50
    lies on the fraction grid's range."""
    R = _stored(name)
    fr = R["fractions"]
    n_nan = n_finite = 0
    for o in R["per_obs"]:
        assert set(o["curves"]) == set(R["methods"])
        for m in R["methods"]:
            got, ref = spb.metrics(o, m, fr), _ref_metrics(o, m, fr)
            for key in spb.METRIC_KEYS:
                _assert_close_or_both_nan(got[key], ref[key], rel=1e-10, abs=1e-12)
            assert got["spec"] == pytest.approx(got["target"] - got["bystander"], abs=1e-12)
            if np.isnan(got["rho50"]):
                n_nan += 1
            else:
                n_finite += 1
                assert fr[0] <= got["rho50"] <= fr[-1]
    assert n_finite > 0  # the comparison is not only NaN against NaN
    assert n_nan + n_finite == len(R["per_obs"]) * len(R["methods"])


@pytest.mark.parametrize("name", BASELINE_FILES)
def test_metrics_rho50_halves_the_stored_target_curves(name):
    """rho50 as the docstring of `metrics` defines it, on the stored curves: the relative target accuracy
    interpolated at rho50 (in log10 of the fraction) is one half, every smaller grid fraction
    keeps more than half, and rho50 is NaN exactly when no fraction halves the accuracy."""
    R = _stored(name)
    fr = np.array(R["fractions"])
    for o in R["per_obs"]:
        d = str(o["target_class"])
        for m in R["methods"]:
            kept = np.array([o["curves"][m][str(f)][d] for f in fr]) / o["baseline"][d]
            rho50 = spb.metrics(o, m, list(fr))["rho50"]
            assert np.isnan(rho50) == (kept.min() > 0.5)
            if np.isnan(rho50):
                continue
            assert (kept[fr < rho50 * (1 - 1e-9)] > 0.5).all()
            if rho50 > fr[0]:
                at_rho = np.interp(np.log10(rho50), np.log10(fr), kept)
                assert at_rho == pytest.approx(0.5, abs=1e-9)
            else:
                assert kept[0] <= 0.5


def test_metrics_class_agnostic_rankings_mirror_between_the_two_targets():
    """Two classes and a ranking shared by both targets (random, |W|): what is the target of one
    observation is the bystander of the other, so target and bystander swap and the
    specificities of a seed's two observations cancel."""
    R = _stored("prune_baselines_mlp_even_odd")
    fr = R["fractions"]
    by_seed = {}
    for o in R["per_obs"]:
        by_seed.setdefault(o["seed"], {})[o["target_class"]] = o
    assert len(by_seed) == 5
    for pair in by_seed.values():
        for m in ("random", "magnitude", "magnitude@global"):
            a, b = spb.metrics(pair[0], m, fr), spb.metrics(pair[1], m, fr)
            assert a["target"] == pytest.approx(b["bystander"], abs=1e-12)
            assert a["bystander"] == pytest.approx(b["target"], abs=1e-12)
            assert a["spec"] == pytest.approx(-b["spec"], abs=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_metrics_reproduce_the_committed_bundle(model):
    """Must hold: `build_appendix_bundle.py` rebuilds `appendix` from the stored JSONs. Its
    `baselines` section is the mean specificity per ranking, each baseline in the better of its
    two normalizations; the committed values follow from `metrics` on the stored JSON."""
    bundle = _appendix_bundle()["baselines"]
    R = _stored(f"prune_baselines_{model}")
    fr, obs = R["fractions"], R["per_obs"]

    def mean_spec(m):
        return np.mean([spb.metrics(o, m, fr)["spec"] for o in obs])

    want = [
        max(mean_spec(v) for v in (m, m + "@global") if v in R["methods"])
        for m in bundle["methods"]
    ]
    np.testing.assert_allclose(bundle[model], want, rtol=1e-6, atol=1e-7)  # stored as float32
    # BFT is among the rankings and is more class specific than random pruning
    assert want[bundle["methods"].index("bft")] > want[bundle["methods"].index("random")]


# ══ summarize_prune_baselines: p_or_nan, load, table ══════════════════════════


def test_p_or_nan_is_the_exact_wilcoxon_p():
    """p_or_nan: the paired Wilcoxon p-value (six pairs that all differ in one direction with
    distinct sizes: exact two-sided p = 2 / 2^6, the same in both directions)."""
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    b = a - np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert spb.p_or_nan(a, b) == pytest.approx(2 / 2**6)
    assert spb.p_or_nan(b, a) == pytest.approx(2 / 2**6)


def test_p_or_nan_is_nan_without_differences():
    """p_or_nan docstring: NaN when the test is undefined (every paired difference is 0)."""
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert np.isnan(spb.p_or_nan(a, a.copy()))


def test_p_or_nan_is_nan_when_every_difference_is_within_the_tie_tolerance():
    """p_or_nan docstring: NaN when no pair differs by more than TIE (1e-9, the tolerance of the
    table's count column); differences of 1e-12 on some observations, 0 on the others, are
    ties, in either direction."""
    assert spb.TIE == 1e-9
    a = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    b = a + np.array([1e-12, 0.0, -1e-12, 1e-12, 0.0, -1e-12])
    assert np.isnan(spb.p_or_nan(a, b))
    assert np.isnan(spb.p_or_nan(b, a))
    # just inside the tolerance on every pair is still a tie
    assert np.isnan(spb.p_or_nan(a, a + 0.5 * spb.TIE))


def test_p_or_nan_is_the_scipy_wilcoxon_p_once_one_pair_differs():
    """p_or_nan docstring: the paired Wilcoxon p-value once one pair differs by more than TIE:
    equal to scipy.stats.wilcoxon on the same input (the 1e-12 differences included)."""
    from scipy.stats import wilcoxon

    a = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    for big in (0.25, 1e-3, 10 * spb.TIE):
        b = a + np.array([1e-12, 0.0, -1e-12, 1e-12, 0.0, big])
        got = spb.p_or_nan(a, b)
        assert np.isfinite(got)
        assert got == pytest.approx(float(wilcoxon(a, b).pvalue))
    # several clear differences: the same p-value as scipy, in both argument orders
    b = a - np.array([0.03, 0.01, 0.05, 1e-12, 0.02, -0.04])
    assert spb.p_or_nan(a, b) == pytest.approx(float(wilcoxon(a, b).pvalue))
    assert spb.p_or_nan(b, a) == pytest.approx(float(wilcoxon(b, a).pvalue))


def test_p_or_nan_takes_lists_as_it_takes_arrays():
    """p_or_nan: plain lists give what the same values as arrays give (NaN for ties within TIE,
    the Wilcoxon p-value otherwise)."""
    a = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    ties = [x + d for x, d in zip(a, [1e-12, 0.0, -1e-12, 0.0, 1e-12, 0.0])]
    assert np.isnan(spb.p_or_nan(a, ties))
    b = [x - d for x, d in zip(a, [0.03, 0.01, 0.05, 0.06, 0.02, -0.04])]
    want = spb.p_or_nan(np.array(a), np.array(b))
    assert np.isfinite(want)
    assert spb.p_or_nan(a, b) == pytest.approx(want)
    # differences 0.03, 0.01, 0.05, 0.06, 0.02 positive and 0.04 negative: ranks 3,1,5,6,2 vs 4,
    # so the smaller rank sum is 4; the exact two-sided p is 2 * #{subsets of 1..6 with sum <= 4}
    # / 2^6 = 2 * 7 / 64 (sums 0, 1, 2, 3, 4 from {}, {1}, {2}, {3}, {1,2}, {4}, {1,3})
    assert spb.p_or_nan(a, b) == pytest.approx(2 * 7 / 64)


PLANTED_FR = [0.01, 0.1]
PLANTED_BASE = {"0": 0.9, "1": 0.8}


def _planted_results(kept, n_seeds=3, tags=("",)):
    """A results dict with two classes in which ranking m keeps the fractions kept[tag][m] =
    (target per fraction, bystander per fraction) of the baseline accuracy."""
    obs = []
    for seed in range(n_seeds):
        for d in (0, 1):
            other = str(1 - d)
            curves = {}
            for tag in tags:
                for m, (kt, kb) in kept[tag].items():
                    curves[m + tag] = {
                        str(f): {
                            str(d): PLANTED_BASE[str(d)] * kt[i],
                            other: PLANTED_BASE[other] * kb[i],
                        }
                        for i, f in enumerate(PLANTED_FR)
                    }
            obs.append(
                {"seed": seed, "target_class": d, "baseline": dict(PLANTED_BASE), "curves": curves}
            )
    return {"fractions": PLANTED_FR, "methods": list(obs[0]["curves"]), "per_obs": obs}


def _planted_kept(bft=(0.5, 0.0), strongest="magnitude@global", strongest_kept=(0.8, 0.6)):
    """Every ranking of a whole-network results file without effect, except BFT (bystanders
    untouched) and one planted baseline variant (bystanders untouched)."""
    stored = _stored("prune_baselines_mlp_even_odd")["methods"]
    kept = {m: ((1.0, 1.0), (1.0, 1.0)) for m in stored}
    kept["bft"] = (bft, (1.0, 1.0))
    kept[strongest] = (strongest_kept, (1.0, 1.0))
    return kept


def test_table_returns_the_metrics_per_observation_and_names_the_better_normalization(capsys):
    """table: {ranking: {metric: (n_obs,)}} equals the per-observation metrics (planted: BFT
    target drop 0.75, bystander 0; |W| ranked globally 0.3, 0; everything else 0), and the
    printed table reports a baseline in its better normalization (by mean specificity) and
    names the strongest baseline."""
    R = _planted_results({"": _planted_kept()})
    M = spb.table(R)
    out = capsys.readouterr().out
    assert set(M) == set(R["methods"])
    n_obs = len(R["per_obs"])
    for m in M:
        assert set(M[m]) == set(spb.METRIC_KEYS)
        assert all(v.shape == (n_obs,) for v in M[m].values())
    np.testing.assert_allclose(M["bft"]["target"], 0.75)
    np.testing.assert_allclose(M["bft"]["bystander"], 0.0, atol=1e-15)
    np.testing.assert_allclose(M["bft"]["spec"], 0.75)
    np.testing.assert_allclose(M["bft"]["rho50"], 0.01)  # halved at the first fraction
    np.testing.assert_allclose(M["magnitude@global"]["spec"], 0.3)
    np.testing.assert_allclose(M["magnitude"]["spec"], 0.0, atol=1e-15)
    assert np.isnan(M["magnitude"]["rho50"]).all()

    # cells are separated by " | " (a label such as "|W|" contains pipes itself)
    rows = {}
    for line in out.splitlines():
        if line.startswith("| ") and line.endswith(" |"):
            cells = [c.strip() for c in line[2:-2].split(" | ")]
            rows[cells[0]] = cells[1:]
    assert rows["|W|"][0] == "global"  # the better of the two normalizations
    assert rows["|W|"][1:4] == ["0.30", "0.00", "0.30"]
    assert rows["|W|"][6] == f"{n_obs}/{n_obs}"  # BFT is more specific in every observation
    assert rows["LRP"][0] == "layer"  # a tie keeps the layer normalization
    assert rows["LRP"][6] == f"{n_obs}/{n_obs}"
    assert rows["BFT"][1:4] == ["0.75", "0.00", "0.75"]
    assert rows["BFT"][4] == "1"  # rho50 in percent: halved at the first fraction, 1%
    assert "strongest baseline by specificity: magnitude@global (0.30 vs BFT 0.75)" in out


def test_table_selects_one_layer_pool_by_its_tag(capsys):
    """table(R, '/L<l>'): only the rankings of that layer's pool, named without the tag; the
    whole-network call skips every per-layer ranking."""
    base = {m: k for m, k in _planted_kept().items() if "@" not in m}
    layer0 = dict(base, bft=((0.5, 0.0), (1.0, 1.0)))
    layer1 = dict(base, bft=((1.0, 0.8), (1.0, 1.0)))
    R = _planted_results({"/L0": layer0, "/L1": layer1}, tags=("/L0", "/L1"))
    M0, M1 = spb.table(R, "/L0"), spb.table(R, "/L1")
    capsys.readouterr()
    assert set(M0) == set(M1) == set(base)
    np.testing.assert_allclose(M0["bft"]["spec"], 0.75)
    np.testing.assert_allclose(M1["bft"]["spec"], 0.1)

    whole = _planted_results({"": _planted_kept(), "/L0": layer0}, tags=("", "/L0"))
    M = spb.table(whole)
    capsys.readouterr()
    assert not any("/L" in m for m in M)
    assert set(M) == set(_planted_kept())


def test_load_reads_the_results_of_a_check_run_and_none_when_missing(out_dir, capsys):
    """load / summarize under --out: None (and "no results yet") when the model has no results
    file, the whole-network or the per-layer file when it is there."""
    assert spb.load("mlp_even_odd") is None
    spb.summarize("mlp_even_odd")
    assert "mlp_even_odd: no results yet" in capsys.readouterr().out

    folder = out_dir / "logs" / "results" / "appendix"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "prune_baselines_toy.json").write_text(json.dumps({"which": "whole"}))
    (folder / "prune_baselines_toy_perlayer.json").write_text(json.dumps({"which": "layers"}))
    assert spb.load("toy") == {"which": "whole"}
    assert spb.load("toy", per_layer=True) == {"which": "layers"}


# ══ summarize_tau ═════════════════════════════════════════════════════════════


def _hand_tau_run():
    """One seed with three classes, three targets and two fractions; drops computed by hand.

    target 0: mean accuracy (.3, .7, .5) -> drops (.6, .1, .1): target .6, bystanders .1
    target 1: mean accuracy (.8, .2, .4) -> drops (.1, .6, .2): target .6, bystanders .15
    target 2: mean accuracy (.9, .8, .1) -> drops (0, 0, .5):   target .5, bystanders 0
    """
    run = {"baseline": {"0": 0.9, "1": 0.8, "2": 0.6}}
    prune = [
        {
            "target_class": 0,
            "k_star": 1,
            "curve": {
                "0.1": {"0": 0.5, "1": 0.8, "2": 0.6},
                "0.2": {"0": 0.1, "1": 0.6, "2": 0.4},
            },
        },
        {
            "target_class": 1,
            "k_star": 0,
            "curve": {
                "0.1": {"0": 0.9, "1": 0.4, "2": 0.5},
                "0.2": {"0": 0.7, "1": 0.0, "2": 0.3},
            },
        },
        {
            "target_class": 2,
            "k_star": 2,
            "curve": {
                "0.1": {"0": 0.9, "1": 0.8, "2": 0.2},
                "0.2": {"0": 0.9, "1": 0.8, "2": 0.0},
            },
        },
    ]
    return run, {"prune": prune}


def _ref_prune_drops(run, res):
    """The two drops from an (n_fractions, n_classes) array per target class."""
    classes = sorted(run["baseline"])
    base = np.array([run["baseline"][c] for c in classes])
    tgt, bys = [], []
    for o in res["prune"]:
        acc = np.array([[per[c] for c in classes] for per in o["curve"].values()])
        drop = base - acc.mean(0)
        is_target = np.array([c == str(o["target_class"]) for c in classes])
        tgt.append(drop[is_target].item())
        bys.append(drop[~is_target].mean())
    return float(np.mean(tgt)), float(np.mean(bys))


def test_prune_drops_hand_computed():
    """Key metric `tau_sensitivity_<model>` (pruning drops): the target's accuracy drop and the
    mean drop of the other classes, averaged over the fraction grid and then over the target
    classes, on a run computed by hand."""
    run, res = _hand_tau_run()
    target, bystander = st.prune_drops(run, res)
    assert target == pytest.approx((0.6 + 0.6 + 0.5) / 3, abs=1e-12)
    assert bystander == pytest.approx((0.1 + 0.15 + 0.0) / 3, abs=1e-12)
    assert _ref_prune_drops(run, res) == pytest.approx((1.7 / 3, 0.25 / 3), abs=1e-12)


def test_prune_drops_zero_when_pruning_changes_nothing():
    """Limit: curves equal to the baseline give a target and a bystander drop of 0."""
    run, res = _hand_tau_run()
    for o in res["prune"]:
        o["curve"] = {f: dict(run["baseline"]) for f in o["curve"]}
    assert st.prune_drops(run, res) == pytest.approx((0.0, 0.0), abs=1e-15)


def test_prune_drops_invariant_to_the_order_of_targets_fractions_and_classes():
    """Invariance: the order of the target classes, of the fractions in a curve and of the
    classes in the dicts does not matter."""
    run, res = _hand_tau_run()
    want = st.prune_drops(run, res)
    shuffled_run = {"baseline": {c: run["baseline"][c] for c in ("2", "0", "1")}}
    shuffled = {
        "prune": [
            {
                "target_class": o["target_class"],
                "curve": {
                    f: {c: o["curve"][f][c] for c in ("1", "2", "0")} for f in ("0.2", "0.1")
                },
            }
            for o in reversed(res["prune"])
        ]
    }
    assert st.prune_drops(shuffled_run, shuffled) == pytest.approx(want, abs=1e-12)


def test_prune_drops_are_absolute_accuracy_differences():
    """The drops are accuracy differences, not relative to the baseline: one target whose
    accuracy falls from 0.5 to 0.25 on average has a target drop of 0.25."""
    run = {"baseline": {"0": 0.5, "1": 1.0}}
    curve = {"0.1": {"0": 0.3, "1": 0.9}, "0.2": {"0": 0.2, "1": 0.7}}
    target, bystander = st.prune_drops(run, {"prune": [{"target_class": 0, "curve": curve}]})
    assert target == pytest.approx(0.25, abs=1e-12)
    assert bystander == pytest.approx(0.2, abs=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_prune_drops_on_the_stored_results_equal_the_reference(model):
    """Every seed and tau of the stored sweep: prune_drops equals the reference computed here
    from arrays, and each run prunes every class once on the stored fraction grid."""
    R = _stored(f"tau_sensitivity_{model}")
    assert [float(t) for t in R["taus"]] == list(ts.TAUS)
    for run in R["runs"]:
        assert set(run["per_tau"]) == {str(t) for t in R["taus"]}
        for res in run["per_tau"].values():
            assert sorted(str(o["target_class"]) for o in res["prune"]) == sorted(run["baseline"])
            for o in res["prune"]:
                assert sorted(float(f) for f in o["curve"]) == R["fractions"]
            got = st.prune_drops(run, res)
            assert got == pytest.approx(_ref_prune_drops(run, res), abs=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_prune_drops_reproduce_the_committed_bundle(model):
    """Must hold: `build_appendix_bundle.py` rebuilds `appendix` from the stored JSONs. Its
    `tau` section holds the mean target and bystander drop over seeds per tau; the committed
    values follow from `prune_drops` on the stored JSON."""
    bundle = _appendix_bundle()["tau"][model]
    R = _stored(f"tau_sensitivity_{model}")
    np.testing.assert_allclose(bundle["taus"], R["taus"], rtol=1e-6)
    for i, key in enumerate(("target", "bystander")):
        want = [
            np.mean([st.prune_drops(run, run["per_tau"][str(t)])[i] for run in R["runs"]])
            for t in R["taus"]
        ]
        np.testing.assert_allclose(bundle[key], want, rtol=1e-6, atol=1e-7)  # float32


@pytest.mark.parametrize("model", MODELS)
def test_prune_drops_and_metrics_agree_on_the_same_curves(model):
    """The two summaries measure the same drops on different scales: on the BFT curves of the
    baselines file, read as a tau run, the absolute drops of prune_drops are the relative
    drops of metrics times the baseline accuracies (target; mean of the bystanders)."""
    R = _stored(f"prune_baselines_{model}")
    fr = R["fractions"]
    for seed in sorted({o["seed"] for o in R["per_obs"]}):
        obs = [o for o in R["per_obs"] if o["seed"] == seed]
        run = {"baseline": obs[0]["baseline"]}
        res = {
            "prune": [{"target_class": o["target_class"], "curve": o["curves"]["bft"]} for o in obs]
        }
        tgt, bys = [], []
        for o in obs:
            d = str(o["target_class"])
            m = spb.metrics(o, "bft", fr)
            tgt.append(m["target"] * o["baseline"][d])
            bys.append(m["bystander"] * np.mean([v for c, v in o["baseline"].items() if c != d]))
        assert st.prune_drops(run, res) == pytest.approx((np.mean(tgt), np.mean(bys)), abs=1e-12)


def test_layer_mean_and_nodes_with_paper_rank_hand_computed():
    """layer_mean: the mean of a key over the agreement rows of each layer; nodes_with_paper_rank:
    the fraction of a layer's aligned nodes whose K* equals the reference K*."""
    rows = [
        {"layer": 2, "ref_best_cos": 1.0, "k": 4, "k_ref": 4},
        {"layer": 1, "ref_best_cos": 0.8, "k": 3, "k_ref": 3},
        {"layer": 1, "ref_best_cos": 0.4, "k": 2, "k_ref": 3},
        {"layer": 0, "ref_best_cos": 0.9, "k": 5, "k_ref": 5},
        {"layer": 0, "ref_best_cos": 0.6, "k": 5, "k_ref": 4},
        {"layer": 0, "ref_best_cos": 0.3, "k": 2, "k_ref": 2},
        {"layer": 0, "ref_best_cos": 0.2, "k": 1, "k_ref": 6},
    ]
    assert st.layer_mean(rows, "ref_best_cos") == pytest.approx({2: 1.0, 1: 0.6, 0: 0.5})
    res = {"agreement": rows}
    assert st.nodes_with_paper_rank(res, 2) == pytest.approx(1.0)
    assert st.nodes_with_paper_rank(res, 1) == pytest.approx(0.5)
    assert st.nodes_with_paper_rank(res, 0) == pytest.approx(0.5)


def test_tau_load_reads_the_sweep_of_a_check_run(out_dir):
    """summarize_tau.load under --out: the sweep `tau_sensitivity_<model>.json` of the output
    folder (not the repo's), and FileNotFoundError when that folder has none."""
    with pytest.raises(FileNotFoundError):
        st.load("mlp_even_odd")
    run, res = _hand_tau_run()
    planted = {"taus": [0.5], "runs": [dict(run, per_tau={"0.5": res})]}
    folder = out_dir / "logs" / "results" / "appendix"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tau_sensitivity_toy.json").write_text(json.dumps(planted))
    loaded = st.load("toy")
    assert loaded == planted
    got = st.prune_drops(loaded["runs"][0], loaded["runs"][0]["per_tau"]["0.5"])
    assert got == pytest.approx((1.7 / 3, 0.25 / 3), abs=1e-12)


def test_tau_table_prints_the_pruning_rows_of_the_stored_sweep(repo_results, capsys):
    """summarize_tau.table on the stored even/odd sweep: one column per tau with the paper's tau
    marked, the pruning rows equal to the mean over seeds of the reference drops (specificity =
    target - bystander), and the random-pruning sentence equal to the mean drop over classes."""
    model = "mlp_even_odd"
    R = _stored(f"tau_sensitivity_{model}")
    if not (REPO / "logs" / "results" / f"nb09_{model}.json").exists():
        pytest.skip("the validation results the table reads its noise reference from are missing")
    st.table(model)
    out = capsys.readouterr().out
    rows = {}
    for line in out.splitlines():
        if line.startswith("| "):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            rows[cells[0]] = cells[1:]
    taus = [str(t) for t in R["taus"]]
    assert rows["measure"] == [f"τ = {t}" + (" (paper)" if t == "0.5" else "") for t in taus]

    drops = np.array(
        [[_ref_prune_drops(run, run["per_tau"][t]) for t in taus] for run in R["runs"]]
    )  # (seeds, taus, 2)
    mean_t, mean_b = drops[..., 0].mean(0), drops[..., 1].mean(0)
    assert rows["pruning: target drop"] == [f"{v:.2f}" for v in mean_t]
    assert rows["pruning: bystander drop"] == [f"{v:.2f}" for v in mean_b]
    assert rows["pruning: specificity"] == [f"{v:.2f}" for v in mean_t - mean_b]
    n_nodes = [np.mean([run["per_tau"][t]["n_nodes"] for run in R["runs"]]) for t in taus]
    assert rows["nodes in tree"] == [f"{v:.0f}" for v in n_nodes]

    random_drop = np.mean(
        [
            np.mean(
                [
                    run["baseline"][c] - np.mean([per[c] for per in run["random"].values()])
                    for c in run["baseline"]
                ]
            )
            for run in R["runs"]
        ]
    )
    assert f"drops every class by {random_drop:.2f}." in out


# ══ prune_baselines: constants, files ═════════════════════════════════════════


def test_fraction_grids_and_trace_settings_are_the_stored_and_published_ones():
    """Must hold: the scripts write the stored JSONs' keys and numbers. The fraction grids are
    those of the stored files, five random draws, and the seeds 1 to 4 of the even/odd MLP are
    traced with the settings of the experiment's own tree."""
    assert list(pb.FRACTIONS) == _stored("prune_baselines_mlp_even_odd")["fractions"]
    assert list(pb.FRACTIONS) == _stored("prune_baselines_cnn_cifar_perlayer")["fractions"]
    assert list(pb.CNN_FRACTIONS) == _stored("prune_baselines_cnn_cifar")["fractions"]
    assert pb.N_RANDOM == _stored("prune_baselines_mlp_even_odd")["n_random"] == 5
    assert {name: list(seeds) for name, seeds in pb.SEEDS.items()} == {
        "mlp_even_odd": [0, 1, 2, 3, 4],
        "mlp_digit": [0],
        "cnn_cifar": [0],
    }
    published = dict(EXPERIMENTS["mlp_even_odd"].trace)
    published.pop("factorization_params")
    assert {k: v if isinstance(v, (str, float)) else list(v) for k, v in published.items()} == {
        k: v if isinstance(v, (str, float)) else list(v) for k, v in pb.EVEN_ODD_TRACE.items()
    }


def test_tau_settings_are_the_published_trees_and_the_stored_grid():
    """Key metric `tau_sensitivity_<model>` and its settings: tau in {0, .25, .5, .7, .9};
    every other trace setting at its published value (the MLPs: the experiment's own k_max,
    branches and tau; the CNN: the full tree with branches [1, 1, 1, 1, 14], tau 0); the
    causal reconstruction with top_m=2000, sw_floor=0.5."""
    assert ts.TAUS == (0.0, 0.25, 0.5, 0.7, 0.9)
    assert ts.VALIDATE == dict(top_m=2000, sw_floor=0.5)
    for name in ("mlp_even_odd", "mlp_digit"):
        published, here = EXPERIMENTS[name].trace, ts.SETTINGS[name]
        assert list(here["trace"]["k_max"]) == list(published["k_max"])
        assert list(here["trace"]["n_branches"]) == list(published["n_branches"])
        assert here["tau"] == published["stimulus_threshold"]
        assert here["tau"] == _stored(f"tau_sensitivity_{name}")["paper_tau"]
    assert list(ts.SETTINGS["mlp_even_odd"]["seeds"]) == [0, 1, 2, 3, 4]
    cnn = ts.SETTINGS["cnn_cifar"]
    assert cnn["trace"]["n_branches"] == [1, 1, 1, 1, 14]
    assert list(cnn["trace"]["k_max"]) == list(EXPERIMENTS["cnn_cifar"].trace["k_max"])
    assert cnn["tau"] == _stored("tau_sensitivity_cnn_cifar")["paper_tau"] == 0.0
    assert list(pb.FRACTIONS) == _stored("tau_sensitivity_cnn_cifar")["fractions"]


def test_test_batches_cover_the_test_set_in_order():
    """test_batches: the whole test set as (x, y) batches of at most 1000, in order, on the
    device; an exact multiple gives no empty batch, an empty set no batch."""
    X = torch.arange(2350 * 3, dtype=torch.float32).reshape(2350, 3)
    y = torch.arange(2350)
    batches = pb.test_batches(X, y, CPU)
    assert [len(b[1]) for b in batches] == [1000, 1000, 350]
    assert all(len(x) == len(t) for x, t in batches)
    assert torch.equal(torch.cat([x for x, _ in batches]), X)
    assert torch.equal(torch.cat([t for _, t in batches]), y)
    assert all(x.device == CPU and t.device == CPU for x, t in batches)
    assert [len(b[1]) for b in pb.test_batches(X[:2000], y[:2000], CPU)] == [1000, 1000]
    assert pb.test_batches(X[:0], y[:0], CPU) == []


def test_read_full_tree_returns_the_tree_and_targets_of_the_cache_dict(out_dir):
    """`cnn_full_tree.pkl` is the dict {tree, images, targets, layer_names} under
    data/cache/appendix/; read_full_tree returns its tree and its targets."""
    targets = np.array([3, 1, 4, 1, 5])
    stored = {
        "tree": {"a planted": "tree"},
        "images": np.zeros((5, 2)),
        "targets": targets,
        "layer_names": ["features.0", "classifier"],
    }
    folder = out_dir / "data" / "cache" / "appendix"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "cnn_full_tree.pkl", "wb") as f:
        pickle.dump(stored, f)
    tree, got_targets = pb.read_full_tree()
    assert tree == {"a planted": "tree"}
    np.testing.assert_array_equal(got_targets, targets)


def test_read_full_tree_raises_when_the_cache_is_missing(out_dir):
    """read_full_tree: FileNotFoundError that names the script to run when the file is missing."""
    with pytest.raises(FileNotFoundError, match="cnn_full_tree.py"):
        pb.read_full_tree()


def test_seed_tree_refuses_models_without_replicate_seeds(out_dir):
    """seed_tree: only the even/odd MLP has replicate seeds; another model raises ValueError."""
    with pytest.raises(ValueError, match="mlp_digit"):
        pb.seed_tree("mlp_digit", 1, acts=None)


def test_tau_tree_of_the_cnn_at_the_paper_tau_is_the_reference_tree(out_dir):
    """tau_tree: the CNN's paper-tau tree is the reference tree itself (nothing is retraced)."""
    reference = object()
    R = SimpleNamespace(tree=reference, acts=None, model=None)
    assert ts.tau_tree("cnn_cifar", 0, R, 0.0) is reference
    assert not list((out_dir / "data").rglob("*.pkl")) if (out_dir / "data").exists() else True


# ══ prune_baselines: weight scores on tiny models ═════════════════════════════

MLP_NAMES = ["layers.1", "layers.3", "layers.5"]


def _randomize(model, seed, scale=1.0):
    """Random parameters from a private generator (the global torch RNG is left alone)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64) * scale)
    return model


def _tiny_mlp(activation=nn.Sigmoid, seed=0, dtype=torch.float64):
    """A 5-4-3-2 SimpleMLP with random weights and biases, in eval mode."""
    model = SimpleMLP(input_dim=5, hidden_dims=(4, 3), output_dim=2, activation=activation)
    return _randomize(model.to(dtype), seed).eval()


def _replicate(model, logits, names, images=None, targets=None, tree=None, batches=()):
    return pb.Replicate(
        model=model,
        logits=logits,
        tree=tree,
        label_transform=None,
        batches=list(batches),
        acts=None,
        images=images,
        targets=targets,
        layer_names=list(names),
        device=CPU,
    )


def _mlp_replicate(model, **fields):
    return _replicate(model, model.layers[:-1], MLP_NAMES, **fields)


def _stimuli(n, dim=5, seed=0, dtype=torch.float64):
    return torch.tensor(np.random.default_rng(seed).normal(size=(n, dim)), dtype=dtype)


def _mlp_forward(model, x):
    """Numpy forward pass of a SimpleMLP: (input of every Linear, its pre-activation, weights)."""
    linear = [m for m in model.layers if isinstance(m, nn.Linear)]
    act = next(m for m in model.layers if isinstance(m, (nn.Sigmoid, nn.ReLU)))
    a = x.detach().numpy().astype(np.float64)
    inputs, preacts, weights = [], [], []
    for i, m in enumerate(linear):
        W = m.weight.detach().numpy().astype(np.float64)
        z = a @ W.T + m.bias.detach().numpy().astype(np.float64)
        inputs.append(a)
        preacts.append(z)
        weights.append(W)
        if i < len(linear) - 1:
            a = 1 / (1 + np.exp(-z)) if isinstance(act, nn.Sigmoid) else np.maximum(z, 0)
    return inputs, preacts, weights


def _ref_taylor(R, x, cls):
    """|W| times the sum over stimuli of |dz_cls/dW|, one autograd call per stimulus."""
    mods = [R.model.get_submodule(n) for n in R.layer_names]
    total = [torch.zeros_like(m.weight) for m in mods]
    for n in range(len(x)):
        grads = torch.autograd.grad(R.logits(x[n : n + 1])[0, cls], [m.weight for m in mods])
        for t, g in zip(total, grads):
            t += g.abs()
    return [(m.weight.detach().abs() * t).flatten(1).numpy() for m, t in zip(mods, total)]


@pytest.mark.parametrize("activation", [nn.Sigmoid, nn.ReLU])
@pytest.mark.parametrize("cls", [0, 1])
def test_grad_scores_of_an_mlp_equal_the_definitions(activation, cls):
    """wxa = sum over stimuli of |W_ij a_j| and taylor = sum over stimuli of |W_ij dz_cls/dW_ij|
    (the module's definitions, as sums), against a numpy forward pass and one autograd call per
    stimulus."""
    model = _tiny_mlp(activation)
    R = _mlp_replicate(model)
    x = _stimuli(11)
    wxa, taylor = pb.grad_scores(R, x, cls)
    inputs, _, weights = _mlp_forward(model, x)
    ref_taylor = _ref_taylor(R, x, cls)
    assert len(wxa) == len(taylor) == 3
    for layer in range(3):
        want = np.abs(weights[layer][None] * inputs[layer][:, None, :]).sum(0)
        np.testing.assert_allclose(wxa[layer].numpy(), want, rtol=1e-10)
        np.testing.assert_allclose(taylor[layer].numpy(), ref_taylor[layer], rtol=1e-9, atol=1e-13)
    # the weights into the other logit do not move the target logit
    np.testing.assert_array_equal(taylor[2].numpy()[1 - cls], 0.0)
    assert (taylor[2].numpy()[cls] > 0).all()


def test_grad_scores_do_not_depend_on_the_chunk_size_and_add_over_stimuli():
    """The scores are sums over the stimuli: the chunk size does not matter, and the scores of
    two sets of stimuli add up to those of their union."""
    model = _tiny_mlp()
    R = _mlp_replicate(model)
    x = _stimuli(10)
    whole = pb.grad_scores(R, x, 1)
    chunked = pb.grad_scores(R, x, 1, chunk=3)
    first, second = pb.grad_scores(R, x[:4], 1), pb.grad_scores(R, x[4:], 1)
    for kind in range(2):
        for layer in range(3):
            np.testing.assert_allclose(whole[kind][layer], chunked[kind][layer], rtol=1e-10)
            np.testing.assert_allclose(
                whole[kind][layer], first[kind][layer] + second[kind][layer], rtol=1e-10
            )


def test_grad_scores_leave_no_hooks_and_no_gradients_behind():
    """grad_scores removes its hooks: a later forward pass of the model records nothing."""
    model = _tiny_mlp()
    R = _mlp_replicate(model)
    pb.grad_scores(R, _stimuli(4), 0)
    assert all(len(m._forward_hooks) == 0 for m in model.modules())


def _conv_net():
    """Conv (2 -> 3 channels, 3x3, stride 2, padding 1) on 5x5 inputs, ReLU, Linear to 2 logits."""
    model = nn.Sequential(
        nn.Conv2d(2, 3, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(27, 2)
    )
    return _randomize(model.double(), 3).eval()


def test_grad_scores_of_a_conv_layer_sum_over_positions():
    """Conv layers: a weight's wxa is |W| times the sum of |a| over the stimuli and over the
    positions the weight is applied at (stride and padding included), its taylor |W| times the
    summed per-stimulus |dz/dW|; shapes are (C_out, C_in * kH * kW)."""
    model = _conv_net()
    R = _replicate(model, model, ["0", "3"])
    x = torch.tensor(np.random.default_rng(1).normal(size=(6, 2, 5, 5)))
    wxa, taylor = pb.grad_scores(R, x, 1)
    ref_taylor = _ref_taylor(R, x, 1)

    W = model[0].weight.detach().numpy()
    padded = np.pad(np.abs(x.numpy()), ((0, 0), (0, 0), (1, 1), (1, 1)))
    reach = np.zeros((2, 3, 3))  # summed |a| a kernel entry sees, per input channel and offset
    for h in range(3):
        for w in range(3):
            reach += padded[:, :, 2 * h : 2 * h + 3, 2 * w : 2 * w + 3].sum(0)
    want = (np.abs(W) * reach[None]).reshape(3, 18)
    assert wxa[0].shape == taylor[0].shape == (3, 18)
    np.testing.assert_allclose(wxa[0].numpy(), want, rtol=1e-10)
    np.testing.assert_allclose(taylor[0].numpy(), ref_taylor[0], rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(taylor[1].numpy(), ref_taylor[1], rtol=1e-9, atol=1e-13)


def _ref_lrp_mlp(model, x, cls, eps_rel):
    """Edge relevance of a dense chain in closed form: R_{i<-j} = a_j W_ij R_i / (z_i + eps
    sign z_i), eps = 0 at the output layer and eps_rel times the standard deviation of the
    layer's pre-activations (sample std over the batch and the units) in the hidden layers."""
    inputs, preacts, weights = _mlp_forward(model, x)
    rel = np.zeros_like(preacts[-1])
    rel[:, cls] = preacts[-1][:, cls]
    edges = []
    for layer in reversed(range(len(weights))):
        z, a, W = preacts[layer], inputs[layer], weights[layer]
        eps = 0.0 if layer == len(weights) - 1 else eps_rel * z.std(ddof=1)
        q = rel / (z + eps * np.where(z >= 0, 1.0, -1.0))
        edges.insert(0, W * (q.T @ a))
        rel = a * (q @ W)
    return edges


@pytest.mark.parametrize("activation", [nn.Sigmoid, nn.ReLU])
@pytest.mark.parametrize("eps_rel", [0.0, 0.25])
def test_lrp_scores_of_an_mlp_equal_the_closed_form(activation, eps_rel):
    """LRP of the target logit (not of the softmax output): LRP-0 at the output layer, LRP-eps
    with eps = eps_rel * std(z) in the hidden dense layers, activations pass relevance; summed
    over the stimuli. Against the closed form in numpy."""
    model = _tiny_mlp(activation, seed=1)
    R = _mlp_replicate(model)
    x = _stimuli(9, seed=2)
    got = pb.lrp_scores(R, x, 1, eps_rel=eps_rel)
    want = _ref_lrp_mlp(model, x, 1, eps_rel)
    assert len(got) == 3
    for layer in range(3):
        assert got[layer].shape == want[layer].shape
        np.testing.assert_allclose(got[layer].numpy(), want[layer], rtol=1e-6, atol=1e-9)


def test_lrp_scores_default_is_eps_a_quarter_of_the_std():
    """The module's rule: eps = 0.25 std z in the hidden dense layers is the default."""
    model = _tiny_mlp(seed=1)
    R = _mlp_replicate(model)
    x = _stimuli(9, seed=2)
    default, quarter = pb.lrp_scores(R, x, 0), pb.lrp_scores(R, x, 0, eps_rel=0.25)
    for a, b in zip(default, quarter):
        np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_lrp_output_layer_relevance_is_the_contribution_to_the_target_logit():
    """LRP-0 at the output layer: the edge j -> target logit carries its contribution a_j W_cj
    (summed over stimuli), the edges into the other logits carry nothing, for any eps."""
    model = _tiny_mlp(seed=4)
    R = _mlp_replicate(model)
    x = _stimuli(7, seed=5)
    inputs, _, weights = _mlp_forward(model, x)
    for eps_rel in (0.0, 0.25, 1.0):
        top = pb.lrp_scores(R, x, 0, eps_rel=eps_rel)[2].numpy()
        np.testing.assert_allclose(top[0], weights[2][0] * inputs[2].sum(0), rtol=1e-6)
        np.testing.assert_array_equal(top[1], 0.0)


def test_lrp_conserves_the_logit_without_biases_and_shrinks_with_eps():
    """Conservation: with zero biases and eps = 0 the edge relevances of every layer sum to the
    summed target logit; with eps > 0 the hidden layers absorb relevance (ReLU chain with
    positive relevance: the sums shrink), the output layer does not."""
    model = _tiny_mlp(nn.ReLU, seed=6)
    with torch.no_grad():
        for m in model.layers:
            if isinstance(m, nn.Linear):
                m.bias.zero_()
    R = _mlp_replicate(model)
    x = _stimuli(8, seed=7)
    logit = float(R.logits(x)[:, 0].sum())
    exact = pb.lrp_scores(R, x, 0, eps_rel=0.0)
    for edges in exact:
        assert float(edges.sum()) == pytest.approx(logit, rel=1e-6)
    damped = pb.lrp_scores(R, x, 0, eps_rel=0.25)
    assert float(damped[2].sum()) == pytest.approx(logit, rel=1e-6)
    assert not np.allclose(damped[0].numpy(), exact[0].numpy(), rtol=1e-3)


def test_lrp_scores_follow_the_order_of_the_layer_names():
    """The list is indexed by R.layer_names: naming the layers in another order permutes it."""
    model = _tiny_mlp(seed=1)
    x = _stimuli(5, seed=2)
    forward = pb.lrp_scores(_mlp_replicate(model), x, 1)
    names = ["layers.5", "layers.1", "layers.3"]
    permuted = pb.lrp_scores(_replicate(model, model.layers[:-1], names), x, 1)
    for i, j in enumerate((2, 0, 1)):
        np.testing.assert_array_equal(permuted[i].numpy(), forward[j].numpy())


def test_lrp_chain_refuses_a_module_without_a_rule():
    """A module the LRP pass has no rule for raises TypeError instead of being skipped."""
    model = SimpleNamespace(
        layers=nn.Sequential(nn.Linear(3, 2), nn.Dropout(), nn.Linear(2, 2), nn.Softmax(dim=-1))
    )
    with pytest.raises(TypeError, match="no LRP rule"):
        pb._lrp_chain(model)


CNN_NAMES = ["features.0", "features.4", "classifier"]


def _tiny_cnn(zero_bias=False):
    """SmallCNN with two blocks (3 -> 4 -> 5 channels) and a global-pool head of 3 classes, with
    random weights and random BatchNorm statistics, in eval mode (float64)."""
    model = _randomize(SmallCNN(channels=(4, 5), n_classes=3, global_pool=True).double(), 8)
    g = torch.Generator().manual_seed(9)
    for m in model.features:
        if isinstance(m, nn.BatchNorm2d):
            n = m.num_features
            m.running_mean.copy_(torch.randn(n, generator=g, dtype=torch.float64) * 0.5)
            m.running_var.copy_(torch.rand(n, generator=g, dtype=torch.float64) + 0.5)
            with torch.no_grad():
                m.weight.copy_(torch.rand(n, generator=g, dtype=torch.float64) + 0.5)
                # positive shifts keep a good share of the units active
                m.bias.copy_(torch.rand(n, generator=g, dtype=torch.float64))
    if zero_bias:
        with torch.no_grad():
            model.classifier.bias.zero_()
    return model.eval()


def _patches(a):
    """(n, H, W, C, 3, 3) input patches of a 3x3 convolution with stride 1 and padding 1."""
    n, C, H, W = a.shape
    padded = np.pad(a, ((0, 0), (0, 0), (1, 1), (1, 1)))
    out = np.empty((n, H, W, C, 3, 3))
    for h in range(H):
        for w in range(W):
            out[:, h, w] = padded[:, :, h : h + 3, w : w + 3]
    return out


def _ref_lrp_cnn(model, x, cls):
    """LRP of a SmallCNN with a global-pool head, by loops in numpy.

    Classifier: LRP-0. Average pooling: proportional to the input. Max pooling: all relevance
    to the window's maximum. Conv + BatchNorm folded into one conv, z+ rule with the sign split
    (positive inputs through positive weights, negative inputs through negative weights, no
    bias). Returns the edge relevances [conv1, conv2, classifier], each (n_out, n_in_flat), and
    the logits.
    """
    mods = list(model.features)
    a = x.numpy()
    blocks = []
    # forward
    for i in range(0, len(mods), 4):
        conv, bn = mods[i], mods[i + 1]
        scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().numpy()
        W = conv.weight.detach().numpy() * scale[:, None, None, None]
        shift = bn.bias.detach().numpy() - bn.running_mean.numpy() * scale
        P = _patches(a)
        z = np.einsum("nhwckl,ockl->nohw", P, W) + shift[None, :, None, None]
        r = np.maximum(z, 0)
        n, C, H, Wd = r.shape
        windows = r.reshape(n, C, H // 2, 2, Wd // 2, 2).transpose(0, 1, 2, 4, 3, 5)
        windows = windows.reshape(n, C, H // 2, Wd // 2, 4)
        blocks.append((P, W, r.shape, windows))
        a = windows.max(-1)
    pooled = a  # (n, C, h, w)
    g = pooled.mean((2, 3))
    Wc = model.classifier.weight.detach().numpy()
    logits = g @ Wc.T + model.classifier.bias.detach().numpy()

    # backward
    edges_classifier = np.zeros_like(Wc)
    edges_classifier[cls] = Wc[cls] * g.sum(0)
    rel = g * Wc[cls][None]  # relevance of the pooled channels
    total = pooled.sum((2, 3), keepdims=True)
    rel = np.where(total > 0, pooled / np.where(total > 0, total, 1.0), 0.0) * rel[:, :, None, None]
    edges = []
    for P, W, shape, windows in reversed(blocks):
        n, C, H, Wd = shape
        # max pooling: the relevance of a window goes to its maximum
        winner = np.zeros_like(windows)
        np.put_along_axis(winner, windows.argmax(-1)[..., None], 1.0, axis=-1)
        rel = (winner * rel[..., None]).reshape(n, C, H // 2, Wd // 2, 2, 2)
        rel = rel.transpose(0, 1, 2, 4, 3, 5).reshape(n, C, H, Wd)
        # conv: z+ with the sign split
        contrib = (
            np.maximum(P, 0)[:, :, :, None] * np.maximum(W, 0)[None, None, None]
            + np.minimum(P, 0)[:, :, :, None] * np.minimum(W, 0)[None, None, None]
        )  # (n, H, W, O, C_in, 3, 3)
        z = contrib.sum((4, 5, 6))
        share = np.where(z > 0, rel.transpose(0, 2, 3, 1) / np.where(z > 0, z, 1.0), 0.0)
        message = contrib * share[..., None, None, None]
        edges.insert(0, message.sum((0, 1, 2)).reshape(W.shape[0], -1))
        into = message.sum(3)  # (n, H, W, C_in, 3, 3)
        rel_in = np.zeros((n, P.shape[3], H + 2, Wd + 2))
        for h in range(H):
            for w in range(Wd):
                rel_in[:, :, h : h + 3, w : w + 3] += into[:, h, w]
        rel = rel_in[:, :, 1:-1, 1:-1]
    return edges + [edges_classifier], logits


def _cnn_stimuli(n=4):
    return torch.tensor(np.random.default_rng(11).normal(size=(n, 3, 8, 8)))


def test_lrp_scores_of_a_cnn_equal_the_rules_computed_by_loops():
    """LRP in conv nets (the module's rules): z+ with the sign split in conv layers with
    Conv+BN canonized, max-pool winner-take-all, average pooling proportional, LRP-0 at the
    output layer. Against a numpy reference that loops over positions."""
    model = _tiny_cnn()
    x = _cnn_stimuli()
    R = _replicate(model, model, CNN_NAMES)
    want, logits = _ref_lrp_cnn(model, x, 2)
    np.testing.assert_allclose(logits, model(x).detach().numpy(), rtol=1e-9, atol=1e-12)
    got = pb.lrp_scores(R, x, 2)
    assert [tuple(e.shape) for e in got] == [(4, 27), (5, 36), (3, 5)]
    for layer in range(3):
        assert np.abs(want[layer]).max() > 1e-3  # relevance reaches the layer
        np.testing.assert_allclose(got[layer].numpy(), want[layer], rtol=1e-5, atol=1e-8)


def test_lrp_of_a_cnn_conserves_the_logit_of_the_real_model():
    """Conservation through conv, BatchNorm, ReLU, max pooling and average pooling: without a
    classifier bias the edge relevances of every traced layer sum to the summed target logit of
    the model itself (so the Conv+BN folding reproduces the model's forward pass)."""
    model = _tiny_cnn(zero_bias=True)
    x = _cnn_stimuli(5)
    R = _replicate(model, model, CNN_NAMES)
    for cls in range(3):
        logit = float(model(x)[:, cls].sum())
        for edges in pb.lrp_scores(R, x, cls):
            assert float(edges.sum()) == pytest.approx(logit, rel=1e-5, abs=1e-7)


def test_lrp_conv_relevance_is_nonnegative_for_positive_class_evidence():
    """The z+ rule splits by sign, so every conv edge carries relevance of the sign of the
    relevance that reaches its output: with one positive classifier row all of it is >= 0."""
    model = _tiny_cnn(zero_bias=True)
    with torch.no_grad():
        model.classifier.weight[1] = model.classifier.weight[1].abs()
    R = _replicate(model, model, CNN_NAMES)
    conv1, conv2, _ = pb.lrp_scores(R, _cnn_stimuli(), 1)
    assert float(conv1.min()) >= -1e-12 and float(conv2.min()) >= -1e-12
    assert float(conv1.max()) > 0 and float(conv2.max()) > 0


def test_class_scores_are_the_class_means_of_each_class_own_logit():
    """class_scores: per method and class c the mean over the traced class-c stimuli of the
    score for logit c. wxa and Taylor against the definitions, LRP at the output layer against
    the mean contribution a_j W_cj to logit c (rows of the other logits 0)."""
    model = _tiny_mlp(seed=12, dtype=torch.float32)
    images = np.random.default_rng(13).normal(size=(17, 5)).astype(np.float32)
    targets = np.array([0] * 6 + [1] * 11)
    R = _mlp_replicate(model, images=images, targets=targets)
    S = pb.class_scores(R)
    assert set(S) == {"wxa", "taylor", "lrp"}
    for c in (0, 1):
        x = torch.tensor(images[targets == c])
        inputs, _, weights = _mlp_forward(model, x)
        ref_taylor = _ref_taylor(R, x, c)
        for m in S:
            assert len(S[m]) == 2 and len(S[m][c]) == 3
        for layer in range(3):
            want = np.abs(weights[layer][None] * inputs[layer][:, None, :]).mean(0)
            np.testing.assert_allclose(S["wxa"][c][layer], want, rtol=1e-4, atol=1e-6)
            np.testing.assert_allclose(
                S["taylor"][c][layer], ref_taylor[layer] / len(x), rtol=1e-4, atol=1e-6
            )
            assert S["lrp"][c][layer].shape == weights[layer].shape
        np.testing.assert_allclose(
            S["lrp"][c][2][c], weights[2][c] * inputs[2].mean(0), rtol=1e-4, atol=1e-6
        )
        np.testing.assert_array_equal(S["lrp"][c][2][1 - c], 0.0)


# ══ prune_baselines: score dicts and rankings ═════════════════════════════════


def _layer_arrays(seed=0):
    """Scores of two layers, (3, 2) then (2, 3), with distinct values."""
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(3, 2)), rng.normal(size=(2, 3))]


def _keys(shapes=((3, 2), (2, 3))):
    return [
        (layer, i, j) for layer, (n, m) in enumerate(shapes) for i in range(n) for j in range(m)
    ]


def test_to_scores_global_keeps_the_raw_score_of_every_weight():
    """norm 'global': the score of weight (layer, i, j) is the array entry [i, j] of the layer."""
    arrs = _layer_arrays()
    scores = pb.to_scores(arrs, _keys(), "global")
    assert set(scores) == set(_keys())
    for layer, i, j in _keys():
        assert scores[(layer, i, j)] == arrs[layer][i, j]
        assert isinstance(scores[(layer, i, j)], float)


def test_to_scores_layer_is_the_min_max_of_each_layer():
    """norm 'layer': each layer is min-max normalized on its own (hand values), a constant
    layer becomes 0."""
    arrs = [np.array([[2.0, 4.0], [10.0, 6.0]]), np.array([[-1.0, -3.0]]), np.full((1, 2), 7.0)]
    keys = _keys(((2, 2), (1, 2), (1, 2)))
    scores = pb.to_scores(arrs, keys, "layer")
    want = [0.0, 0.25, 1.0, 0.5, 1.0, 0.0, 0.0, 0.0]
    assert [scores[k] for k in keys] == pytest.approx(want, abs=1e-15)


def test_to_scores_layer_is_invariant_to_gain_and_offset_and_matches_the_bft_normalization():
    """norm 'layer' is BFT's per-layer min-max: it ignores a positive gain and an offset per
    layer, and equals normalize_scores_per_layer applied to the raw scores."""
    arrs = _layer_arrays(1)
    keys = _keys()
    layer = pb.to_scores(arrs, keys, "layer")
    moved = pb.to_scores([3.0 * arrs[0] + 5.0, 0.01 * arrs[1] - 2.0], keys, "layer")
    assert [moved[k] for k in keys] == pytest.approx([layer[k] for k in keys], abs=1e-12)
    reference = normalize_scores_per_layer(pb.to_scores(arrs, keys, "global"))
    assert [reference[k] for k in keys] == pytest.approx([layer[k] for k in keys], abs=1e-12)
    for li in range(2):
        values = [v for k, v in layer.items() if k[0] == li]
        assert min(values) == 0.0 and max(values) == 1.0


def test_to_scores_addresses_the_weight_the_pruning_zeroes():
    """The keys of all_weight_keys and the (n_out, n_in_flat) score arrays address the same
    weights, conv kernels included: the weight's own flattened values as scores come back
    under the key that ablation uses for that weight."""
    model = _conv_net()
    names = ["0", "3"]
    keys = all_weight_keys(model, names)
    flat = [model.get_submodule(n).weight.detach().flatten(1).numpy() for n in names]
    scores = pb.to_scores(flat, keys, "global")
    assert len(scores) == 3 * 18 + 2 * 27
    conv, dense = model[0].weight.detach().numpy(), model[3].weight.detach().numpy()
    for layer, i, j in keys:
        if layer == 0:
            want = conv[i, j // 9, (j % 9) // 3, j % 3]
        else:
            want = dense[i, j]
        assert scores[(layer, i, j)] == want


def test_contrast_scores_subtract_the_mean_of_the_other_classes():
    """*_ctr: class d's scores minus the mean of the other classes' scores, per layer (hand
    values for three classes); the contrasts of all classes sum to zero."""
    per_class = [
        [np.array([[1.0, 2.0]]), np.array([[10.0]])],
        [np.array([[3.0, 0.0]]), np.array([[20.0]])],
        [np.array([[5.0, 4.0]]), np.array([[60.0]])],
    ]
    c0 = pb.contrast_scores(per_class, 0)
    np.testing.assert_allclose(c0[0], [[1.0 - 4.0, 2.0 - 2.0]])
    np.testing.assert_allclose(c0[1], [[10.0 - 40.0]])
    c2 = pb.contrast_scores(per_class, 2)
    np.testing.assert_allclose(c2[0], [[5.0 - 2.0, 4.0 - 1.0]])
    np.testing.assert_allclose(c2[1], [[60.0 - 15.0]])
    total = [sum(pb.contrast_scores(per_class, d)[layer] for d in range(3)) for layer in range(2)]
    np.testing.assert_allclose(total[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(total[1], 0.0, atol=1e-12)


def test_contrast_scores_of_two_classes_are_antisymmetric():
    """Two classes: the contrast is own minus other, so the two classes' contrasts are opposite."""
    per_class = [_layer_arrays(2), _layer_arrays(3)]
    c0, c1 = pb.contrast_scores(per_class, 0), pb.contrast_scores(per_class, 1)
    for layer in range(2):
        np.testing.assert_allclose(c0[layer], per_class[0][layer] - per_class[1][layer])
        np.testing.assert_allclose(c0[layer], -c1[layer])


def _node(layer, path, cf, img=None, lambdas=None, sw=None, tau=0.0, children=(), weight=None):
    """A hand-built fc node; only the fields a test reads are meaningful."""
    k = cf.shape[1]
    return BFTNode(
        layer_idx=layer,
        layer_name=f"layer{layer}",
        layer_type="fc",
        path=tuple(path),
        weight=np.zeros((1, cf.shape[0])) if weight is None else weight,
        img_factors=np.zeros((1, k)) if img is None else img,
        connection_factors=cf,
        lambdas=np.ones(k) if lambdas is None else lambdas,
        stimulus_weights=sw,
        stimulus_threshold=tau,
        children=list(children),
    )


PLANTED_TARGETS = np.array([0, 0, 0, 0, 1, 1, 1, 1])


def _planted_class_tree():
    """A two-layer tree (layer 1: 2x3 weights, layer 0: 3x2) with three root factors.

    Root factor 2 loads on class 0, factor 0 on class 1, factor 1 on both. The children are
    stored in the order of the factors (2, 0, 1), so a child's position is not its factor. The
    child of factor k has its largest first-column entry at weight (k, 1) of layer 0.
    """
    rng = np.random.default_rng(5)
    img = np.full((8, 3), 0.05)
    img[:4, 2] = 1.0
    img[4:, 0] = 1.0
    img[:, 1] = 0.6
    children = []
    for k in (2, 0, 1):
        cf = rng.random((6, 2)) * 0.1
        cf[2 * k + 1, 0] = 1.0 + k
        children.append(_node(0, (k,), cf, weight=np.zeros((3, 2))))
    root_cf = rng.random((6, 3)) + 0.1
    root = _node(1, (), root_cf, img=img, children=children, weight=np.zeros((2, 3)))
    tree = BFTResult(
        root=root, images=np.zeros((8, 1)), targets=PLANTED_TARGETS, confidences=np.ones(8)
    )
    return tree, root_cf, {c.factor_idx: c.connection_factors for c in children}


def test_bft_kstar_scores_follow_only_the_target_factor():
    """bft_kstar: the path of the root factor k* alone. The root layer is scored by the k*
    column of the root's connection factors, the layer below by the child traced from factor
    k* (found by its factor, not by its position in the list)."""
    tree, root_cf, child_cf = _planted_class_tree()
    for k_star in (0, 1, 2):
        scores = pb.bft_kstar_scores(tree, {"k_star": k_star})
        assert set(scores) == set(_keys(((3, 2), (2, 3))))
        top = root_cf[:, k_star].reshape(2, 3)
        low = child_cf[k_star][:, 0].reshape(3, 2)
        for layer, i, j in scores:
            want = top[i, j] if layer == 1 else low[i, j]
            assert scores[(layer, i, j)] == pytest.approx(want, abs=1e-15)
        assert max((k for k in scores if k[0] == 0), key=scores.get) == (0, k_star, 1)


def _planted_class_scores(seed=0):
    """{method: [per class: [layer 0 (3, 2), layer 1 (2, 3)]]} with distinct random values."""
    rng = np.random.default_rng(seed)
    return {
        m: [[rng.random((3, 2)), rng.random((2, 3))] for _ in range(2)] for m in pb.CLASS_METHODS
    }


@pytest.mark.parametrize("d, k_star", [(0, 2), (1, 0)])
def test_class_rankings_name_and_fill_every_ranking_of_a_target(d, k_star):
    """class_rankings: BFT, its k* variant and, per baseline, the class's own score and its
    contrast, each per-layer normalized (`<m>`) and raw (`<m>@global`), under the names the
    stored JSON uses; the BFT circuit is the planted class factor."""
    tree, _, _ = _planted_class_tree()
    S = _planted_class_scores()
    keys = _keys()
    R = SimpleNamespace(tree=tree, targets=PLANTED_TARGETS)
    rank, info = pb.class_rankings(R, S, d, keys, ("layer", "global"))

    stored = _stored("prune_baselines_mlp_even_odd")["methods"]
    assert set(rank) == {m for m in stored if not m.startswith(("random", "magnitude"))}
    assert info["k_star"] == k_star and info["is_selective"]
    assert all(set(scores) == set(keys) for scores in rank.values())

    other = 1 - d
    for m in pb.CLASS_METHODS:
        for layer, i, j in keys:
            own = S[m][d][layer][i, j]
            assert rank[m + "@global"][(layer, i, j)] == pytest.approx(own, abs=1e-15)
            assert rank[m + "_ctr@global"][(layer, i, j)] == pytest.approx(
                own - S[m][other][layer][i, j], abs=1e-15
            )
        for name, arrs in (
            (m, S[m][d]),
            (m + "_ctr", [a - b for a, b in zip(*_own_other(S[m], d))]),
        ):
            for layer in range(2):
                a = arrs[layer]
                want = (a - a.min()) / (a.max() - a.min())
                got = np.array(
                    [
                        [rank[name][(layer, i, j)] for j in range(a.shape[1])]
                        for i in range(a.shape[0])
                    ]
                )
                np.testing.assert_allclose(got, want, atol=1e-12)

    # BFT and its variant are per-layer min-max normalized; the variant follows factor k*
    for name in ("bft", "bft_kstar"):
        for layer in range(2):
            values = [v for k, v in rank[name].items() if k[0] == layer]
            assert min(values) == pytest.approx(0.0, abs=1e-15)
            assert max(values) == pytest.approx(1.0, abs=1e-15)
    assert max((k for k in keys if k[0] == 0), key=rank["bft_kstar"].get) == (0, k_star, 1)
    assert max((k for k in keys if k[0] == 0), key=rank["bft"].get) == (0, k_star, 1)


def _own_other(per_class, d):
    return per_class[d], per_class[1 - d]


def test_class_rankings_per_layer_runs_only_the_layer_normalization():
    """With the per-layer protocol's norms=('layer',) no `@global` ranking is produced."""
    tree, _, _ = _planted_class_tree()
    R = SimpleNamespace(tree=tree, targets=PLANTED_TARGETS)
    rank, _ = pb.class_rankings(R, _planted_class_scores(), 0, _keys(), ("layer",))
    assert set(rank) == {
        "bft",
        "bft_kstar",
        "wxa",
        "wxa_ctr",
        "taylor",
        "taylor_ctr",
        "lrp",
        "lrp_ctr",
    }


# ══ tau_sensitivity: measures on hand-built nodes and trees ═══════════════════


def test_unit_columns_normalizes_every_column_and_keeps_its_direction():
    """unit_columns: every column has norm 1 and its direction; a positive gain per column does
    not change the result; a zero column stays zero (no NaN)."""
    M = np.array([[3.0, 0.0, 1.0], [4.0, 0.0, -1.0]])
    U = ts.unit_columns(M)
    np.testing.assert_allclose(U[:, 0], [0.6, 0.8], atol=1e-10)
    np.testing.assert_allclose(U[:, 2], [2**-0.5, -(2**-0.5)], atol=1e-10)
    np.testing.assert_array_equal(U[:, 1], 0.0)
    np.testing.assert_allclose(ts.unit_columns(M * np.array([5.0, 1.0, 0.01])), U, atol=1e-9)
    rng = np.random.default_rng(0)
    np.testing.assert_allclose(np.linalg.norm(ts.unit_columns(rng.random((7, 4))), axis=0), 1.0)


def _reference_tree(rng, n_features=12, k=3, k_child=2):
    """A reference root with k factors and one child per factor (random positive factors)."""
    children = [_node(0, (f,), rng.random((n_features, k_child)) + 0.01) for f in range(k)]
    return _node(1, (), rng.random((n_features, k)) + 0.01, children=children)


def test_align_pairs_permuted_and_rescaled_factors_and_follows_them_to_the_children():
    """align: factors are matched by connection-factor cosine (Hungarian), whatever their order
    and scale, and a child is paired with the reference child traced from the matched
    reference factor. A tree whose root factors are a rescaled permutation of the reference's,
    with the children relabeled along, agrees with cosine 1 at every node."""
    rng = np.random.default_rng(0)
    ref = _reference_tree(rng)
    perm = [2, 0, 1]  # factor k of the retraced root is the reference factor perm[k]
    gains = np.array([0.1, 7.0, 2.0])
    children = [
        _node(0, (k,), ref.children[perm[k]].connection_factors[:, ::-1] * 3.0)
        for k in (1, 2, 0)  # stored in another order than their factors
    ]
    node = _node(1, (), ref.connection_factors[:, perm] * gains, children=children)
    rows = []
    ts.align(ref, node, rows)
    assert len(rows) == 4
    assert rows[0] == {
        "layer": 1,
        "path": [],
        "k_ref": 3,
        "k": 3,
        "matched_cos": pytest.approx(1.0, abs=1e-9),
        "ref_best_cos": pytest.approx(1.0, abs=1e-9),
    }
    assert sorted(tuple(r["path"]) for r in rows[1:]) == [(0,), (1,), (2,)]  # the reference's paths
    for r in rows[1:]:
        assert r["layer"] == 0 and r["k"] == r["k_ref"] == 2
        assert r["matched_cos"] == pytest.approx(1.0, abs=1e-9)
        assert r["ref_best_cos"] == pytest.approx(1.0, abs=1e-9)
    json.dumps(rows)  # plain numbers and lists, as the results JSON needs


def test_align_of_a_tree_with_itself_is_perfect_and_children_by_position_would_not_be():
    """Limit: a tree against itself gives cosine 1 everywhere; pairing the children of the
    permuted tree by their own factor index instead of the matched one would not (the children
    of different factors are different)."""
    rng = np.random.default_rng(1)
    ref = _reference_tree(rng)
    rows = []
    ts.align(ref, ref, rows)
    assert [r["matched_cos"] for r in rows] == pytest.approx([1.0] * 4, abs=1e-9)
    cos = ts.unit_columns(ref.children[0].connection_factors).T @ ts.unit_columns(
        ref.children[1].connection_factors
    )
    assert cos.max() < 0.99  # the planted children are distinguishable


def test_align_hand_computed_cosines_with_a_missing_factor():
    """align on hand-made factors: reference e1, e2, e3; the retraced node has e1 and
    (e2 + e3) / sqrt(2). Matched cosine = mean(1, 1/sqrt 2), best match per reference factor =
    mean(1, 1/sqrt 2, 1/sqrt 2); K* 2 against the reference's 3. Only children of matched
    factors that exist on both sides are aligned."""
    eye = np.eye(4)[:, :3]
    ref_children = [_node(0, (f,), np.eye(4)[:, [f]]) for f in range(3)]
    ref = _node(1, (), eye, children=ref_children)
    merged = np.stack([eye[:, 0], (eye[:, 1] + eye[:, 2]) / np.sqrt(2)], 1)
    # the child of factor 0 exists (identical to the reference's), factor 1 has no child
    node = _node(1, (), merged, children=[_node(0, (0,), 5.0 * np.eye(4)[:, [0]])])
    rows = []
    ts.align(ref, node, rows)
    assert rows[0]["k_ref"] == 3 and rows[0]["k"] == 2
    assert rows[0]["matched_cos"] == pytest.approx((1 + 2**-0.5) / 2, abs=1e-9)
    assert rows[0]["ref_best_cos"] == pytest.approx((1 + 2 * 2**-0.5) / 3, abs=1e-9)
    assert len(rows) == 2
    assert rows[1]["path"] == [0] and rows[1]["matched_cos"] == pytest.approx(1.0, abs=1e-9)


def _gate_node(sw, tau):
    return _node(
        0, (0,), np.ones((2, 1)), sw=None if sw is None else np.asarray(sw, float), tau=tau
    )


def test_kept_fraction_hand_computed():
    """kept: the fraction of the population a node factorizes. The root (weights 1) keeps all;
    tau = 0 keeps the stimuli with a positive weight; tau > 0 also drops the stimuli below the
    tau-quantile of the weights, and keeps those tied with it."""
    assert ts.kept_fraction(_gate_node(None, 0.5)) == 1.0
    assert ts.kept_fraction(_gate_node(np.ones(10), 0.9)) == 1.0
    sw = [0.0, 0.0, 1, 2, 3, 4, 5, 6, 7, 8]
    assert ts.kept_fraction(_gate_node(sw, 0.0)) == pytest.approx(0.8)
    assert ts.kept_fraction(_gate_node(sw, 0.5)) == pytest.approx(0.5)  # quantile 3.5
    assert ts.kept_fraction(_gate_node(sw, 0.9)) == pytest.approx(0.1)  # quantile 7.1
    # ties at the cutoff are kept: the median of these weights is 0.5
    ties = [0.2] * 3 + [0.5] * 5 + [0.9] * 2
    assert ts.kept_fraction(_gate_node(ties, 0.5)) == pytest.approx(0.7)
    # more than half of the weights are 0: the quantile is 0 and only the positive ones remain
    sparse = [0.0] * 7 + [0.3, 0.6, 0.9]
    assert ts.kept_fraction(_gate_node(sparse, 0.5)) == pytest.approx(0.3)


@pytest.mark.parametrize("tau", ts.TAUS)
def test_kept_fraction_counts_the_rows_the_arbor_keeps(tau):
    """kept is what the trace factorizes: the share of stimuli whose row of the weighted, gated
    arbor (compute_joint_arbors_normalized at the same tau) is not zero, for weights with
    zeros and ties."""
    rng = np.random.default_rng(int(tau * 100))
    n = 200
    sw = np.round(rng.random(n), 1)  # eleven distinct values: many ties, some zeros
    W = rng.normal(size=(3, 4))
    X = rng.random((n, 4)) + 0.1
    arbor = compute_joint_arbors_normalized(W, X, sw, stimulus_threshold=tau)
    want = np.any(arbor != 0, axis=1).mean()
    assert 0 < want < 1
    assert ts.kept_fraction(_gate_node(sw, tau)) == pytest.approx(want, abs=1e-12)


PURITY_LABELS = np.array([3, 3, 3, 3, 8, 8])


def _purity_tree():
    """A hand-built tree on six stimuli of two classes (four of class 3, two of class 8).

    root (layer 1), lambdas (3, 1):
      factor 0 loads on class 3 only            -> class means (1, 0), purity 1
      factor 1 loads on every stimulus equally  -> class means (1, 1), purity 0.5
      layer value = 0.75 * 1 + 0.25 * 0.5 = 0.875
    layer 0, node A, lambdas (10): loadings 2 on class 3, 6 on class 8 -> purity 0.75
    layer 0, node B, lambdas (1, 3): factor 0 only on class 8 -> 1; factor 1 with class means
      (1, 1) -> 0.5
      layer value = mean over the two nodes of (0.75) and (0.25 * 1 + 0.75 * 0.5) = 0.6875
    """
    root_img = np.array([[1, 1], [1, 1], [1, 1], [1, 1], [0, 1], [0, 1]], float)
    a_img = np.array([[2], [2], [2], [2], [6], [6]], float)
    b_img = np.array([[0, 4], [0, 0], [0, 0], [0, 0], [1, 1], [3, 1]], float)
    cf1, cf2 = np.ones((2, 1)), np.ones((2, 2))
    a = _node(0, (0,), cf1, img=a_img, lambdas=np.array([10.0]))
    b = _node(0, (1,), cf2, img=b_img, lambdas=np.array([1.0, 3.0]))
    root = _node(1, (), cf2, img=root_img, lambdas=np.array([3.0, 1.0]), children=[a, b])
    return BFTResult(
        root=root, images=np.zeros((6, 1)), targets=PURITY_LABELS, confidences=np.ones(6)
    )


def test_purity_by_layer_hand_computed():
    """purity: per layer the lambda-weighted mean over factors of the largest class share of
    the factor's mean loading per class (class means, so unequal class sizes do not matter),
    keyed by the layer as a string."""
    got = ts.purity_by_layer(_purity_tree(), PURITY_LABELS)
    assert set(got) == {"1", "0"}
    assert got["1"] == pytest.approx(0.875, abs=1e-9)
    assert got["0"] == pytest.approx(0.6875, abs=1e-9)
    assert all(isinstance(v, float) for v in got.values())


def test_purity_by_layer_invariances():
    """Invariance: the purity does not change when the stimuli are permuted (loadings and
    labels together), when a factor's loadings are rescaled, or when one node's lambdas are
    rescaled (each node's lambdas are normalized on their own)."""
    want = ts.purity_by_layer(_purity_tree(), PURITY_LABELS)
    perm = np.array([4, 0, 5, 2, 1, 3])
    tree = _purity_tree()
    for node in tree.nodes():
        node.img_factors = node.img_factors[perm] * np.arange(2, 2 + node.img_factors.shape[1])
    tree.root.children[1].lambdas = tree.root.children[1].lambdas * 1000.0
    got = ts.purity_by_layer(tree, PURITY_LABELS[perm])
    assert got == pytest.approx(want, abs=1e-9)


def test_purity_by_layer_limits():
    """Limits: factors that each load on one class give purity 1; a factor with the same mean
    loading in each of C classes gives 1 / C."""
    labels = np.array([0, 0, 1, 1, 2, 2, 2])
    pure = np.zeros((7, 3))
    pure[labels == 0, 0], pure[labels == 1, 1], pure[labels == 2, 2] = 1.0, 2.0, 0.5
    flat = np.ones((7, 2))
    for img, want in ((pure, 1.0), (flat, 1 / 3)):
        root = _node(
            0, (), np.ones((2, img.shape[1])), img=img, lambdas=np.arange(1.0, img.shape[1] + 1)
        )
        tree = BFTResult(root=root, images=np.zeros((7, 1)), targets=labels, confidences=np.ones(7))
        assert ts.purity_by_layer(tree, labels) == {"0": pytest.approx(want, abs=1e-9)}


def test_recon_by_layer_is_the_layer_median_of_the_preactivation_measures():
    """recon: per layer the median over its nodes of the pre-activation R^2 (plain and
    weighted), None for a tree without causal reconstruction (the CNN)."""
    tree = _purity_tree()
    assert ts.recon_by_layer(tree) is None

    def validation(r2, r2_weighted):
        return {
            "preact_r2": r2,
            "preact_r2_weighted": r2_weighted,
            "loss_ratio_all": 1.5,
            "loss_ratio_floored": 1.2,
            "abs_ce_gap": 0.1,
            "n_eval": 6,
        }

    extra = _node(0, (2,), np.ones((2, 1)), img=np.ones((6, 1)))
    tree.root.children.append(extra)
    tree.root.recon_validation = validation(0.95, 0.9)
    for node, (r2, r2w) in zip(tree.root.children, [(0.2, 0.1), (0.9, 0.3), (0.5, 0.8)]):
        node.recon_validation = validation(r2, r2w)
    got = ts.recon_by_layer(tree)
    assert {str(k): v for k, v in got.items()} == {
        "1": {"preact_r2": pytest.approx(0.95), "preact_r2_weighted": pytest.approx(0.9)},
        "0": {"preact_r2": pytest.approx(0.5), "preact_r2_weighted": pytest.approx(0.3)},
    }
    stored = _stored("tau_sensitivity_mlp_even_odd")["runs"][0]["per_tau"]["0.5"]["recon"]
    assert all(set(v) == {"preact_r2", "preact_r2_weighted"} for v in stored.values())
    assert all(isinstance(k, str) for k in json.loads(json.dumps(got)))


# ══ the sweeps on a tiny model: run_replicate, prune, measure_tree ════════════

TINY_FRACTIONS = (0.05, 0.1, 0.2, 0.5)  # of 80 weights: 4, 8, 16 and 40 weights
TINY_SHAPES = ((6, 8), (4, 6), (2, 4))


@pytest.fixture(scope="module")
def tiny():
    """A random 8-6-4-2 sigmoid MLP, a test set it classifies with some errors, the traced
    population of its correct stimuli and a small circuit tree (root with two branches)."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model = SimpleMLP(input_dim=8, hidden_dims=(6, 4), output_dim=2, activation=nn.Sigmoid)
    model = _randomize(model, 21, scale=2.0).eval()
    rng = np.random.default_rng(22)
    X = torch.tensor(rng.normal(size=(240, 8)), dtype=torch.float32)
    with torch.no_grad():
        # center the logit gap so that the model predicts both classes about equally often
        z = model.layers[:-1](X)
        model.layers[-2].bias[1] -= (z[:, 1] - z[:, 0]).median()
        y = model(X)[0].argmax(1)
    flip = torch.tensor(rng.random(240) < 0.1)
    y = torch.where(flip, 1 - y, y)  # the model is wrong on a tenth of the test set
    loader = [(X[i : i + 60], y[i : i + 60]) for i in range(0, 240, 60)]
    acts = collect(model, loader, only_correct=True)
    assert min(np.bincount(acts.targets.astype(int), minlength=2)) >= 30
    tree = trace(
        acts,
        k_max=3,
        k_fixed=[3, 3, 2],
        n_branches=[1, 2, 2],
        stimulus_threshold=0.5,
        weighting="img_selectivity",
    )
    R = pb.Replicate(
        model=model,
        logits=model.layers[:-1],
        tree=tree,
        label_transform=None,
        batches=pb.test_batches(X, y, CPU),
        acts=acts,
        images=acts.images,
        targets=acts.targets.astype(int),
        layer_names=[rec.module for rec in acts.layers],
        device=CPU,
    )
    torch.set_num_threads(n_threads)
    return SimpleNamespace(R=R, X=X, y=y.numpy(), model=model, acts=acts, tree=tree)


@pytest.fixture(scope="module")
def tiny_obs(tiny):
    """The whole-network sweeps of the tiny replicate (seed 3) and its progress lines."""
    lines = []
    np.random.seed(12345)  # the sweep must seed the global RNG itself
    obs = pb.run_replicate(tiny.R, 3, TINY_FRACTIONS, lines.append)
    return obs, lines


def _accuracy_with_zeroed(tiny, masks):
    """Per-class test accuracy of the tiny model with the masked weights set to zero."""
    pruned = copy.deepcopy(tiny.model)
    with torch.no_grad():
        for name, mask in zip(MLP_NAMES, masks):
            pruned.get_submodule(name).weight[torch.as_tensor(mask)] = 0.0
        pred = pruned(tiny.X)[0].argmax(1).numpy()
    return {c: float((pred[tiny.y == c] == c).mean()) for c in (0, 1)}


def _top_masks(arrs, n, pool=None):
    """Boolean masks of the n largest scores among the layers of the pool (all by default)."""
    flat = np.concatenate(
        [
            a.ravel() if pool is None or layer in pool else np.full(a.size, -np.inf)
            for layer, a in enumerate(arrs)
        ]
    )
    top = np.zeros(flat.size, bool)
    top[np.argsort(flat)[::-1][:n]] = True
    bounds = np.cumsum([0] + [a.size for a in arrs])
    return [top[bounds[i] : bounds[i + 1]].reshape(a.shape) for i, a in enumerate(arrs)]


def _minmax(a):
    return (a - a.min()) / (a.max() - a.min())


def _abs_weights(tiny):
    return [tiny.model.get_submodule(n).weight.detach().abs().numpy() for n in MLP_NAMES]


def _assert_curve(curve, tiny, arrs, pool=None, fractions=TINY_FRACTIONS):
    """A stored curve equals brute-force pruning of the top fraction of the pool by `arrs`."""
    n_pool = sum(a.size for layer, a in enumerate(arrs) if pool is None or layer in pool)
    for f in fractions:
        n = f * n_pool
        assert n == pytest.approx(round(n), abs=1e-9)  # no rounding convention involved
        want = _accuracy_with_zeroed(tiny, _top_masks(arrs, int(round(n)), pool))
        assert curve[f] == pytest.approx(want, abs=1e-12)


@pytest.mark.slow
def test_run_replicate_writes_one_observation_per_class_with_the_stored_keys(tiny, tiny_obs):
    """Must hold: each script's JSON has the keys of the stored one. One observation per target
    class with the stored observation's keys, the stored file's rankings in its order, the
    baseline equal to the model's per-class test accuracy, and curves that survive the JSON
    round trip into `metrics`."""
    obs, lines = tiny_obs
    stored = _stored("prune_baselines_mlp_even_odd")
    assert [o["target_class"] for o in obs] == [0, 1]
    assert all(o["seed"] == 3 for o in obs)
    assert len(lines) == 2 and "seed 3 class 0" in lines[0] and "seed 3 class 1" in lines[1]
    with torch.no_grad():
        pred = tiny.model(tiny.X)[0].argmax(1).numpy()
    accuracy = {c: float((pred[tiny.y == c] == c).mean()) for c in (0, 1)}
    assert 0.8 < min(accuracy.values()) and max(accuracy.values()) < 1.0
    for o in obs:
        assert set(o) == set(stored["per_obs"][0])
        assert list(o["curves"]) == stored["methods"]
        assert set(o["bft_info"]) == set(stored["per_obs"][0]["bft_info"])
        assert o["baseline"] == pytest.approx(accuracy, abs=1e-12)
        for curve in o["curves"].values():
            assert list(curve) == list(TINY_FRACTIONS)
            assert all(set(per) == {0, 1} for per in curve.values())

    loaded = json.loads(json.dumps(obs))
    assert set(loaded[0]["curves"]["bft"]) == {str(f) for f in TINY_FRACTIONS}
    for o in loaded:
        for m in stored["methods"]:
            got, ref = spb.metrics(o, m, list(TINY_FRACTIONS)), _ref_metrics(o, m, TINY_FRACTIONS)
            for key in spb.METRIC_KEYS:
                _assert_close_or_both_nan(got[key], ref[key], rel=1e-10, abs=1e-12)


@pytest.mark.slow
def test_run_replicate_magnitude_curves_equal_brute_force_pruning(tiny, tiny_obs):
    """The paper's protocol: zero the top fraction of all prunable weights by the ranking and
    score the per-class test accuracy. |W| ranked globally and with the per-layer min-max,
    against pruning the tiny model by hand; the class-agnostic curves are shared by the
    targets."""
    obs, _ = tiny_obs
    W = _abs_weights(tiny)
    assert [w.shape for w in W] == list(TINY_SHAPES)
    _assert_curve(obs[0]["curves"]["magnitude@global"], tiny, W)
    _assert_curve(obs[0]["curves"]["magnitude"], tiny, [_minmax(w) for w in W])
    for m in ("random", "magnitude", "magnitude@global"):
        assert obs[0]["curves"][m] == obs[1]["curves"][m]
    # the two normalizations are different rankings on this model
    assert obs[0]["curves"]["magnitude"] != obs[0]["curves"]["magnitude@global"]


@pytest.mark.slow
def test_run_replicate_class_baselines_equal_brute_force_pruning(tiny, tiny_obs):
    """wxa and Taylor of each target class (the mean over the traced stimuli of the class, own
    logit), ranked globally and per layer, and the contrast with the other class: the curves
    equal pruning the tiny model by hand with scores computed here."""
    obs, _ = tiny_obs
    R = tiny.R
    wxa, taylor = {}, {}
    for c in (0, 1):
        x = torch.tensor(tiny.acts.images[R.targets == c])
        inputs, _, weights = _mlp_forward(tiny.model, x)
        wxa[c] = [np.abs(w[None] * a[:, None, :]).mean(0) for w, a in zip(weights, inputs)]
        taylor[c] = [t / len(x) for t in _ref_taylor(R, x, c)]
    for d in (0, 1):
        curves = obs[d]["curves"]
        _assert_curve(curves["wxa@global"], tiny, wxa[d])
        _assert_curve(curves["wxa"], tiny, [_minmax(a) for a in wxa[d]])
        _assert_curve(curves["taylor@global"], tiny, taylor[d])
        contrast = [a - b for a, b in zip(wxa[d], wxa[1 - d])]
        _assert_curve(curves["wxa_ctr@global"], tiny, contrast)
        _assert_curve(curves["wxa_ctr"], tiny, [_minmax(a) for a in contrast])


@pytest.mark.slow
def test_run_replicate_random_sweep_is_seeded_by_the_model_seed(tiny, tiny_obs):
    """Design choice: `np.random.seed(seed)` before the random pruning sweeps. The random curve
    of a seed does not depend on the state of the global RNG before the call, and another seed
    draws other weights."""
    obs, _ = tiny_obs
    np.random.seed(999)
    np.random.random(17)
    again = pb.run_replicate(tiny.R, 3, TINY_FRACTIONS, lambda s: None)
    other = pb.run_replicate(tiny.R, 4, TINY_FRACTIONS, lambda s: None)
    assert again[0]["curves"]["random"] == obs[0]["curves"]["random"]
    assert other[0]["curves"]["random"] != obs[0]["curves"]["random"]
    # everything that is not random does not depend on the seed
    for m in obs[0]["curves"]:
        if m != "random":
            assert other[1]["curves"][m] == obs[1]["curves"][m]
    # the random curve is a mean of accuracies over the draws, so it stays in [0, 1]
    accs = [v for per in obs[0]["curves"]["random"].values() for v in per.values()]
    assert all(0.0 <= v <= 1.0 for v in accs)


@pytest.mark.slow
def test_run_replicate_per_layer_restricts_the_pool_to_one_layer(tiny):
    """--per-layer: one pool per prunable layer, curves keyed `<m>/L<l>` as in the stored
    per-layer file, only the per-layer normalization; `magnitude/L<l>` equals pruning the top
    fraction of that layer alone by hand."""
    fractions = (0.25, 0.5)  # 12 / 24 of layer 0, 6 / 12 of layer 1, 2 / 4 of layer 2
    obs = pb.run_replicate(tiny.R, 0, fractions, lambda s: None, per_layer=True)
    stored = _stored("prune_baselines_mlp_even_odd_perlayer")["methods"]
    assert set(obs[0]["curves"]) == set(stored)
    assert not any("@global" in m for m in obs[0]["curves"])
    W = _abs_weights(tiny)
    for layer in range(3):
        curve = obs[0]["curves"][f"magnitude/L{layer}"]
        _assert_curve(curve, tiny, W, pool=[layer], fractions=fractions)
    # a layer's pool leaves the other layers alone: the three pools give different curves
    assert obs[0]["curves"]["magnitude/L0"] != obs[0]["curves"]["magnitude/L2"]


@pytest.mark.slow
def test_tau_prune_is_the_bft_sweep_of_the_baselines(tiny, tiny_obs):
    """tau sweep, `prune`: the paper's class-circuit pruning on the prune_baselines fraction
    grid. On the same tree it gives the `bft` curves of run_replicate, one observation per
    class with the stored keys, and prune_drops reads it after the JSON round trip."""
    obs, _ = tiny_obs
    base = obs[0]["baseline"]
    pruned = ts.prune(tiny.tree, tiny.R, base)
    stored = _stored("tau_sensitivity_mlp_even_odd")["runs"][0]["per_tau"]["0.5"]["prune"][0]
    assert [o["target_class"] for o in pruned] == [0, 1]
    for o, reference in zip(pruned, obs):
        assert set(o) == set(stored)
        assert list(o["curve"]) == list(pb.FRACTIONS)
        assert o["k_star"] == reference["bft_info"]["k_star"]
        for f in (0.05, 0.1, 0.2):
            assert o["curve"][f] == pytest.approx(reference["curves"]["bft"][f], abs=1e-12)
    run = json.loads(json.dumps({"baseline": base}))
    res = json.loads(json.dumps({"prune": pruned}))
    assert st.prune_drops(run, res) == pytest.approx(_ref_prune_drops(run, res), abs=1e-12)


def _ref_purity(tree, labels):
    """Purity by loops: per factor the largest class share of its class-mean loadings, averaged
    over a layer's factors with weights lambda / sum(lambda) of the factor's node."""
    classes = sorted(set(labels.tolist()))
    num, den = {}, {}
    for node in tree.nodes():
        lam = node.lambdas / node.lambdas.sum()
        for k in range(node.img_factors.shape[1]):
            means = [node.img_factors[labels == c, k].mean() for c in classes]
            share = max(means) / sum(means)
            key = str(node.layer_idx)
            num[key] = num.get(key, 0.0) + lam[k] * share
            den[key] = den.get(key, 0.0) + lam[k]
    return {key: num[key] / den[key] for key in num}


@pytest.mark.slow
def test_measure_tree_of_the_reference_tree_against_itself(tiny, tiny_obs):
    """measure_tree with the reference tree itself (the check of a retrace at the paper's
    tau): every node aligned with cosine 1 and its own K*, the stored entry's keys, the root
    keeps every stimulus and each other node the share of rows its gated arbor keeps, no causal
    reconstruction on an unvalidated tree, the top-2 fingerprint as wide as the factors of the
    root and its children."""
    obs, _ = tiny_obs
    fine = tiny.R.targets * 2 + (tiny.acts.index % 2)
    res = ts.measure_tree(tiny.tree, tiny.R, fine, obs[0]["baseline"])
    stored = _stored("tau_sensitivity_mlp_even_odd")["runs"][0]["per_tau"]["0.5"]
    assert set(res) == set(stored)
    nodes = tiny.tree.nodes()
    assert res["n_nodes"] == len(nodes) == 7
    assert len(res["agreement"]) == 7
    for row in res["agreement"]:
        assert set(row) == set(stored["agreement"][0])
        assert row["k"] == row["k_ref"]
        assert row["matched_cos"] == pytest.approx(1.0, abs=1e-5)
        assert row["ref_best_cos"] == pytest.approx(1.0, abs=1e-5)
    assert sorted(tuple(r["path"]) for r in res["agreement"]) == sorted(n.path for n in nodes)

    assert res["kept"]["2"] == [1.0]
    for layer in (1, 0):
        want = []
        for node in nodes:
            if node.layer_idx != layer:
                continue
            arbor = compute_joint_arbors_normalized(
                node.weight,
                tiny.acts.layers[layer].input,
                node.stimulus_weights,
                stimulus_threshold=node.stimulus_threshold,
            )
            want.append(np.any(arbor != 0, axis=1).mean())
        assert res["kept"][str(layer)] == pytest.approx(want, abs=1e-12)
        assert all(0.3 < v < 0.7 for v in want)  # tau = 0.5 gates about half of the population

    assert res["recon"] is None
    assert set(res["purity"]) == {"2", "1", "0"}
    # four fine classes: purity lies in [1/4, 1] and equals the docstring's definition
    # (float32 loadings)
    assert res["purity"] == pytest.approx(_ref_purity(tiny.tree, fine), rel=1e-6, abs=1e-7)
    assert all(0.25 - 1e-9 <= v <= 1.0 for v in res["purity"].values())
    assert res["separability"]["dim"] == sum(
        n.img_factors.shape[1] for n in nodes if n.layer_idx >= 1
    )
    assert set(res["separability"]) == set(stored["separability"])
    assert set(res["separability"]["fine"]) == set(stored["separability"]["fine"])
    assert [o["target_class"] for o in res["prune"]] == [0, 1]
    json.dumps(res)


@pytest.mark.slow
def test_separability_scores_the_task_labels_higher_than_shuffled_labels(tiny):
    """separability: silhouette and 5-NN accuracy of the top-2 fingerprint. With the task
    labels as fine labels both entries agree; labels shuffled over the stimuli separate worse
    (5-NN accuracy near the majority share at most, silhouette near 0)."""
    targets = tiny.R.targets
    same = ts.separability(tiny.tree, targets, targets)
    assert same["fine"] == same["task"]
    shuffled = np.random.default_rng(0).permutation(targets)
    mixed = ts.separability(tiny.tree, targets, shuffled)
    assert mixed["task"] == same["task"]
    assert mixed["fine"]["knn_acc"] < same["task"]["knn_acc"]
    assert mixed["fine"]["silhouette"] < same["task"]["silhouette"]
    assert abs(mixed["fine"]["silhouette"]) < 0.1
    assert -1.0 <= same["task"]["silhouette"] <= 1.0 and 0.0 <= same["task"]["knn_acc"] <= 1.0
