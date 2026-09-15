"""Leakage properties of the fold-level normalisation arms and the held-out diagnostic.

The normaliser tests are numpy-only. The diagnostic tests drive a real LOSO fold
on synthetic data (CPU) and skip without torch + PyG + mne, like the smoke test.
"""
from __future__ import annotations

import numpy as np
import pytest

from eeg_gnn.training.fold_normalization import causal_running_zscore, train_stats_zscore


def _groups(n_sub=3, n_sess=2, per=40, seed=0):
    rng = np.random.default_rng(seed)
    X, sub, ses, tri = [], [], [], []
    for s in range(1, n_sub + 1):
        for e in range(1, n_sess + 1):
            X.append(rng.normal(3.0 * s, 1.0 + s, size=(per, 4, 2)))
            sub.append(np.full(per, s))
            ses.append(np.full(per, e))
            tri.append(s * 1000 + e * 100 + np.repeat([1, 2], per // 2))
    return (np.concatenate(X).astype(np.float32), np.concatenate(sub),
            np.concatenate(ses), np.concatenate(tri))


def test_train_only_ignores_non_training_samples():
    X, sub, ses, _ = _groups()
    fit = sub != 3
    out = train_stats_zscore(X, fit)
    X2 = X.copy()
    X2[sub == 3] = 1e6  # arbitrary change to held-out data
    out2 = train_stats_zscore(X2, fit)
    assert np.array_equal(out[fit], out2[fit])
    assert np.allclose(out[fit].mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(out[fit].std(axis=0), 1.0, atol=1e-3)


def test_causal_never_uses_later_samples():
    X, sub, ses, tri = _groups()
    fit = sub != 3
    out = causal_running_zscore(X, sub, ses, tri, fit)
    idx = np.flatnonzero((sub == 3) & (ses == 1))
    k = 25
    X2 = X.copy()
    X2[idx[k:]] = -1e6  # change only the future of one held-out recording
    out2 = causal_running_zscore(X2, sub, ses, tri, fit)
    assert np.array_equal(out[idx[:k]], out2[idx[:k]])
    others = np.ones(len(X), bool)
    others[idx] = False
    assert np.array_equal(out[others], out2[others])


def test_causal_first_sample_uses_mostly_training_statistics():
    X, sub, ses, tri = _groups()
    fit = sub != 3
    out = causal_running_zscore(X, sub, ses, tri, fit, decay=1.0)  # never adapts
    ref = train_stats_zscore(X, fit)
    assert np.allclose(out, ref, atol=1e-4)


def test_causal_rejects_out_of_order_trials():
    X, sub, ses, tri = _groups()
    tri = tri.copy()
    idx = np.flatnonzero((sub == 1) & (ses == 1))
    tri[idx] = tri[idx][::-1]
    with pytest.raises(ValueError):
        causal_running_zscore(X, sub, ses, tri, sub != 3)


# --- held-out diagnostic -----------------------------------------------------
torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pytest.importorskip("mne")

from eeg_gnn.config import LOCS_FILE, TrainConfig  # noqa: E402
from eeg_gnn.graph import get_knn_adjacency_matrix  # noqa: E402
from eeg_gnn.train import run_single_subject_fold  # noqa: E402

NODES, FEATS, SUBJECTS, PER = 62, 10, 4, 12


def _bundle():
    rng = np.random.default_rng(1)
    X, y, ses, sub, tri = [], [], [], [], []
    for s in range(1, SUBJECTS + 1):
        for e in (1, 2, 3):
            X.append(rng.standard_normal((PER, NODES, FEATS)).astype(np.float32))
            y.append(np.arange(PER) % 3)
            ses.append(np.full(PER, e))
            sub.append(np.full(PER, s))
            tri.append(np.full(PER, s * 1000 + e * 100 + 1))
    t = lambda a, d: torch.tensor(np.concatenate(a), dtype=d)  # noqa: E731
    return (t(X, torch.float32), t(y, torch.long), t(sub, torch.long),
            t(ses, torch.long), t(tri, torch.long))


def _fold(tmp_path, tag, norm="full_session", log=False):
    X, y, sub, ses, tri = _bundle()
    cfg = TrainConfig(model_type="GCN", mode="sub_indep", in_features=FEATS, num_nodes=NODES,
                      num_subjects=SUBJECTS, hidden_dim=16, epochs=4, batch_size=16,
                      val_subjects=1, patience=100, norm=norm,
                      log_heldout_per_epoch=log, save_evolution=False)
    run_single_subject_fold(1, cfg, X, y, sub, get_knn_adjacency_matrix(str(LOCS_FILE), k=5),
                            run_id=1, model_name=tag, sessions_full=ses, trials_full=tri)
    res = tmp_path / "Results" / tag / "Attempt_1_LOSO_Parallel" / "Subject_1"
    hist = np.load(res / "training_history.npy", allow_pickle=True).item()
    final = np.load(res / "final_test_preds_sub1.npy", allow_pickle=True).item()
    return hist, final


def test_diagnostic_does_not_change_the_trajectory(tmp_path, monkeypatch):
    """The RNG stream seen by training is bit-identical with the diagnostic on or off.

    Losses cannot be compared exactly: two identical runs already differ at ~1e-8
    (train) / ~1e-4 (val loss) on CPU. Every random draw in training (shuffle,
    dropout, input noise) comes from the torch RNG, so identical RNG states at each
    selection evaluation is the exact check; accuracies must match exactly too.
    """
    import eeg_gnn.train as train_mod

    monkeypatch.chdir(tmp_path)
    original = train_mod.evaluate
    states = {"off": [], "on": []}
    current = {}

    def spy(*args, **kwargs):
        states[current["tag"]].append(torch.get_rng_state().clone())
        return original(*args, **kwargs)

    monkeypatch.setattr(train_mod, "evaluate", spy)
    current["tag"] = "off"
    off, f_off = _fold(tmp_path, "off", log=False)
    current["tag"] = "on"
    on, f_on = _fold(tmp_path, "on", log=True)

    epochs = 4
    sel_off = states["off"][:epochs]           # off: val x4, final test
    sel_on = states["on"][0:2 * epochs:2]      # on: (val, diagnostic) x4, final test
    assert len(states["off"]) == epochs + 1 and len(states["on"]) == 2 * epochs + 1
    for a, b in zip(sel_off, sel_on):
        assert torch.equal(a, b)
    assert torch.equal(states["off"][-1], states["on"][-1])

    assert on["train_acc"] == off["train_acc"]
    assert on["val_acc"] == off["val_acc"]
    for key in ("train_loss", "val_loss"):
        assert np.allclose(on[key], off[key], atol=1e-3), key
    assert f_on["best_epoch"] == f_off["best_epoch"]
    assert f_on["acc"] == f_off["acc"]
    assert "heldout_acc" not in off
    assert len(on["heldout_acc"]) == 4
    assert set(on["heldout_acc_by_group"]) == {1, 2, 3}
    # The logged trajectory reproduces the reported score at the selected epoch.
    assert on["heldout_acc"][f_on["best_epoch"] - 1] == pytest.approx(f_on["acc"])


@pytest.mark.parametrize("norm", ["train_only", "causal"])
def test_fold_runs_under_each_arm(tmp_path, monkeypatch, norm):
    monkeypatch.chdir(tmp_path)
    hist, final = _fold(tmp_path, norm, norm=norm, log=True)
    assert final["leaky_selection"] is False
    assert np.isfinite(hist["heldout_acc"]).all()
