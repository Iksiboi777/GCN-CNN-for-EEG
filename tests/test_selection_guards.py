"""Guards that keep checkpoint selection off the held-out data, and the LOSO scheduler.

Covers the 2026-09-20 changes: validation loss is the default criterion, the engine
refuses to select on the test loader, both protocols share OneCycleLR, and the RQ
grid QC follows the criterion recorded in each fold file.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from eeg_gnn.config import TrainConfig, scheduler_kind
from eeg_gnn.train import build_scheduler, parse_args
from eeg_gnn.training.engine import TrainingManager, train_model_with_interrupt

REPO = Path(__file__).resolve().parents[1]


def test_validation_loss_is_the_default_criterion():
    assert TrainConfig().selection_criterion == "loss"
    cfg, _, _ = parse_args([])
    assert cfg.selection_criterion == "loss"
    cfg, _, _ = parse_args(["--selection_criterion", "accuracy"])
    assert cfg.selection_criterion == "accuracy"


def test_engine_defaults_do_not_fall_back_to_accuracy(tmp_path):
    assert TrainingManager(str(tmp_path / "r"), str(tmp_path / "p"), str(tmp_path / "e"),
                           torch.nn.Linear(2, 2)).selection_criterion == "loss"


def test_engine_refuses_to_select_on_the_test_loader(tmp_path):
    with pytest.raises(ValueError, match="val_loader is required"):
        train_model_with_interrupt(
            model=None, train_loader=None, test_loader=object(), optimizer=None,
            criterion=None, scheduler=None, epochs=1, device="cpu",
            results_dir=str(tmp_path / "r"), params_dir=str(tmp_path / "p"),
            errors_dir=str(tmp_path / "e"), subject_tag="t", base_edge_index=None,
            evaluate_fn=None, val_loader=None)
    assert not (tmp_path / "r").exists(), "nothing may be written before the refusal"


@pytest.mark.parametrize("mode", ["sub_indep", "sub_dep"])
def test_both_protocols_use_onecycle_with_learning_rate_as_the_peak(mode):
    cfg = TrainConfig(mode=mode, epochs=60, learning_rate=5e-4)
    assert scheduler_kind(cfg) == "onecycle"
    opt = torch.optim.Adam(torch.nn.Linear(2, 2).parameters(), lr=cfg.learning_rate)
    sched = build_scheduler(opt, cfg)
    lrs = []
    for _ in range(cfg.epochs):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(5e-4 / 25)
    assert max(lrs) == pytest.approx(5e-4)
    assert 15 <= lrs.index(max(lrs)) <= 20  # peak at 30% of the epochs
    assert lrs[-1] < lrs[0]


def _rq_analyse():
    spec = importlib.util.spec_from_file_location(
        "rq_analyse", REPO / "scripts" / "experiments" / "rq_analyse.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rq_qc_follows_the_recorded_selection_criterion():
    qc = _rq_analyse().engine_rule_matches
    sel = {"best_val_acc": 4, "best_val_loss": 9}
    acc = {"best_val_acc": 71.0, "best_val_loss": 73.5}
    loss_fold = {"acc": 73.5, "best_epoch": 10, "leaky_selection": False, "selection_criterion": "loss"}
    acc_fold = {"acc": 71.0, "best_epoch": 5, "leaky_selection": False, "selection_criterion": "accuracy"}
    assert qc(sel, acc, loss_fold)
    assert qc(sel, acc, acc_fold)
    # a loss-selected fold must not be judged against the accuracy rule, or vice versa
    assert not qc(sel, acc, {**loss_fold, "selection_criterion": "accuracy"})
    assert not qc(sel, acc, {**acc_fold, "selection_criterion": "loss"})
    # no recorded criterion, or a leaky fold, fails instead of being assumed clean
    assert not qc(sel, acc, {k: v for k, v in loss_fold.items() if k != "selection_criterion"})
    assert not qc(sel, acc, {**loss_fold, "leaky_selection": True})


def _lr_trajectory(scheduler, epochs=60, lr=5e-4):
    cfg = TrainConfig(scheduler=scheduler, epochs=epochs, learning_rate=lr)
    opt = torch.optim.Adam(torch.nn.Linear(2, 2).parameters(), lr=lr)
    sched = build_scheduler(opt, cfg)
    lrs = []
    for _ in range(epochs):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return lrs


def test_scheduler_is_an_argument_recorded_in_the_setup_file():
    assert TrainConfig().scheduler == "onecycle"
    assert "scheduler" in TrainConfig().to_dict()  # written to training_setup.txt
    cfg, _, _ = parse_args([])
    assert cfg.scheduler == "onecycle"
    cfg, _, _ = parse_args(["--mode", "sub_indep", "--scheduler", "cosine"])
    assert cfg.scheduler == "cosine" and scheduler_kind(cfg) == "cosine"
    with pytest.raises(SystemExit):
        parse_args(["--scheduler", "plateau"])
    with pytest.raises(ValueError, match="unknown scheduler"):
        scheduler_kind(TrainConfig(scheduler="plateau"))


def test_cosine_starts_at_the_learning_rate_and_decays_while_onecycle_warms_up():
    cos, one = _lr_trajectory("cosine"), _lr_trajectory("onecycle")
    assert cos[0] == pytest.approx(5e-4) and cos[-1] < 2e-6
    assert all(b <= a for a, b in zip(cos, cos[1:]))
    assert one[0] == pytest.approx(5e-4 / 25) and max(one) == pytest.approx(5e-4)
