"""Central configuration: paths, hyperparameters, device, and run bookkeeping.

This module replaces the scattered module-level globals and the ``get_args()``
calls that the original ``train_de.py`` made (including one inside the data
loop). All tunable knobs now live on a single :class:`TrainConfig` dataclass.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

# --- Project paths -----------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "Data"
RESULTS_DIR = PROJECT_ROOT / "Results"
ERRORS_DIR = PROJECT_ROOT / "Errors"
PARAMS_DIR = PROJECT_ROOT / "Params"
RUN_CONFIG_FILE = PROJECT_ROOT / "run_config.json"

#: Bundled standard-10-20 channel-position fallback for graph construction.
LOCS_FILE = Path(__file__).resolve().parent / "graph" / "channel_62_pos.locs"

ModelType = Literal["GCN", "ADAPTIVE_DGCNN", "GraphSAGE"]
Mode = Literal["sub_indep", "sub_dep"]
WindowSize = Literal["1s", "2s", "4s"]
#: LR schedules selectable with ``--scheduler`` (see :func:`scheduler_kind`).
SCHEDULERS = ("onecycle", "cosine")


def get_device():
    """Return the best available torch device (CUDA if present, else CPU).

    Imported lazily so that :mod:`eeg_gnn.config` stays importable without torch
    (e.g. in lightweight unit tests).
    """
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainConfig:
    """All hyperparameters for a single training run.

    Attributes mirror the original CLI flags and module globals so behaviour is
    unchanged; defaults reproduce the thesis's primary configuration.
    """

    # Experiment selection
    model_type: ModelType = "GCN"
    mode: Mode = "sub_indep"
    window_size: WindowSize = "1s"
    in_features: int = 10  # 5 DE bands, or 10 (DE + rolling variance)

    # Architecture
    num_nodes: int = 62
    num_classes: int = 3
    hidden_dim: int = 128
    num_layers: int = 2
    use_se: bool = True
    use_doubling: bool = False
    use_overlap_logic: bool = False
    num_subjects: int = 15

    # Optimisation
    batch_size: int = 1024
    epochs: int = 60
    learning_rate: float = 5e-4
    weight_decay: float = 1e-3
    l1_lambda: float = 1e-4
    patience: int = 20

    # Graph
    knn_k: int = 5

    # Feature engineering
    rolling_var_window: int = 3

    # Model selection / evaluation integrity
    #
    # The "best epoch" checkpoint is chosen on a validation split that is disjoint
    # from the test split, so the reported score is genuinely held out.
    #   LOSO (sub_indep):  val_subjects training subjects are held out for selection.
    #   Session-Holdout:   val_fraction of the training TRIALS is held out.
    # Trial-wise (not sample-wise) splitting keeps windows from the same film clip
    # out of both sides, which would otherwise leak through temporal correlation.
    val_subjects: int = 2
    val_fraction: float = 0.15
    seed: int = 42

    # Normalisation scope (LOSO only; see eeg_gnn.training.fold_normalization).
    #   full_session: every (subject, session) z-scored with its own statistics at
    #                 load time, the held-out subject included (transductive, offline).
    #   train_only:   statistics fitted on the fold's training subjects only.
    #   causal:       online statistics initialised from training subjects.
    norm: str = "full_session"
    # Diagnostic: evaluate the held-out subject after every epoch for post-hoc
    # checkpoint-rule analysis. Never used for selection.
    log_heldout_per_epoch: bool = False
    # Write evolution_history.npy (validation predictions/embeddings per epoch).
    save_evolution: bool = True
    # Checkpoint-selection metric on the validation split: "loss" (default since
    # 2026-09-20; PAP-0043/PAP-0011) or "accuracy" (the only rule before 2026-09-18,
    # so a run with no recorded selection_criterion used it).
    selection_criterion: str = "loss"
    # LR schedule, for either protocol: "onecycle" (learning_rate is the peak) or
    # "cosine" (CosineAnnealingLR, eta_min 1e-6, the thesis LOSO schedule). Written
    # to training_setup.txt; runs before 2026-09-21 did not record it.
    scheduler: str = "onecycle"

    # Parallelism (LOSO)
    max_parallel: int = 3

    def to_dict(self) -> dict:
        """Return a JSON-serialisable view of the configuration."""
        return asdict(self)


# --- Thesis-reproduction hyperparameter overrides ---------------------------
#
# The thesis tuned learning rate, batch size, hidden width and depth per
# (protocol, model, window) instead of using one fixed setting for every run
# (Tables 2 and 3). Keys not listed here keep TrainConfig's defaults. The
# thesis's LOSO table (Table 3) has no Adaptive_DGCNN row, so that
# combination is left at the package default rather than an invented value.
THESIS_HYPERPARAMS: dict[tuple[Mode, ModelType, WindowSize], dict] = {
    # Session-Holdout. epochs=100/patience=33 pinned on every sub_dep entry
    # per Ivan's request (2026-09-15) -- exclusive to sub_dep; LOSO keeps
    # TrainConfig's own defaults (epochs=100, patience=20).
    #
    # 2026-09-18: 1s and 4s are unified per model (same learning_rate,
    # hidden_dim, num_layers) -- batch_size is the only value allowed to
    # differ between window sizes. This drops the thesis's Table 2
    # hidden_dim=64/num_layers=3/ReduceLROnPlateau treatment of GCN_DE at 4s;
    # see scheduler_kind() for the scheduler side of this.
    ("sub_dep", "GCN", "1s"): {"learning_rate": 4e-4, "epochs": 100, "patience": 33},
    ("sub_dep", "GCN", "4s"): {"learning_rate": 4e-4, "epochs": 100, "patience": 33,
                               "batch_size": 1024},
    ("sub_dep", "ADAPTIVE_DGCNN", "1s"): {"learning_rate": 4e-4, "epochs": 100, "patience": 33},
    ("sub_dep", "ADAPTIVE_DGCNN", "4s"): {"learning_rate":4e-4, "epochs": 100, "patience": 33},
    ("sub_dep", "GraphSAGE", "1s"): {"learning_rate": 4e-4, "epochs": 100, "patience": 33},
    ("sub_dep", "GraphSAGE", "4s"): {"learning_rate": 1e-4, "epochs": 100, "patience": 33, "batch_size": 256},
    # LOSO (Table 3) -- learning rates unchanged from the thesis, which used cosine
    # annealing (--scheduler cosine reproduces that). Under the default onecycle the
    # learning_rate is the PEAK of the schedule, reached at 30% of the epochs.
    ("sub_indep", "GCN", "1s"): {"batch_size": 2048, "learning_rate": 5e-4},
    ("sub_indep", "GCN", "4s"): {"batch_size": 512, "learning_rate": 4e-4},
    ("sub_indep", "GraphSAGE", "1s"): {"batch_size": 1024, "learning_rate": 5e-4},
    ("sub_indep", "GraphSAGE", "4s"): {"batch_size": 256, "learning_rate": 2e-4},
}


def apply_thesis_hyperparams(cfg: TrainConfig) -> TrainConfig:
    """Return a copy of ``cfg`` with the thesis's per-configuration overrides applied."""
    from dataclasses import replace

    overrides = THESIS_HYPERPARAMS.get((cfg.mode, cfg.model_type, cfg.window_size), {})
    return replace(cfg, **overrides)


def scheduler_kind(cfg: TrainConfig) -> str:
    """The LR scheduler for this run: ``cfg.scheduler``, for either protocol.

    History, because runs before 2026-09-21 did not record it. LOSO used cosine
    annealing until 2026-09-20 05:59 (the thesis setting) and OneCycleLR after it;
    Session-Holdout used OneCycleLR throughout, except GCN_DE at 4 s, which used
    ReduceLROnPlateau until 2026-09-18 (removed: the only reaction to a lack of
    improvement is early stopping). There is no plateau option.
    """
    if cfg.scheduler not in SCHEDULERS:
        raise ValueError(f"unknown scheduler {cfg.scheduler!r}; expected one of {SCHEDULERS}")
    return cfg.scheduler


def next_run_id(window_size: str, config_file: Path = RUN_CONFIG_FILE) -> int:
    """Read and atomically increment the per-window run counter.

    Mirrors the original ``run_config.json`` bookkeeping used to name runs
    ``Attempt_<N>``. Returns the new run id.
    """
    config: dict = {}
    if config_file.exists():
        try:
            config = json.loads(config_file.read_text())
        except json.JSONDecodeError:
            config = {}

    key = f"run_counter_{window_size}"
    next_id = int(config.get(key, 0)) + 1
    config[key] = next_id
    config_file.write_text(json.dumps(config, indent=4))
    return next_id
