"""Shared helpers for scripts/analysis.

Every script here reads what ``eeg_gnn.train`` wrote to ``Results/``, ``Errors/`` and
``Params/``. This module owns the parts that used to be copy-pasted (and drifting)
across the scripts: repo-anchored paths, run discovery, the two run-directory layouts,
the training-setup parser, and reconstruction of the validation split.

Importing it also selects the headless Agg backend, so every script saves its figures
instead of blocking on ``plt.show()``. Import it BEFORE ``matplotlib.pyplot``.

Run layouts (see ``train.run_single_subject_fold`` / ``train.run_session_holdout``):

* LOSO             ``<root>/<model>/Attempt_<N>_LOSO_Parallel/Subject_<k>/...``  (15 folds)
* Session-holdout  ``<root>/<model>/Attempt_<N>_Phase2/...``  (flat: train S1+S2, test S3,
  all 15 subjects pooled in one prediction file)
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RESULTS, ERRORS, PARAMS = REPO / "Results", REPO / "Errors", REPO / "Params"
DATA_DIR = REPO / "Data"
N_SUBJECTS = 15
CLASS_NAMES = ["Negative", "Neutral", "Positive"]
DEFAULT_DAYS = 10

LOSO_SUFFIX, PHASE2_SUFFIX = "_LOSO_Parallel", "_Phase2"
_ATTEMPT_RE = re.compile(r"Attempt_(\d+)_")


def rel(path: Path) -> str:
    """Repo-relative path for printing (the repo root contains a non-ASCII folder name)."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


# --- Runs --------------------------------------------------------------------
@dataclass(frozen=True)
class Run:
    model: str  # e.g. GCN_DE_1s
    name: str  # e.g. Attempt_174_LOSO_Parallel

    @property
    def kind(self) -> str:
        if self.name.endswith(LOSO_SUFFIX):
            return "loso"
        return "session_holdout" if self.name.endswith(PHASE2_SUFFIX) else "other"

    @property
    def attempt(self) -> int:
        return int(_ATTEMPT_RE.match(self.name).group(1))

    @property
    def results(self) -> Path:
        return RESULTS / self.model / self.name

    @property
    def errors(self) -> Path:
        return ERRORS / self.model / self.name

    @property
    def params(self) -> Path:
        return PARAMS / self.model / self.name

    def part(self, root: Path, fold: int | None = None) -> Path:
        """``root`` for this run, or its ``Subject_<fold>`` directory for LOSO."""
        return root / f"Subject_{fold}" if fold is not None else root

    def folds(self) -> list[int]:
        """LOSO fold ids that finished (wrote ``final_test_preds_sub<k>.npy``)."""
        if self.kind != "loso":
            return []
        return [k for k in range(1, N_SUBJECTS + 1)
                if (self.results / f"Subject_{k}" / f"final_test_preds_sub{k}.npy").exists()]

    def newest(self) -> float:
        files = [p.stat().st_mtime for p in self.results.rglob("*") if p.is_file()]
        return max(files, default=0.0)

    def label(self) -> str:
        return f"{self.model}/{self.name}"


def find_runs(days: float | None = None, kinds=("loso", "session_holdout")) -> list[Run]:
    """All runs under ``Results/`` whose newest file is within ``days`` (None = any age)."""
    cutoff = time.time() - days * 86400 if days is not None else None
    runs = []
    for mdir in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        for adir in sorted(p for p in mdir.iterdir() if p.is_dir() and _ATTEMPT_RE.match(p.name)):
            run = Run(mdir.name, adir.name)
            if run.kind in kinds and (cutoff is None or run.newest() >= cutoff):
                runs.append(run)
    return sorted(runs, key=lambda r: (r.model.lower(), r.attempt))


def resolve_run(attempt, model: str | None = None, kinds=("loso", "session_holdout")) -> Run:
    """Exactly one run from ``--attempt`` (``174``, ``Attempt_174`` or the full folder name).

    Matches the attempt NUMBER exactly -- ``14`` never matches ``140``..``147``.
    """
    ident = str(attempt)
    m = re.fullmatch(r"(?:Attempt_)?(\d+)(_.*)?", ident)
    if not m:
        raise SystemExit(f"--attempt {ident!r}: expected 174, Attempt_174 or Attempt_174_LOSO_Parallel")
    number, full = int(m.group(1)), m.group(2) is not None
    hits = [r for r in find_runs(kinds=kinds)
            if r.attempt == number
            and (model is None or r.model.lower() == model.lower())
            and (not full or r.name == ident)]
    if not hits:
        raise SystemExit(f"No run with attempt {number}" + (f" for model {model}" if model else "")
                         + ". List what exists with: aggregate_loso_results.py --list")
    if len(hits) > 1:
        raise SystemExit(f"Attempt {number} is ambiguous -- pass --model. Candidates: "
                         + ", ".join(r.label() for r in hits))
    return hits[0]


def select_runs(args, kinds=("loso", "session_holdout")) -> list[Run]:
    """``--attempt``/``--model`` -> that one run; otherwise every run from the last ``--days``."""
    if args.attempt is not None:
        return [resolve_run(args.attempt, args.model, kinds)]
    runs = find_runs(days=args.days, kinds=kinds)
    if args.model:
        runs = [r for r in runs if r.model.lower() == args.model.lower()]
    return runs


def diagnostic_commands(runs, py: str = r".\.venv\Scripts\python.exe") -> list[str]:
    """Ready-to-run PowerShell lines for the one-run-at-a-time diagnostics.

    Session-holdout runs get analyze_de_error and analyze_per_trial; LOSO runs get
    analyze_per_trial (analyze_de_error is session-holdout only). Runs without predictions
    are left out; unfinished LOSO runs are marked.
    """
    lines = []
    for run in runs:
        model_type, _, window = run.model.rpartition("_DE_")
        args = f"--run_id {run.attempt} --model_type {model_type} --window_size {window}"
        if run.kind == "session_holdout" and load_predictions(run) is not None:
            lines.append(f"{py} scripts\\analysis\\analyze_de_error.py {args}")
            lines.append(f"{py} scripts\\analysis\\analyze_per_trial.py {args}")
        elif run.kind == "loso" and run.folds():
            note = "" if len(run.folds()) == N_SUBJECTS else f"   # PARTIAL {len(run.folds())}/{N_SUBJECTS}"
            lines.append(f"{py} scripts\\analysis\\analyze_per_trial.py {args} --mode sub_indep{note}")
    return lines


def add_run_args(parser) -> None:
    parser.add_argument("--model", help="model folder, e.g. GCN_DE_1s, GraphSAGE_DE_4s, ADAPTIVE_DGCNN_DE_4s")
    parser.add_argument("--attempt", help="attempt number, e.g. 174 (needs --model only if ambiguous)")
    parser.add_argument("--days", type=float, default=DEFAULT_DAYS,
                        help=f"without --attempt: every run touched in the last N days (default {DEFAULT_DAYS})")


# --- Files written by training -----------------------------------------------
def _load_dict(path: Path) -> dict:
    return np.load(path, allow_pickle=True).item()


def read_setup(run: Run) -> dict[str, str]:
    """Hyperparameters of ``run`` from its ``training_setup.txt`` ({} if absent)."""
    candidates = sorted(run.params.glob("Subject_*/training_setup.txt")) + [run.params / "training_setup.txt"]
    for p in candidates:
        if p.exists():
            out = {}
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                key, sep, val = line.partition(": ")
                if sep and " " not in key:
                    out[key] = val.strip()
            return out
    return {}


def load_predictions(run: Run, fold: int | None = None) -> dict | None:
    """y_true / y_pred for one fold (or the whole session-holdout run).

    Prefers ``Results/.../final_test_preds_sub<k>.npy`` (carries the selection metadata) and
    falls back to ``Errors/.../predictions.npy``. When both exist ``errors_agree`` says whether
    they hold identical predictions -- two files written by separate code paths.
    """
    res = None
    if fold is not None:
        p = run.part(run.results, fold) / f"final_test_preds_sub{fold}.npy"
        if p.exists():
            d = _load_dict(p)
            res = dict(y_true=np.asarray(d["true"]), y_pred=np.asarray(d["preds"]),
                       meta={k: v for k, v in d.items() if k not in ("preds", "true")})
    e = run.part(run.errors, fold) / "predictions.npy"
    err = None
    if e.exists():
        d = _load_dict(e)
        err = dict(y_true=np.asarray(d["y_true"]), y_pred=np.asarray(d["y_pred"]), meta={})
    if res is None and err is None:
        return None
    out = dict(res or err)
    out["errors_agree"] = (None if res is None or err is None else
                           bool(np.array_equal(res["y_pred"], err["y_pred"])
                                and np.array_equal(res["y_true"], err["y_true"])))
    return out


def load_history(run: Run, fold: int | None = None) -> dict | None:
    p = run.part(run.results, fold) / "training_history.npy"
    return _load_dict(p) if p.exists() else None


def load_evolution(run: Run, fold: int | None = None) -> dict | None:
    p = run.part(run.results, fold) / "evolution_history.npy"
    return _load_dict(p) if p.exists() else None


# --- Statistics --------------------------------------------------------------
def spread(values) -> dict:
    """Across-subject spread, with every variant named so none is mistaken for another.

    ``sd0`` is the population SD (ddof=0) that ``LOSO_Global_Summary.txt`` prints;
    ``sd1`` is the sample SD (ddof=1); ``sem`` is sd1 / sqrt(n).
    """
    v = np.asarray(list(values), dtype=float)
    n = len(v)
    sd1 = float(v.std(ddof=1)) if n > 1 else float("nan")
    return dict(n=n, mean=float(v.mean()), sd0=float(v.std(ddof=0)), sd1=sd1,
                sem=sd1 / np.sqrt(n) if n > 1 else float("nan"))


# --- Dataset metadata and the validation split -------------------------------
_METADATA: dict[str, object] = {}


def load_metadata(window: str):
    """Sample-aligned ``y / sessions / subjects / trials`` in the order training saw them.

    Uses the package loader (single source of truth for ordering); features are neither
    normalised nor kept -- only labels and grouping variables are needed here.
    """
    if window not in _METADATA:
        from eeg_gnn.data.seed import load_seed_de

        bundle = load_seed_de(DATA_DIR / f"ExtractedFeatures_{window}", in_features=5, normalize=False)
        bundle.X = None
        _METADATA[window] = bundle
    return _METADATA[window]


def validation_mask(run: Run, setup: dict, bundle, fold: int | None = None) -> np.ndarray:
    """Samples ``train.py`` used as the validation split (mirrors its split code).

    LOSO: ``val_subjects`` whole subjects drawn from the training pool. Session-holdout:
    ``val_fraction`` of the session-1+2 trials. Both draws are seeded from ``setup['seed']``.
    """
    try:
        seed = int(setup["seed"])
        if run.kind == "loso":
            pool = sorted({int(v) for v in bundle.subjects[bundle.subjects != fold].tolist()})
            n_val = min(int(setup["val_subjects"]), max(0, len(pool) - 1))
            rng = np.random.default_rng(seed + fold)
            val_subjects = sorted(int(v) for v in rng.choice(pool, size=n_val, replace=False))
            return (bundle.subjects != fold) & np.isin(bundle.subjects, val_subjects)
        train_pool = (bundle.sessions == 1) | (bundle.sessions == 2)
        pool_trials = np.unique(bundle.trials[train_pool])
        n_val = min(max(1, int(round(len(pool_trials) * float(setup["val_fraction"])))),
                    max(0, len(pool_trials) - 1))
        rng = np.random.default_rng(seed)
        val_trials = rng.choice(pool_trials, size=n_val, replace=False)
        return train_pool & np.isin(bundle.trials, val_trials)
    except KeyError as e:
        raise ValueError(f"training_setup.txt lacks {e}; cannot rebuild the validation split") from e


def evolution_labels(run: Run, fold: int | None, ev: dict, hist: dict, setup: dict):
    """Labels (and subject ids) that ``ev['preds_history']`` was evaluated against.

    Since ``ce0981f`` the per-epoch predictions are on the VALIDATION split, while
    ``ev['true_labels']`` holds the held-out TEST labels -- different length, different
    samples. The validation labels are rebuilt from the seeded split, then PROVEN aligned:
    per-epoch accuracy against them must reproduce ``hist['val_acc']``. Raises ValueError if
    it cannot be proven, so a plot is skipped rather than drawn from misaligned arrays.

    Returns ``(labels, subject_ids_or_None, split_name)``.
    """
    n_pred = len(ev["preds_history"][0])
    if n_pred == len(ev["true_labels"]):
        return np.asarray(ev["true_labels"]), None, "test (legacy layout, also used for selection)"
    if "window_size" not in setup:
        raise ValueError("training_setup.txt not found or lacks window_size")
    bundle = load_metadata(setup["window_size"])
    mask = validation_mask(run, setup, bundle, fold)
    labels = bundle.y[mask]
    if len(labels) != n_pred:
        raise ValueError(f"rebuilt validation split has {len(labels)} samples, predictions have {n_pred}")
    acc = np.array([100.0 * np.mean(np.asarray(p) == labels) for p in ev["preds_history"]])
    val_acc = np.asarray(hist["val_acc"], dtype=float)
    n = min(len(acc), len(val_acc))
    worst = float(np.max(np.abs(acc[:n] - val_acc[:n])))
    if worst > 0.05:
        raise ValueError(f"rebuilt labels do not reproduce val_acc (max diff {worst:.2f} points)")
    return labels, bundle.subjects[mask], "validation"


# --- Checkpoint helpers (visualisers) ----------------------------------------
#: Input-gain parameter of the AGLI layer, by architecture: GCN / GraphSAGE / ADAPTIVE_DGCNN.
GAIN_KEYS = ("static_norm.gamma", "agli.gamma", "adaptive_input.gamma")
BANDS = ["Del", "The", "Alp", "Bet", "Gam"]

CHANNEL_NAMES = [
    "Fp1", "Fpz", "Fp2", "AF3", "AF4", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1",
    "Cz", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "TP8", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "PO7", "PO5", "PO3", "POz",
    "PO4", "PO6", "PO8", "CB1", "O1", "Oz", "O2", "CB2",
]
#: SEED's cerebellar electrodes have no 10-20 position; PO9/PO10 are the nearest.
MNE_MAPPING = {"CB1": "PO9", "CB2": "PO10"}


def load_state_dict(path: Path) -> dict:
    import torch

    return torch.load(path, map_location="cpu")


def find_gain(state_dict: dict):
    """``(key, |gamma| as (62, n_features))`` for the first gain parameter present, else None."""
    for key in GAIN_KEYS:
        if key in state_dict:
            g = state_dict[key].abs().numpy()
            return key, (g[0] if g.ndim == 3 else g)
    return None


def draw_topomap(values, ax, cmap="Reds"):
    """Scalp map of one value per channel (62,) on ``ax`` (MNE 10-20 montage); returns the image."""
    import mne

    mne.set_log_level("WARNING")
    info = mne.create_info(CHANNEL_NAMES, sfreq=100, ch_types="eeg")
    mne.rename_channels(info, MNE_MAPPING)
    info.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="raise")
    return mne.viz.plot_topomap(values, info, axes=ax, show=False, cmap=cmap, contours=0)[0]
