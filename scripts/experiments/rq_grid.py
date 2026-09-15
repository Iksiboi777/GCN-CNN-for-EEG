"""Run the INQ-001 RQ-002/004/005 grid: architecture x normalisation x seed, LOSO.

One cell = one ``eeg_gnn.train`` invocation (15 LOSO folds, 60 epochs, early stopping
disabled so every checkpoint rule sees the full trajectory, held-out accuracy
logged per epoch as a diagnostic). Checkpoint rules are applied afterwards by
``rq_analyse.py`` -- nothing is re-run per rule.

Outputs go to ``--root`` (default outside the OneDrive-synced repo, since per-fold
files are per-subject). The script is resumable: a fold counts as done when its
predictions file and a full-length diagnostic history both exist.

    python scripts/experiments/rq_grid.py run [--max_parallel 2]
    python scripts/experiments/rq_grid.py status
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = Path.home() / "eeg-gnn-rq-grid"

ARCHS = ["GCN", "ADAPTIVE_DGCNN", "GraphSAGE"]
NORMS = ["train_only", "full_session", "causal"]
SEEDS = [42, 142, 242]
EPOCHS = 60
PATIENCE_OFF = 10_000
N_SUBJECTS = 15
WINDOW = "1s"


def run_id(arch: str, norm: str, seed: int) -> int:
    return 9000 + 100 * ARCHS.index(arch) + 10 * NORMS.index(norm) + SEEDS.index(seed)


def cells():
    """Seed-first order, so a complete one-seed grid exists before the next seed starts."""
    for seed in SEEDS:
        for arch in ARCHS:
            for norm in NORMS:
                yield arch, norm, seed


def fold_dir(root: Path, arch: str, norm: str, seed: int, subject: int) -> Path:
    return (root / "Results" / f"{arch}_DE_{WINDOW}"
            / f"Attempt_{run_id(arch, norm, seed)}_LOSO_Parallel" / f"Subject_{subject}")


def fold_done(root: Path, arch: str, norm: str, seed: int, subject: int) -> bool:
    d = fold_dir(root, arch, norm, seed, subject)
    preds, hist = d / f"final_test_preds_sub{subject}.npy", d / "training_history.npy"
    if not (preds.exists() and hist.exists()):
        return False
    h = np.load(hist, allow_pickle=True).item()
    return len(h.get("heldout_acc", [])) == EPOCHS


def missing_folds(root, arch, norm, seed):
    return [s for s in range(1, N_SUBJECTS + 1) if not fold_done(root, arch, norm, seed, s)]


def code_state() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    diff = git("diff", "HEAD", "--", "src")
    src_files = sorted((REPO / "src").rglob("*.py"))
    return {"head": git("rev-parse", "HEAD"),
            "src_diff_vs_head_sha1": hashlib.sha1(diff.encode()).hexdigest() if diff else None,
            "src_tree_sha1": hashlib.sha1(b"".join(f.read_bytes() for f in src_files)).hexdigest()}


def cmd_run(args):
    root = Path(args.root)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "design": {"archs": ARCHS, "norms": NORMS, "seeds": SEEDS, "epochs": EPOCHS,
                   "patience": PATIENCE_OFF, "window": WINDOW, "val_subjects": 2,
                   "in_features": 10},
        "cells": {}}
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONIOENCODING="utf-8")
    for arch, norm, seed in cells():
        key = f"{arch}|{norm}|{seed}"
        todo = missing_folds(root, arch, norm, seed)
        if not todo:
            continue
        cmd = [sys.executable, "-m", "eeg_gnn.train", "--mode", "sub_indep",
               "--window_size", WINDOW, "--model_type", arch, "--norm", norm,
               "--seed", str(seed), "--epochs", str(EPOCHS), "--patience", str(PATIENCE_OFF),
               "--log_heldout_per_epoch", "--no_evolution",
               "--run_id", str(run_id(arch, norm, seed)),
               "--subjects", ",".join(map(str, todo)), "--max_parallel", str(args.max_parallel)]
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{started}] cell {key}: {len(todo)} folds to run", flush=True)
        t0 = time.time()
        log = root / "logs" / f"{arch}_{norm}_{seed}.log"
        with open(log, "a", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=root, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        left = missing_folds(root, arch, norm, seed)
        manifest["cells"][key] = {
            "run_id": run_id(arch, norm, seed), "started": started,
            "minutes": round((time.time() - t0) / 60, 1), "returncode": rc,
            "folds_done": N_SUBJECTS - len(left), "code": code_state()}
        manifest_path.write_text(json.dumps(manifest, indent=1))
        print(f"  -> rc {rc}, {N_SUBJECTS - len(left)}/{N_SUBJECTS} folds done, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if left:
            print("  !! folds still missing; stopping so the failure is looked at", flush=True)
            return 1
    print("grid complete", flush=True)
    return 0


def cmd_status(args):
    root = Path(args.root)
    done = 0
    for arch, norm, seed in cells():
        n = N_SUBJECTS - len(missing_folds(root, arch, norm, seed))
        done += n
        print(f"{arch:15s} {norm:13s} seed {seed}: {n:2d}/{N_SUBJECTS}")
    total = len(ARCHS) * len(NORMS) * len(SEEDS) * N_SUBJECTS
    print(f"folds {done}/{total}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "status"])
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--max_parallel", type=int, default=2)
    args = p.parse_args()
    sys.exit({"run": cmd_run, "status": cmd_status}[args.command](args) or 0)


if __name__ == "__main__":
    main()
