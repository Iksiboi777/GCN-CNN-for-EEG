"""Audit finished training attempts under Results/ -- aggregates only, no per-subject rows.

    python scripts/experiments/run_audit.py runs [--since 2026-09-15]
    python scripts/experiments/run_audit.py rules GCN_DE_1s:170 ADAPTIVE_DGCNN_DE_1s:171
    python scripts/experiments/run_audit.py timing GCN_DE_1s:170 ADAPTIVE_DGCNN_DE_1s:171
    python scripts/experiments/run_audit.py shpick GCN_DE_1s:165,166,167,168

``runs``   lists every attempt since a date with the setup recorded in its own
           training_setup.txt (what actually ran, not what the config says now) and its
           pooled result: LOSO mean +/- SD across subjects, or Session-Holdout pooled accuracy.
``rules``  applies checkpoint rules post hoc to LOSO attempts run with
           --log_heldout_per_epoch (terminal, best val acc, best val loss, held-out oracle).
           The oracle reads held-out labels: a labelled diagnostic, never a result.
``shpick`` for a group of Session-Holdout attempts (one model and window), which attempt
           validation would pick (min val loss, max val acc) against which the test session
           would pick, and the test-selection bonus: how much the best-by-test attempt beats the
           validation pick. It shows the size of the leak if a config were chosen on the test session.
``timing`` wall-clock of a finished LOSO attempt: first fold directory created to last
           file written, divided by the fold-epochs actually trained.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SETUP_KEYS = ("learning_rate", "batch_size", "epochs", "patience", "norm",
              "selection_criterion", "scheduler", "hidden_dim", "num_layers", "seed")
RULES = ["terminal", "best_val_acc", "best_val_loss", "oracle"]


def setup(pdir: Path) -> dict:
    f = pdir / "training_setup.txt"
    d = {}
    if f.exists():
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if ": " in line and not line.startswith("="):
                k, v = line.split(": ", 1)
                d[k.strip()] = v.strip()
    return d


def pooled_accuracy(report: str):
    m = re.search(r"Confusion Matrix:\s*\n(\[\[.*?\]\])", report, re.S)
    if not m:
        return None
    cm = np.array([list(map(int, re.findall(r"\d+", r))) for r in m.group(1).split("\n")])
    return 100 * np.trace(cm) / cm.sum(), int(cm.sum())


def cmd_runs(args):
    cut = dt.datetime.fromisoformat(args.since).timestamp()
    rows = []
    for mdir in sorted((REPO / "Results").iterdir()):
        for a in sorted(mdir.glob("Attempt_*")):
            if a.stat().st_mtime < cut:
                continue
            when = dt.datetime.fromtimestamp(a.stat().st_mtime).strftime("%m-%d %H:%M")
            if "LOSO" in a.name:
                s = setup(REPO / "Params" / mdir.name / a.name / "Subject_1")
                summ = a / "LOSO_Global_Summary.txt"
                if summ.exists():
                    t = summ.read_text(encoding="utf-8", errors="replace")
                    m = re.search(r"Global LOSO Average: ([\d.]+)% \(\+/- ([\d.]+)%\)", t)
                    res = f"LOSO {m.group(1)} +/- {m.group(2)} (SD across subjects)" if m else "LOSO ?"
                    res += " | " + re.search(r"Folds aggregated: (\d+/\d+)", t).group(1) + " folds"
                else:
                    n = len(list(a.glob("Subject_*/final_test_preds_sub*.npy")))
                    res = f"LOSO INCOMPLETE ({n} fold results, no summary)"
            else:
                s = setup(REPO / "Params" / mdir.name / a.name)
                cr = REPO / "Errors" / mdir.name / a.name / "classification_report.txt"
                p = pooled_accuracy(cr.read_text(encoding="utf-8", errors="replace")) if cr.exists() else None
                res = f"SessHold {p[0]:.2f} pooled (n={p[1]}, one run, no spread)" if p else "SessHold no report"
            rows.append((when, mdir.name, a.name, res, {k: s[k] for k in SETUP_KEYS if k in s}))
    for r in sorted(rows):
        print(" | ".join([r[0], r[1], r[2], r[3], str(r[4])]))


def cmd_rules(args):
    res = {}
    for spec in args.runs:
        model, n = spec.split(":")
        root = REPO / "Results" / model / f"Attempt_{n}_LOSO_Parallel"
        crit = setup(REPO / "Params" / model / root.name / "Subject_1").get("selection_criterion", "accuracy")
        A, qc, length, ep = [], [], [], {r: [] for r in RULES}
        for k in range(1, 16):
            h = np.load(root / f"Subject_{k}" / "training_history.npy", allow_pickle=True).item()
            f = np.load(root / f"Subject_{k}" / f"final_test_preds_sub{k}.npy", allow_pickle=True).item()
            if "heldout_acc" not in h:
                continue
            va, vl, ho = map(np.asarray, (h["val_acc"], h["val_loss"], h["heldout_acc"]))
            sel = {"terminal": len(va) - 1, "best_val_acc": int(va.argmax()),
                   "best_val_loss": int(vl.argmin()), "oracle": int(ho.argmax())}
            A.append([ho[sel[r]] for r in RULES])
            for r in RULES:
                ep[r].append(sel[r] + 1)
            length.append(len(va))
            own = "best_val_loss" if crit == "loss" else "best_val_acc"
            qc.append(abs(ho[sel[own]] - f["acc"]) < 1e-6 and sel[own] + 1 == f["best_epoch"])
        print(f"== {spec}: selection criterion used by the run: {crit}; folds with diagnostic {len(A)}/15; "
              f"QC engine score == its own rule: {sum(qc)}/{len(qc)}; epochs run median {int(np.median(length))} "
              f"(min {min(length)}, max {max(length)})" if A else f"== {spec}: no held-out diagnostic")
        if not A:
            continue
        A = np.array(A)
        res[spec] = A.mean(axis=0)
        for j, r in enumerate(RULES):
            print(f"   {r:14s} mean {A[:, j].mean():6.2f}  SD across subjects {A[:, j].std(ddof=1):5.2f}  "
                  f"median selected epoch {np.median(ep[r]):.0f}")
        clean = res[spec][:3]
        print(f"   clean-rule range {clean.max() - clean.min():.2f} | oracle minus best clean rule {res[spec][3] - clean.max():.2f}")
    if len(res) == 2:
        a, b = list(res)
        print("architecture range between the two runs, by rule:",
              {r: round(float(abs(res[a][j] - res[b][j])), 2) for j, r in enumerate(RULES)})


def cmd_timing(args):
    for spec in args.runs:
        model, n = spec.split(":")
        root = REPO / "Results" / model / f"Attempt_{n}_LOSO_Parallel"
        subs = sorted(root.glob("Subject_*"))
        births = [os.stat(s).st_ctime for s in subs]  # creation time on Windows
        ends = [max(os.stat(f).st_mtime for f in s.iterdir()) for s in subs]
        fold_epochs = sum(len(np.load(s / "training_history.npy", allow_pickle=True).item()["val_acc"]) for s in subs)
        wall = (max(ends) - min(births)) / 3600
        par = setup(REPO / "Params" / model / root.name / "Subject_1").get("max_parallel", "?")
        print(f"{spec}: {wall:.2f} h wall, {fold_epochs} fold-epochs, max_parallel {par} -> "
              f"{wall * 3600 / fold_epochs:.1f} s wall per fold-epoch; a 15-fold x 60-epoch cell (900 fold-epochs) "
              f"would take {wall * 3600 / fold_epochs * 900 / 3600:.1f} h at this rate")


def cmd_shpick(args):
    for spec in args.groups:
        model, ns = spec.split(":")
        rows = []
        for n in map(int, ns.split(",")):
            name = f"Attempt_{n}_Phase2"
            h = np.load(REPO / "Results" / model / name / "training_history.npy", allow_pickle=True).item()
            cr = (REPO / "Errors" / model / name / "classification_report.txt").read_text(encoding="utf-8", errors="replace")
            rows.append((n, float(np.min(h["val_loss"])), float(np.max(h["val_acc"])), pooled_accuracy(cr)[0]))
        by = {"min val loss": min(rows, key=lambda r: r[1])[0], "max val acc": max(rows, key=lambda r: r[2])[0],
              "test session": max(rows, key=lambda r: r[3])[0]}
        print(f"{model}: attempts {[r[0] for r in rows]} | picked by " + " | ".join(f"{k}: {v}" for k, v in by.items()))
        for n, vl, va, t in rows:
            print(f"   {n}: min val loss {vl:.4f}  max val acc {va:.2f}  test pooled {t:.2f}")
        t = {r[0]: r[3] for r in rows}
        print(f"   test acc of the val-loss pick {t[by['min val loss']]:.2f}; best of {len(rows)} by test {t[by['test session']]:.2f}; "
              f"test-selection bonus {t[by['test session']] - t[by['min val loss']]:.2f}; spread over attempts {max(t.values()) - min(t.values()):.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("runs")
    r.add_argument("--since", default="2026-09-15")
    r.set_defaults(fn=cmd_runs)
    q = sub.add_parser("shpick")
    q.add_argument("groups", nargs="+", help="MODEL_DIR:ATTEMPT,ATTEMPT,... e.g. GCN_DE_1s:165,166,167,168")
    q.set_defaults(fn=cmd_shpick)
    for name, fn in (("rules", cmd_rules), ("timing", cmd_timing)):
        q = sub.add_parser(name)
        q.add_argument("runs", nargs="+", help="MODEL_DIR:ATTEMPT, e.g. GCN_DE_1s:170")
        q.set_defaults(fn=fn)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
