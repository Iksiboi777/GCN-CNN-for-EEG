"""Report for session-holdout (_Phase2) runs: train on sessions 1+2, test on session 3.

    python scripts/analysis/aggregate_session_holdout_results.py                       # every such run of the last 10 days
    python scripts/analysis/aggregate_session_holdout_results.py --model GCN_DE_1s --attempt 168

This is the session-holdout counterpart of aggregate_loso_results.py. Grouping variable: SUBJECT --
each subject's session-3 recording is one test set, so the spread reported is across the 15 subjects.
It is NOT across independent training runs: one model is trained per run (one seed), so it says nothing
about seed variance. The training set contains the SAME subjects' sessions 1+2, so this is a
within-subject, across-day protocol and is not comparable with LOSO numbers.

Per run it writes SESSION_HOLDOUT_REPORT.txt, SessHold_Subject_Accuracy.png and
SessHold_Confusion_Matrix.png into Results/<model>/<attempt>/, and prints a comparison table.
Run with the project venv (.venv).
"""
import argparse
import re
import time

import _common as C  # selects the Agg backend; must precede pyplot
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

LABELS = [0, 1, 2]


def text_report_accuracy(run):
    """Accuracy (percent, 2-decimal precision) as printed in Errors/.../classification_report.txt."""
    p = run.errors / "classification_report.txt"
    m = re.search(r"^\s*accuracy\s+([\d.]+)", p.read_text(encoding="utf-8", errors="replace"), re.M) if p.exists() else None
    return 100.0 * float(m.group(1)) if m else None


def selection_summary(hist, criterion):
    """(best epoch, epochs run, val acc, val loss) using the run's own selection rule; None if unavailable."""
    if not hist or not hist.get("val_loss"):
        return None
    val_loss, val_acc = np.asarray(hist["val_loss"], float), np.asarray(hist["val_acc"], float)
    best = int(np.argmax(val_acc) if criterion == "accuracy" else np.argmin(val_loss))
    return best + 1, len(val_loss), float(val_acc[best]), float(val_loss[best])


def plot_subject_accuracies(run, scores):
    ids = sorted(scores)
    acc = [scores[i] for i in ids]
    mean, sd = np.mean(acc), np.std(acc)
    plt.figure(figsize=(12, 6))
    bars = plt.bar(ids, acc, color='#4c72b0', edgecolor='black', alpha=0.85, width=0.6, label='Subject session-3 acc')
    plt.axhline(mean, color='#c44e52', linestyle='--', linewidth=2, label=f'Mean over subjects: {mean:.2f}%')
    plt.axhspan(mean - sd, mean + sd, color='#c44e52', alpha=0.1, label=f'SD across subjects (ddof=0): ±{sd:.2f}')
    plt.title(f"Session-holdout accuracy per subject (train S1+S2, test S3; n={len(ids)})\n{run.label()}", fontsize=14, pad=15)
    plt.xlabel("Subject ID", fontsize=12)
    plt.ylabel("Accuracy (%)", fontsize=12)
    plt.xticks(ids)
    plt.ylim(0, 105)
    plt.legend(loc='lower right', frameon=True)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 1, f'{bar.get_height():.1f}',
                 ha='center', va='bottom', fontsize=10, fontweight='bold', color='#333333')
    plt.tight_layout()
    plt.savefig(run.results / "SessHold_Subject_Accuracy.png", dpi=150)
    plt.close()


def aggregate_run(run):
    setup = C.read_setup(run)
    row = dict(run=run, mean=np.nan, sd0=np.nan, sem=np.nan, pooled=np.nan, norm=setup.get("norm", "?"),
               sel=setup.get("selection_criterion", "?"), flags=[])
    pred = C.load_predictions(run)
    if pred is None:
        row["flags"].append("no predictions (interrupted?)")
        return row
    window = setup.get("window_size") or run.model.rsplit("_", 1)[-1]
    bundle = C.load_metadata(window)
    test = bundle.sessions == 3
    y_true, y_pred = pred["y_true"], pred["y_pred"]
    if len(y_true) != int(test.sum()) or not np.array_equal(bundle.y[test], y_true):
        row["flags"].append("labels-misaligned")
        return row
    subjects = bundle.subjects[test]

    scores, per_subject = {}, {}
    for s in np.unique(subjects):
        m = subjects == s
        scores[int(s)] = accuracy_score(y_true[m], y_pred[m]) * 100
        per_subject[int(s)] = confusion_matrix(y_true[m], y_pred[m], labels=LABELS)
    st = C.spread(scores.values())
    pooled = accuracy_score(y_true, y_pred) * 100
    priors = np.bincount(y_true, minlength=3) / len(y_true)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    text_acc = text_report_accuracy(run)
    text_ok = text_acc is not None and abs(text_acc - pooled) <= 0.5
    sel = selection_summary(C.load_history(run), setup.get("selection_criterion", "loss"))
    row.update(mean=st["mean"], sd0=st["sd0"], sem=st["sem"], pooled=pooled)
    if text_acc is not None and not text_ok:
        row["flags"].append("text-report-differs")

    out = run.results / "SESSION_HOLDOUT_REPORT.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"      SESSION-HOLDOUT ANALYSIS: {run.label()}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Generated {time.strftime('%Y-%m-%d %H:%M')} from the prediction files on disk.\n")
        f.write("Protocol: train on sessions 1+2 of all subjects, test on session 3. Grouping variable for the\n"
                "spread: SUBJECT (each subject's session 3 is one test set). One model, one seed: no seed variance.\n"
                "Within-subject, across-day -- NOT comparable with LOSO numbers. Offline evaluation.\n\n")

        f.write("--- 1. CONFIGURATION (training_setup.txt of this run) & PROTOCOL ---\n")
        for k, v in setup.items():
            f.write(f"{k:<25}: {v}\n")
        if not setup:
            f.write("training_setup.txt not found -- configuration unknown.\n")
        f.write("Checkpoint selection      : on held-out TRIALS of sessions 1+2 (per train.run_session_holdout; "
                "this split is not recorded in a per-run file)\n")
        if sel:
            f.write(f"{'best epoch (own rule)':<25}: {sel[0]} of {sel[1]} run (val acc {sel[2]:.2f}%, val loss {sel[3]:.4f})\n")
        f.write("NOTE: every recording, including the test session, is z-scored with its own full-session\n"
                "      statistics (transductive). Valid offline; not an online-achievable score.\n\n")

        f.write("--- 2. GLOBAL PERFORMANCE SUMMARY ---\n")
        f.write(f"Test subjects             : {st['n']}\n")
        f.write(f"Pooled session-3 accuracy : {pooled:.2f}%\n")
        f.write(f"Mean of per-subject acc   : {st['mean']:.2f}%\n")
        f.write(f"SD across subjects        : {st['sd0']:.2f}% (ddof=0) | {st['sd1']:.2f}% (ddof=1)\n")
        f.write(f"SEM across subjects       : {st['sem']:.2f}%  (= SD ddof=1 / sqrt({st['n']}))\n")
        f.write(f"Best / worst subject      : {max(scores.values()):.2f}% / {min(scores.values()):.2f}%\n")
        f.write(f"Chance                    : majority-class rate {100 * priors.max():.2f}% (session-3 class priors "
                + " / ".join(f"{100 * p:.1f}%" for p in priors) + "); uniform 33.33%. No permutation baseline computed.\n\n")
        f.write("Pooled Classification Report:\n")
        f.write(classification_report(y_true, y_pred, labels=LABELS, target_names=C.CLASS_NAMES, zero_division=0))
        f.write("\nPooled Confusion Matrix (rows = true, cols = predicted):\n")
        f.write(np.array2string(cm, separator=', '))
        f.write("\n\n")

        f.write("--- 3. PER-SUBJECT (session 3) ---\n")
        f.write(f"{'subject':<9}{'acc %':>8}   recall Neg / Neu / Pos\n")
        for s in sorted(scores):
            c = per_subject[s]
            rec = c.diagonal() / np.maximum(c.sum(axis=1), 1)
            f.write(f"{s:<9}{scores[s]:>8.2f}   " + " / ".join(f"{100 * r:5.1f}" for r in rec) + "\n")

        f.write("\n--- 4. INTEGRITY CHECKS ---\n")
        f.write("Saved labels == session-3 labels of the dataset, in order : yes (subject attribution is valid)\n")
        f.write("Pooled acc vs Errors/classification_report.txt            : "
                + ("no text report found" if text_acc is None else
                   f"{pooled:.2f}% vs {text_acc:.2f}% (printed to 2 decimals) -> "
                   + ("AGREE" if text_ok else "DIFFER")) + "\n")

    plot_subject_accuracies(run, scores)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Neg', 'Neu', 'Pos'], yticklabels=['Neg', 'Neu', 'Pos'])
    plt.title(f"Pooled session-3 Confusion Matrix ({run.label()})\nMean over subjects: {st['mean']:.2f}% "
              f"(SD {st['sd0']:.2f}, n={st['n']})")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(run.results / "SessHold_Confusion_Matrix.png")
    plt.close()
    row["report"] = C.rel(out)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_run_args(parser)
    args = parser.parse_args()
    runs = C.select_runs(args, kinds=("session_holdout",))
    if not runs:
        print(f"No session-holdout runs found (last {args.days:g} days). Try --days 30.")
        return
    rows = []
    for run in runs:
        row = aggregate_run(run)
        rows.append(row)
        print(f"[{run.label()}] " + (f"-> {row['report']}" if row.get("report") else "skipped: " + "; ".join(row["flags"])))

    rows = [r for r in rows if r.get("report")]
    if rows:
        head = f"{'model':<22}{'attempt':>8}{'pooled%':>9}{'mean%':>8}{'SD0':>7}{'SEM':>7}  {'norm':<13}{'select':<9}flags"
        print("\nSession-holdout comparison (train S1+S2, test S3; SD/SEM across the 15 test subjects; one seed per run)")
        print(head)
        print("-" * len(head))
        for r in rows:
            print(f"{r['run'].model:<22}{r['run'].attempt:>8}{r['pooled']:>9.2f}{r['mean']:>8.2f}{r['sd0']:>7.2f}"
                  f"{r['sem']:>7.2f}  {r['norm']:<13}{r['sel']:<9}{'; '.join(r['flags'])}")
        print("\nOnly rows with the same window (_1s/_4s) and select rule are like-for-like. Not comparable with LOSO.")


if __name__ == "__main__":
    main()
