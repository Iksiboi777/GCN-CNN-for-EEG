"""Scrape accuracy out of the classification_report.txt files that training saved.

This is a deliberately independent path from aggregate_loso_results.py, which recomputes
accuracy from the prediction arrays: this one reads only the text reports, so agreement
between the two is a real check. Precision is what sklearn printed (2 decimals, so each
value is good to +/-0.005 = +/-0.5 percentage points).

Grouping variable: SUBJECT for LOSO runs (one report per held-out subject). A session-holdout
(_Phase2) run has ONE report pooled over all 15 subjects, so it has no across-subject spread.

    python scripts/analysis/aggregate_results.py                      # every run of the last 10 days
    python scripts/analysis/aggregate_results.py --model GCN_DE_1s --attempt 174 --per-subject
    python scripts/analysis/aggregate_results.py --legacy Errors/GraphSAGE_Advanced_1s/Attempt_65_FullDataset

Missing reports are reported as missing and left OUT of every mean (they used to count as 0.0).
"""
import argparse
import re
from pathlib import Path

import _common as C
import numpy as np

ACC_RE = re.compile(r"^\s*accuracy\s+([\d.]+)", re.M)


def extract_accuracy_from_report(file_path):
    """Percent accuracy from a classification_report.txt, or None if the file/line is absent."""
    file_path = Path(file_path)
    if not file_path.exists():
        return None
    match = ACC_RE.search(file_path.read_text(encoding="utf-8", errors="replace"))
    return 100.0 * float(match.group(1)) if match else None


def fmt(value, width=10):
    return f"{'n/a':<{width}}" if value is None or np.isnan(value) else f"{value:<{width}.2f}"


def summarise_loso(run, per_subject):
    scores = {k: extract_accuracy_from_report(run.errors / f"Subject_{k}" / "classification_report.txt")
              for k in range(1, C.N_SUBJECTS + 1)}
    found = {k: v for k, v in scores.items() if v is not None}
    missing = C.N_SUBJECTS - len(found)
    if not found:
        print(f"[{run.label()}] no classification_report.txt found")
        return
    st = C.spread(found.values())
    print(f"[{run.label()}] LOSO reports {len(found)}/{C.N_SUBJECTS}: mean {st['mean']:.2f}%  "
          f"SD(ddof=0) {st['sd0']:.2f}  SEM {st['sem']:.2f}  range {min(found.values()):.2f}-{max(found.values()):.2f}"
          + (f"   !! {missing} MISSING, excluded from the mean" if missing else ""))
    if per_subject:
        for k, v in scores.items():
            print(f"    Sub {k:<3} {fmt(v)}")


def summarise_session_holdout(run):
    acc = extract_accuracy_from_report(run.errors / "classification_report.txt")
    if acc is None:
        print(f"[{run.label()}] no classification_report.txt found")
    else:
        print(f"[{run.label()}] session-holdout (train S1+S2, test S3), pooled over {C.N_SUBJECTS} subjects: "
              f"{acc:.2f}%  (one report, no across-subject spread)")


def legacy_table(base):
    """Original layout: <base>/Sub<i>/Test<s>/classification_report.txt (hold out session s)."""
    base = Path(base)
    print(f"{'Subject':<10} | {'Sess 1 Acc':<10} | {'Sess 2 Acc':<10} | {'Sess 3 Acc':<10} | {'Average':<10}")
    print("-" * 65)
    means, missing = [], 0
    for sub_id in range(1, C.N_SUBJECTS + 1):
        scores = [extract_accuracy_from_report(base / f"Sub{sub_id}" / f"Test{s}" / "classification_report.txt")
                  for s in (1, 2, 3)]
        present = [s for s in scores if s is not None]
        missing += 3 - len(present)
        avg = float(np.mean(present)) if present else None
        if avg is not None:
            means.append(avg)
        print(f"Sub {sub_id:<6} | {fmt(scores[0])} | {fmt(scores[1])} | {fmt(scores[2])} | {fmt(avg)}")
    print("-" * 65)
    print(f"GLOBAL DATASET AVERAGE: {np.mean(means):.2f}%  over {len(means)} subjects with any report"
          if means else "No reports found.")
    if missing:
        print(f"!! {missing} of {3 * C.N_SUBJECTS} reports missing -- excluded, not counted as 0.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_run_args(parser)
    parser.add_argument("--per-subject", action="store_true", help="also print one line per LOSO fold")
    parser.add_argument("--legacy", metavar="DIR", help="old Sub<i>/Test<s> layout, e.g. Errors/<model>/<attempt>")
    args = parser.parse_args()

    if args.legacy:
        legacy_table(args.legacy)
        return
    runs = C.select_runs(args)
    if not runs:
        print(f"No runs found (last {args.days:g} days). Try --days 30.")
    for run in runs:
        (summarise_loso(run, args.per_subject) if run.kind == "loso" else summarise_session_holdout(run))


if __name__ == "__main__":
    main()
