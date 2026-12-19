"""Where does a session-holdout (_Phase2) model fail? Confusion matrix + errors per subject.

    python scripts/analysis/analyze_de_error.py --run_id 168 --model_type GCN --window_size 1s
    python scripts/analysis/analyze_de_error.py --run_id 145 --model_type ADAPTIVE_DGCNN --window_size 4s   # -> not Phase2, exits with a hint

Session-holdout = train on sessions 1+2, test on session 3, all 15 subjects pooled in one
prediction file. The grouping variable for the per-subject plot is therefore reconstructed from
the dataset order; that is only done after PROVING the saved labels equal the session-3 labels
in that order (a length match alone would not catch a mis-ordered reconstruction).

LOSO runs (--mode sub_indep) have one file per held-out subject already: use
aggregate_loso_results.py for those.

Writes two PNGs into Results/<model>/<attempt>/.
"""
import argparse
import sys

import _common as C  # selects the Agg backend; must precede pyplot
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

MODEL_TYPES = ['GCN', 'DGCNN', 'GraphSAGE', 'ADAPTIVE_DGCNN']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run_id', type=int, required=True, help="Attempt ID (e.g., 168)")
    parser.add_argument('--model_type', type=str, default='GCN', choices=MODEL_TYPES,
                        help="Model family; the folder searched is <model_type>_DE_<window_size>")
    parser.add_argument('--window_size', type=str, default='4s', choices=['1s', '4s'])
    parser.add_argument('--mode', type=str, default='sub_dep', choices=['sub_dep', 'sub_indep'])
    args = parser.parse_args()

    if args.mode == 'sub_indep':
        sys.exit("LOSO runs keep one prediction file per held-out subject; use aggregate_loso_results.py.")

    model_name = f"{args.model_type}_DE_{args.window_size}"
    run = C.resolve_run(args.run_id, model=model_name, kinds=("session_holdout",))
    data = C.load_predictions(run)
    if data is None:
        sys.exit(f"No predictions.npy under {C.rel(run.errors)} -- did training finish?")
    y_true, y_pred = data['y_true'], data['y_pred']
    print(f"Loaded {len(y_true)} predictions from {C.rel(run.errors)}")

    # Reconstruct metadata (Subjects/Sessions) in training order and prove it lines up
    bundle = C.load_metadata(args.window_size)
    test_mask = (bundle.sessions == 3)
    test_subjects = bundle.subjects[test_mask]
    if len(test_subjects) != len(y_true) or not np.array_equal(bundle.y[test_mask], y_true):
        sys.exit(f"Saved labels do not match the session-3 labels of the {args.window_size} data "
                 f"(data: {len(test_subjects)}, preds: {len(y_true)}). Wrong --window_size, or a different test split? "
                 "Refusing to attribute errors to subjects.")

    # --- Metrics ---
    print("\n" + "=" * 30)
    print(f"Analysis for {run.label()}  (test = session 3, pooled over subjects)")
    print("=" * 30)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=C.CLASS_NAMES, zero_division=0))

    # --- Visualization 1: Confusion Matrix ---
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Neg', 'Neu', 'Pos'], yticklabels=['Neg', 'Neu', 'Pos'])
    plt.title(f"Confusion Matrix ({run.label()})")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    cm_path = run.results / "de_error_confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()

    # --- Visualization 2: Errors per Subject ---
    errors = (y_pred != y_true)
    error_subjects = test_subjects[errors]

    # Calculate error rate per subject
    unique_subs = np.unique(test_subjects)
    error_rates = []
    for sub in unique_subs:
        sub_mask = (test_subjects == sub)
        total_sub = np.sum(sub_mask)
        err_sub = np.sum(errors & sub_mask)
        error_rates.append(err_sub / total_sub * 100)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist(error_subjects, bins=np.arange(1, 17) - 0.5, rwidth=0.8, color='salmon', edgecolor='black')
    plt.title("Total Error Count per Subject")
    plt.xlabel("Subject ID")
    plt.ylabel("Count")
    plt.xticks(range(1, 16))
    plt.grid(axis='y', alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.bar(unique_subs, error_rates, color='skyblue', edgecolor='black')
    plt.title("Error Rate (%) per Subject")
    plt.xlabel("Subject ID")
    plt.ylabel("Error Rate (%)")
    plt.xticks(range(1, 16))
    plt.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    sub_path = run.results / "de_error_per_subject.png"
    plt.savefig(sub_path, dpi=150)
    plt.close()

    print(f"Across-subject error rate: mean {np.mean(error_rates):.2f}%  SD(ddof=0) {np.std(error_rates):.2f}  "
          f"(n={len(unique_subs)} subjects, one session-3 test set each)")
    print(f"Saved: {C.rel(cm_path)}\nSaved: {C.rel(sub_path)}")


if __name__ == "__main__":
    main()
