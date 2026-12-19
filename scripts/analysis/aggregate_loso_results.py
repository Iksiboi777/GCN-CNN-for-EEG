"""Aggregate LOSO runs into one report per run, plus a comparison across runs.

Grouping variable: SUBJECT. Each fold holds out one subject (leave-one-subject-out), so the
spread reported is across subjects (n = folds), never across epochs.

    python scripts/analysis/aggregate_loso_results.py                       # every LOSO run of the last 10 days
    python scripts/analysis/aggregate_loso_results.py --days 30
    python scripts/analysis/aggregate_loso_results.py --model GCN_DE_1s --attempt 174
    python scripts/analysis/aggregate_loso_results.py --list                # what exists, no files written

Run with the project venv (``.venv``): the saved .npy files are numpy-2 pickles.
Per run it writes FINAL_EXTENDED_REPORT.txt and three figure sets into
Results/<model>/<attempt>/.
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


def plot_training_batches(run, subject_histories, val_label):
    """Training curves in 3 batches (Subjects 1-5, 6-10, 11-15) saved into the run folder."""
    batches = [
        (range(1, 6), "Batch_1_Subjects_1-5"),
        (range(6, 11), "Batch_2_Subjects_6-10"),
        (range(11, 16), "Batch_3_Subjects_11-15"),
    ]
    for subjects, batch_name in batches:
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))

        has_data = False
        colors = plt.cm.tab10(np.linspace(0, 1, 5))

        for i, sub_id in enumerate(subjects):
            if sub_id in subject_histories:
                hist = subject_histories[sub_id]
                epochs = range(1, len(hist['train_acc']) + 1)
                color = colors[i]

                # Plot Accuracy
                axes[0].plot(epochs, hist['val_acc'], label=f"S{sub_id} {val_label}",
                             color=color, linestyle='-', linewidth=2)
                axes[0].plot(epochs, hist['train_acc'], label=f"S{sub_id} Train",
                             color=color, linestyle='--', alpha=0.5, linewidth=1)

                # Plot Loss
                axes[1].plot(epochs, hist['val_loss'], label=f"S{sub_id} {val_label}",
                             color=color, linestyle='-', linewidth=2)
                axes[1].plot(epochs, hist['train_loss'], label=f"S{sub_id} Train",
                             color=color, linestyle='--', alpha=0.5, linewidth=1)

                has_data = True

        if not has_data:
            plt.close()
            continue

        # Formatting Subplot 1 (Accuracy)
        axes[0].set_title(f"{batch_name} - Accuracy Evolution")
        axes[0].set_xlabel("Epochs")
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].legend(loc='lower right', ncol=2, fontsize='small')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim(0, 105)

        # Formatting Subplot 2 (Loss)
        axes[1].set_title(f"{batch_name} - Loss Evolution")
        axes[1].set_xlabel("Epochs")
        axes[1].set_ylabel("Loss")
        axes[1].legend(loc='upper right', ncol=2, fontsize='small')
        axes[1].grid(True, alpha=0.3)

        fig.suptitle(f"{run.label()} - '{val_label}' is the model-selection split, not the held-out subject")
        save_path = run.results / f"Combined_Plot_{batch_name}.png"
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()


def plot_subject_accuracies(run, subject_scores):
    """Bar chart of accuracy per held-out subject with mean and SD (ddof=0) indication."""
    if not subject_scores:
        return

    ids = sorted(subject_scores.keys())
    accuracies = [subject_scores[i] for i in ids]
    mean_acc = np.mean(accuracies)
    std_dev = np.std(accuracies)

    plt.figure(figsize=(12, 6))

    bars = plt.bar(ids, accuracies, color='#4c72b0', edgecolor='black', alpha=0.85, width=0.6, label='Subject Acc')
    plt.axhline(mean_acc, color='#c44e52', linestyle='--', linewidth=2, label=f'Mean over subjects: {mean_acc:.2f}%')
    plt.axhspan(mean_acc - std_dev, mean_acc + std_dev, color='#c44e52', alpha=0.1,
                label=f'SD across subjects (ddof=0): ±{std_dev:.2f}')

    plt.title(f"Subject-wise Accuracy Distribution (LOSO, {len(ids)} folds)\n{run.label()}", fontsize=14, pad=15)
    plt.xlabel("Held-out subject ID", fontsize=12)
    plt.ylabel("Accuracy (%)", fontsize=12)
    plt.xticks(ids)
    plt.ylim(0, 105)  # Cap at 105 to leave room for text
    plt.legend(loc='lower right', frameon=True)
    plt.grid(axis='y', linestyle='--', alpha=0.4)

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 1,
                 f'{height:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold', color='#333333')

    plt.tight_layout()
    plt.savefig(run.results / "Subject_Accuracy_BarChart.png", dpi=150)
    plt.close()


def training_time_summary(run):
    """(mean, sd0, folds_done) parsed from the LOSO_Global_Summary.txt train.py wrote, or None."""
    p = run.results / "LOSO_Global_Summary.txt"
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"Global LOSO Average: ([\d.]+)% \(\+/- ([\d.]+)%\)", text)
    f = re.search(r"Folds aggregated: (\d+)/", text)
    return (float(m.group(1)), float(m.group(2)), int(f.group(1))) if m and f else None


def aggregate_run(run):
    """Write the report and figures for one LOSO run; return one comparison-table row."""
    setup = C.read_setup(run)
    scores, y_all_true, y_all_pred, metas, histories = {}, [], [], {}, {}
    per_subject, disagree, acc_mismatch = {}, [], []

    for sub_id in range(1, C.N_SUBJECTS + 1):
        pred = C.load_predictions(run, sub_id)
        hist = C.load_history(run, sub_id)
        if hist:
            histories[sub_id] = hist
        if pred is None:
            continue
        y_true, y_pred = pred["y_true"], pred["y_pred"]
        acc = accuracy_score(y_true, y_pred) * 100
        scores[sub_id] = acc
        metas[sub_id] = pred["meta"]
        y_all_true.extend(y_true)
        y_all_pred.extend(y_pred)
        if pred["errors_agree"] is False:
            disagree.append(sub_id)
        if "acc" in pred["meta"] and abs(float(pred["meta"]["acc"]) - acc) > 0.01:
            acc_mismatch.append(sub_id)
        per_subject[sub_id] = {
            "acc": acc,
            "report": classification_report(y_true, y_pred, labels=LABELS, target_names=C.CLASS_NAMES,
                                            zero_division=0),
            "cm": confusion_matrix(y_true, y_pred, labels=LABELS),
        }

    n_done = len(scores)
    row = dict(run=run, folds=n_done, mean=np.nan, sd0=np.nan, sem=np.nan, pooled=np.nan,
               norm=setup.get("norm", "?"), sel=setup.get("selection_criterion", "?"),
               window=setup.get("window_size", "?"), seed=setup.get("seed", "?"), flags=[])
    if not n_done:
        row["flags"].append("no predictions")
        return row

    val_label = "Val"
    plot_training_batches(run, histories, val_label)
    plot_subject_accuracies(run, scores)

    y_true_all, y_pred_all = np.array(y_all_true), np.array(y_all_pred)
    pooled = accuracy_score(y_true_all, y_pred_all) * 100
    st = C.spread(scores.values())
    global_report = classification_report(y_true_all, y_pred_all, labels=LABELS, target_names=C.CLASS_NAMES,
                                          zero_division=0)
    global_cm = confusion_matrix(y_true_all, y_pred_all, labels=LABELS)
    priors = np.bincount(y_true_all, minlength=3) / len(y_true_all)

    complete = n_done == C.N_SUBJECTS
    leaky = [k for k, m in metas.items() if m.get("leaky_selection")]
    has_meta = [k for k, m in metas.items() if "leaky_selection" in m]
    row.update(mean=st["mean"], sd0=st["sd0"], sem=st["sem"], pooled=pooled)
    if not complete:
        row["flags"].append(f"PARTIAL {n_done}/{C.N_SUBJECTS}")
    if leaky:
        row["flags"].append("LEAKY-SELECTION")
    if len(has_meta) < n_done:
        row["flags"].append("selection-unrecorded")

    ts = training_time_summary(run)
    if ts is None:
        xcheck = "no LOSO_Global_Summary.txt to compare against"
    else:
        same = abs(ts[0] - st["mean"]) < 0.006 and abs(ts[1] - st["sd0"]) < 0.006 and ts[2] == n_done
        xcheck = (f"training-time summary says {ts[0]:.2f}% +/- {ts[1]:.2f}% over {ts[2]} folds -> "
                  + ("REPRODUCED" if same else "DIFFERS (summary may predate a resumed fold)"))
        if not same:
            row["flags"].append("summary-differs")

    best_epochs = [int(m["best_epoch"]) for m in metas.values() if "best_epoch" in m]
    out = run.results / "FINAL_EXTENDED_REPORT.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"      COMPREHENSIVE LOSO ANALYSIS: {run.label()}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Generated {time.strftime('%Y-%m-%d %H:%M')} from the prediction files on disk.\n")
        f.write("Grouping variable: held-out SUBJECT (leave-one-subject-out). Offline evaluation.\n\n")
        if not complete:
            f.write(f"!! INCOMPLETE: {n_done}/{C.N_SUBJECTS} folds. Everything below is over the completed folds\n"
                    "!! only and is NOT a valid LOSO score.\n\n")
        if leaky:
            f.write(f"!! LEAKY SELECTION in folds {leaky}: best epoch chosen on the test split -> optimistic.\n\n")

        f.write("--- 1. CONFIGURATION (training_setup.txt of this run) & PROTOCOL ---\n")
        if setup:
            for k, v in setup.items():
                f.write(f"{k:<25}: {v}\n")
        else:
            f.write("training_setup.txt not found -- configuration unknown.\n")
        sel_splits = sorted({str(m.get("selection_split")) for m in metas.values() if "selection_split" in m})
        f.write(f"{'selection split':<25}: {', '.join(sel_splits) if sel_splits else 'NOT RECORDED (older run)'}\n")
        if best_epochs:
            f.write(f"{'best epoch (median, range)':<25}: {int(np.median(best_epochs))} "
                    f"({min(best_epochs)}-{max(best_epochs)}) of up to {setup.get('epochs', '?')}\n")
        if setup.get("norm") == "full_session":
            f.write("NOTE: norm=full_session z-scores every subject, including the held-out one, with its own\n"
                    "      full-session statistics (transductive). Valid offline; not an online-achievable score.\n")
        f.write("\n")

        f.write("--- 2. GLOBAL PERFORMANCE SUMMARY ---\n")
        f.write(f"Folds (subjects)          : {n_done}/{C.N_SUBJECTS}\n")
        f.write(f"Mean of per-subject acc   : {st['mean']:.2f}%   <- the headline LOSO number\n")
        f.write(f"SD across subjects        : {st['sd0']:.2f}% (ddof=0, as in LOSO_Global_Summary.txt) | "
                f"{st['sd1']:.2f}% (ddof=1)\n")
        f.write(f"SEM across subjects       : {st['sem']:.2f}%  (= SD ddof=1 / sqrt({n_done}))\n")
        f.write(f"Pooled accuracy           : {pooled:.2f}%   (all epochs pooled; weights subjects by sample count)\n")
        f.write(f"Best / worst subject      : {max(scores.values()):.2f}% / {min(scores.values()):.2f}%\n")
        f.write("Chance                    : majority-class rate "
                f"{100 * priors.max():.2f}% (class priors "
                + " / ".join(f"{100 * p:.1f}%" for p in priors)
                + "); uniform 33.33%. No permutation baseline was computed.\n\n")

        f.write("Global Classification Report:\n")
        f.write(global_report)
        f.write("\nGlobal Confusion Matrix (rows = true, cols = predicted):\n")
        f.write(np.array2string(global_cm, separator=', '))
        f.write("\n\n")

        f.write("--- 3. INDIVIDUAL SUBJECT MATRICES & REPORTS ---\n")
        for sub_id in sorted(per_subject):
            data = per_subject[sub_id]
            f.write(f"\n{'=' * 20} SUBJECT {sub_id} (Acc: {data['acc']:.2f}%) {'=' * 20}\n")
            f.write("Confusion Matrix:\n")
            f.write(np.array2string(data['cm'], separator=', '))
            f.write("\n\nClassification Report:\n")
            f.write(data['report'])
            f.write("\n")

        f.write("\n--- 4. INTEGRITY CHECKS ---\n")
        f.write(f"Results/ vs Errors/ predictions identical : "
                f"{'all folds' if not disagree else 'DIFFER in folds ' + str(disagree)}\n")
        f.write(f"Recomputed acc == stored acc              : "
                f"{'all folds' if not acc_mismatch else 'DIFFER in folds ' + str(acc_mismatch)}\n")
        f.write(f"Cross-check                               : {xcheck}\n")
    if disagree:
        row["flags"].append("errors-vs-results-differ")
    if acc_mismatch:
        row["flags"].append("acc-mismatch")

    plt.figure(figsize=(8, 6))
    sns.heatmap(global_cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Neg', 'Neu', 'Pos'], yticklabels=['Neg', 'Neu', 'Pos'])
    plt.title(f"Global Confusion Matrix ({run.label()})\nMean over subjects: {st['mean']:.2f}% "
              f"(SD {st['sd0']:.2f}, n={n_done})")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(run.results / "Global_Confusion_Matrix.png")
    plt.close()
    row["report"] = C.rel(out)
    return row


def print_table(rows, title):
    print(f"\n{title}")
    head = f"{'model':<22}{'attempt':>8}{'folds':>7}{'mean%':>8}{'SD0':>7}{'SEM':>7}{'pooled%':>9}  {'norm':<13}{'select':<9}flags"
    print(head)
    print("-" * len(head))
    for r in rows:
        run = r["run"]
        print(f"{run.model:<22}{run.attempt:>8}{r['folds']:>4}/{C.N_SUBJECTS:<2}"
              f"{r['mean']:>8.2f}{r['sd0']:>7.2f}{r['sem']:>7.2f}{r['pooled']:>9.2f}  "
              f"{r['norm']:<13}{r['sel']:<9}{'; '.join(r['flags'])}")


def list_runs(runs):
    print(f"{'model':<22}{'attempt':>8}  {'kind':<16}{'LOSO folds':>10}  last written")
    for run in runs:
        folds = f"{len(run.folds())}/{C.N_SUBJECTS}" if run.kind == "loso" else "-"
        print(f"{run.model:<22}{run.attempt:>8}  {run.kind:<16}{folds:>10}  "
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(run.newest()))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_run_args(parser)
    parser.add_argument("--list", action="store_true", help="list runs (LOSO and session-holdout) and exit")
    parser.add_argument("--commands", action="store_true",
                        help="print ready-to-run analyze_de_error / analyze_per_trial commands for the selected runs and exit")
    args = parser.parse_args()

    if args.list:
        list_runs(C.select_runs(args))
        return
    if args.commands:
        print("\n".join(C.diagnostic_commands(C.select_runs(args))))
        return

    runs = C.select_runs(args, kinds=("loso",))
    if not runs:
        print(f"No LOSO runs found (last {args.days:g} days). Try --days 30 or --list.")
        return
    rows = []
    for run in runs:
        print(f"[{run.label()}] aggregating ...")
        row = aggregate_run(run)
        rows.append(row)
        if row.get("report"):
            print(f"    -> {row['report']}")
        else:
            print("    -> no prediction files; skipped")

    rows = [r for r in rows if r["folds"]]
    if rows:
        print_table(rows, "LOSO comparison (mean/SD/SEM are across held-out subjects; SD0 = ddof 0)")
        print("\nOnly rows with the same window (the _1s/_4s in the model name), norm and select rule are like-for-like.")
        print("Offline, transductively-normalised (norm=full_session) results are upper bounds, not online claims.")


if __name__ == "__main__":
    main()


# import os
# import json
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# # --- CONFIGURATION ---
# MODEL_NAME = "Adaptive_DGCNN_DE_4s"
# ATTEMPT_ID = "Attempt_129_LOSO_Parallel"

# # Directories
# RESULTS_ROOT = f"Results/{MODEL_NAME}/{ATTEMPT_ID}" 
# OUTPUT_DIR = os.path.join(RESULTS_ROOT, "aggregated_visuals")
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# CONFIG_FILE = "run_config.json"

# def load_all_histories():
#     """
#     Loads evolution_history.npy for all 15 subjects.
#     Returns a dictionary: { sub_id: { 'preds': [epoch_arrays], 'true': np.array } }
#     """
#     subjects_data = {}
    
#     print(f"--- Loading Histories: {MODEL_NAME}/{ATTEMPT_ID} ---")
    
#     for sub_id in range(1, 16):
#         res_sub_dir = os.path.join(RESULTS_ROOT, f"Subject_{sub_id}")
#         hist_path = os.path.join(res_sub_dir, "evolution_history.npy")
        
#         if os.path.exists(hist_path):
#             try:
#                 data = np.load(hist_path, allow_pickle=True).item()
#                 subjects_data[sub_id] = {
#                     'preds': data['preds_history'],      # List of arrays
#                     'true_labels': data['true_labels']   # Array
#                 }
#                 print(f"  Subject {sub_id}: Loaded {len(data['preds_history'])} epochs.")
#             except Exception as e:
#                 print(f"  Subject {sub_id}: Error loading ({e})")
#         else:
#             print(f"  Subject {sub_id}: [MISSING HISTORY]")

#     return subjects_data

# def synchronize_histories(subjects_data):
#     """
#     finds the lowest number of epochs any subject completed.
#     Truncates all other subjects to this length.
#     """
#     if not subjects_data:
#         return 0, {}

#     # Find minimum epoch count
#     lengths = [len(d['preds']) for d in subjects_data.values()]
#     cutoff = min(lengths)
    
#     print(f"\n[SYNCHRONIZATION] Lowest epoch count found: {cutoff}")
#     print(f"Trimming all subjects to first {cutoff} epochs locally for visualization...")
    
#     # Create synchronized version
#     synced_data = {}
#     for sub_id, data in subjects_data.items():
#         synced_data[sub_id] = {
#             'preds': data['preds'][:cutoff],
#             'true_labels': data['true_labels']
#         }
        
#     return cutoff, synced_data

# def generate_error_heatmap(cutoff, subjects_data):
#     """
#     Generates a Heatmap: Rows = Subjects, Cols = Epochs
#     Cell Color = Accuracy
#     """
#     print("Generating Error Heatmap...")
    
#     subject_ids = sorted(subjects_data.keys())
#     matrix = np.zeros((len(subject_ids), cutoff))
    
#     for i, sub_id in enumerate(subject_ids):
#         true_y = np.array(subjects_data[sub_id]['true_labels'])
        
#         for epoch in range(cutoff):
#             pred_y = np.array(subjects_data[sub_id]['preds'][epoch])
            
#             # Calculate Accuracy
#             acc = accuracy_score(true_y, pred_y)
#             matrix[i, epoch] = acc * 100 # Convert to percentage

#     # Plotting
#     plt.figure(figsize=(15, 8))
#     sns.heatmap(matrix, annot=False, cmap='RdYlGn', vmin=33, vmax=100,
#                 xticklabels=5, yticklabels=subject_ids)
    
#     plt.title(f"Validation Accuracy per Subject over {cutoff} Epochs (LOSO)")
#     plt.xlabel("Epoch")
#     plt.ylabel("Subject ID")
    
#     save_path = os.path.join(OUTPUT_DIR, "Global_Error_Heatmap.png")
#     plt.savefig(save_path, dpi=150)
#     plt.close()
#     print(f"  -> Saved: {save_path}")

# def generate_global_cm_evolution(cutoff, subjects_data):
#     """
#     Generates Confusion Matrices for specific epochs by concatenating
#     data from ALL subjects at that specific epoch index.
#     """
#     print("Generating Global CM Evolution...")
    
#     # Determine epochs to plot (Start, Mid points, End)
#     # We want roughly 6 snapshots
#     indices = np.linspace(0, cutoff-1, 6, dtype=int)
#     indices = sorted(list(set(indices))) # Remove duplicates
    
#     fig, axes = plt.subplots(1, len(indices), figsize=(22, 4))
    
#     class_names = ['Neg', 'Neu', 'Pos'] # Assumption based on data
    
#     for i, epoch_idx in enumerate(indices):
#         # 1. Aggregate ALL subjects for this specific epoch
#         all_true = []
#         all_pred = []
        
#         for sub_id in sorted(subjects_data.keys()):
#             all_true.extend(subjects_data[sub_id]['true_labels'])
#             all_pred.extend(subjects_data[sub_id]['preds'][epoch_idx])
            
#         # 2. Compute CM
#         cm = confusion_matrix(all_true, all_pred)
#         acc = accuracy_score(all_true, all_pred) * 100
        
#         # 3. Plot
#         ax = axes[i] if len(indices) > 1 else axes
#         sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
#                     xticklabels=class_names, yticklabels=class_names)
        
#         ax.set_title(f"Epoch {epoch_idx+1}\nGlobal Acc: {acc:.1f}%")
#         ax.set_xlabel("Predicted")
#         if i == 0: ax.set_ylabel("True")

#     plt.suptitle(f"Global Model Evolution (Aggregated across {len(subjects_data)} Subjects)", fontsize=14)
#     plt.tight_layout()
    
#     save_path = os.path.join(OUTPUT_DIR, "Global_CM_Evolution.png")
#     plt.savefig(save_path, dpi=150)
#     plt.close()
#     print(f"  -> Saved: {save_path}")

# def main():
#     if not os.path.exists(RESULTS_ROOT):
#         print(f"Results directory not found: {RESULTS_ROOT}")
#         return

#     # 1. Load Raw Data
#     raw_data = load_all_histories()
#     if not raw_data:
#         print("No Data found.")
#         return

#     # 2. Sync (Cutoff logic)
#     cutoff, synced_data = synchronize_histories(raw_data)
    
#     if cutoff == 0:
#         print("Cutoff is 0. Cannot visualize.")
#         return

#     # 3. Visuals
#     generate_error_heatmap(cutoff, synced_data)
#     generate_global_cm_evolution(cutoff, synced_data)
    
#     print("\n[DONE] All aggregated visualizations generated.")

# if __name__ == "__main__":
#     main()