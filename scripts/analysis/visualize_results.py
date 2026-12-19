# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# import os
# import json

# def plot_session_drift_comparison(results_root, subject_id):
#     """
#     Plots the Confusion Matrices of the 3 session holdouts side-by-side.
#     Allows us to see which session has the most 'geometric drift'.
#     """
#     sessions = [1, 2, 3]
#     fig, axes = plt.subplots(1, 3, figsize=(18, 5))
#     fig.suptitle(f"Subject {subject_id}: Cross-Session Generalization Drift", fontsize=16)

#     class_names = ['Negative', 'Neutral', 'Positive']

#     for i, test_sess in enumerate(sessions):
#         # Path to the specific permutation results
#         p_tag = f"TestSess_{test_sess}"
#         matrix_path = os.path.join(results_root, p_tag, "predictions.npy")
        
#         if not os.path.exists(matrix_path):
#             print(f"Warning: Matrix for Test Session {test_sess} not found.")
#             axes[i].text(0.5, 0.5, f"Missing Session {test_sess}", ha='center')
#             continue

#         cm = np.load(matrix_path)
#         # Normalize by row (true labels) to show recall percentage
#         cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

#         sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap='Blues', ax=axes[i],
#                     xticklabels=class_names, yticklabels=class_names, cbar=False)
        
#         axes[i].set_title(f"Held-out: Session {test_sess}")
#         axes[i].set_xlabel("Predicted")
#         axes[i].set_ylabel("True")

#     plt.tight_layout(rect=[0, 0.03, 1, 0.95])
#     save_path = f"Subject_{subject_id}_Session_Drift_Report.png"
#     plt.savefig(save_path)
#     print(f"Drift report saved to {save_path}")
#     plt.show()

# # Example Usage (Run this after train_sage_advanced.py completes):
# plot_session_drift_comparison("Errors/GraphSAGE_DE_1s/Attempt_81_Phase2", subject_id=1)



"""Group-level view of what the trained input gains look like, one figure per run.

    python scripts/analysis/visualize_results.py                       # every run of the last 10 days
    python scripts/analysis/visualize_results.py --model GraphSAGE_DE_4s --attempt 146

Reads only the saved best_model_checkpoint.pth state dicts (no model is rebuilt, so it works
for every architecture) and writes viz_<model>_<attempt>.png into Analysis_Results/Checkpoint_Viz/.
Left: scalp map of the mean |input gain| across the run's checkpoints (one per LOSO fold; one
for a session-holdout run). Right: mean |input gain| per input feature (5 DE bands, then their
rolling variance), error bars = SD across checkpoints.

Read it as what the network learned to amplify or silence at its input (the AGLI gain, which
gets a heavier weight decay), not as a causal importance. LOSO checkpoints share most of their
training subjects, so the SD across them is spread across training-set variants, not sampling
error. (The previous version read `sage1.lin_l.weight`, which is shared across electrodes and so
cannot say anything spatial, and drew the polar .locs columns as x/y.)
"""
import argparse
from pathlib import Path

import _common as C  # selects the Agg backend; must precede pyplot
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = C.REPO / "Analysis_Results" / "Checkpoint_Viz"


def collect_gains(run):
    """(gain key, list of |gain| arrays of shape (62, n_features)) from the run's checkpoints."""
    paths = sorted(run.params.glob("Subject_*/best_model_checkpoint.pth")) or [run.params / "best_model_checkpoint.pth"]
    key, gains = None, []
    for path in paths:
        if not path.exists():
            continue
        found = C.find_gain(C.load_state_dict(path))
        if found:
            key = found[0]
            gains.append(found[1])
    return key, gains


def visualize_run(run, out_dir):
    key, gains = collect_gains(run)
    if not gains:
        print(f"[{run.label()}] no checkpoint with an input-gain parameter; skipped")
        return
    stack = np.stack(gains)  # (n_checkpoints, 62, n_features)
    n = len(stack)

    fig, (ax_map, ax_bar) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    im = C.draw_topomap(stack.mean(axis=(0, 2)), ax_map)
    fig.colorbar(im, ax=ax_map, shrink=0.7, label="mean |input gain|")
    ax_map.set_title(f"Per channel (mean of {n} checkpoint{'s' if n > 1 else ''})")

    per_feature = stack.mean(axis=1)  # (n, n_features): average over channels
    x = np.arange(per_feature.shape[1])
    ax_bar.bar(x, per_feature.mean(axis=0), yerr=per_feature.std(axis=0) if n > 1 else None,
               color=["steelblue"] * 5 + ["salmon"] * (len(x) - 5), capsize=3)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(C.BANDS + [f"{b} var" for b in C.BANDS] if len(x) == 10 else C.BANDS[:len(x)],
                           rotation=45, fontsize=8)
    ax_bar.set_title("Per input feature" + (" (error bars: SD across checkpoints)" if n > 1 else ""))
    ax_bar.set_ylabel("mean |input gain|")

    fig.suptitle(f"{run.label()}  -  parameter '{key}' (a learned input gain, not a causal importance)", fontsize=10)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"viz_{run.model}_{run.name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[{run.label()}] {n} checkpoints -> {C.rel(path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_run_args(parser)
    parser.add_argument("--out", default=str(OUTPUT_DIR), help="output folder (default: %(default)s)")
    args = parser.parse_args()

    runs = C.select_runs(args)
    if not runs:
        print(f"No runs found (last {args.days:g} days). Try --days 30.")
    for run in runs:
        visualize_run(run, Path(args.out))


if __name__ == "__main__":
    main()
