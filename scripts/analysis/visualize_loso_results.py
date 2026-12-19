"""Per-subject LOSO visualisations: one grid per figure, one panel per held-out subject.

    python scripts/analysis/visualize_loso_results.py                        # every LOSO run of the last 10 days
    python scripts/analysis/visualize_loso_results.py --model GCN_DE_1s --attempt 174
    python scripts/analysis/visualize_loso_results.py --model GCN_DE_1s --attempt 174 --subjects 2,11,14

Writes four AGGREGATED_*.png into Results/<model>/<attempt>/. All subjects that finished are
drawn unless --subjects picks some (the old hard-coded [2, 11, 14] was a hand-picked subset).

What the panels are -- and are not:
* Evolution heatmap: per-class accuracy per epoch on the VALIDATION split (the data used to
  pick the checkpoint), NOT on the held-out subject. Its labels are rebuilt from the seeded
  split and checked against the logged val_acc; a panel that cannot be checked is left blank.
* Feature importance / topomaps: magnitude of the learned input gain |gamma| of the AGLI
  layer (heavier weight decay is applied to it). A model parameter, not a causal importance.
"""
import argparse
import math

import _common as C  # selects the Agg backend; must precede pyplot
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

COLS = 3


def parse_subjects(spec):
    """'2,11,14' or '4-15' (or a mix) -> sorted subject ids."""
    ids = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        ids.update(range(int(lo), int(hi or lo) + 1))
    return sorted(ids)


def load_model_weights(run, subject_id):
    path = run.params / f"Subject_{subject_id}" / "best_model_checkpoint.pth"
    return C.load_state_dict(path) if path.exists() else None


# ==========================================
# 1. CLASS EVOLUTION HEATMAP (Refactored for Grid)
# ==========================================
def plot_evolution_heatmap_ax(run, setup, subject_id, ax):
    data = C.load_evolution(run, subject_id)
    hist = C.load_history(run, subject_id)
    if data is None or hist is None:
        ax.text(0.5, 0.5, "Data Missing", ha='center', va='center')
        return
    try:
        labels, _, split = C.evolution_labels(run, subject_id, data, hist, setup)
    except ValueError as e:
        print(f"    [skip] Sub-{subject_id} evolution: {e}")
        ax.text(0.5, 0.5, "labels not\nverifiable", ha='center', va='center')
        return
    preds_history = data['preds_history']

    epochs = np.arange(1, len(preds_history) + 1)
    # Downsample x-ticks if too many epochs
    xtick_freq = max(1, len(epochs) // 10)

    classes = ['Neg', 'Neu', 'Pos']
    heatmap_matrix = np.zeros((3, len(preds_history)))

    for i, preds_epoch in enumerate(preds_history):
        current_preds = np.asarray(preds_epoch)
        for cls_idx in range(3):
            mask = (labels == cls_idx)
            if np.sum(mask) > 0:
                heatmap_matrix[cls_idx, i] = np.mean(current_preds[mask] == cls_idx)

    sns.heatmap(heatmap_matrix, annot=False, cmap="RdYlGn", ax=ax, cbar=False,
                xticklabels=xtick_freq, yticklabels=classes, vmin=0, vmax=1)

    # Set ticks manually to match downsampling
    ax.set_xticks(np.arange(0, len(epochs), xtick_freq))
    ax.set_xticklabels(epochs[::xtick_freq], rotation=45)

    ax.set_title(f"Sub-{subject_id} Evol. ({split.split()[0]})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Class")


# ==========================================
# 2. FEATURE IMPORTANCE (Refactored for Grid)
# ==========================================
def plot_band_importance_ax(run, subject_id, ax):
    ckpt = load_model_weights(run, subject_id)
    if ckpt is None:
        ax.text(0.5, 0.5, "No Weights", ha='center', va='center')
        return

    gain = C.find_gain(ckpt)
    if gain is not None:
        importance = np.mean(gain[1], axis=0)
    elif 'conv1.lin.weight' in ckpt:  # pre-refactor architectures without an input gain
        importance = np.mean(ckpt['conv1.lin.weight'].abs().numpy(), axis=0)
    else:
        ax.text(0.5, 0.5, "Arch Mismatch", ha='center', va='center')
        return

    count = len(importance)
    if count == 5:
        ax.bar(C.BANDS, importance, color='steelblue')
    elif count == 10:
        x = np.arange(5)
        width = 0.35
        ax.bar(x - width / 2, importance[:5], width, label='DE', color='steelblue')
        ax.bar(x + width / 2, importance[5:], width, label='Var', color='salmon')
        ax.set_xticks(x)
        ax.set_xticklabels(C.BANDS)
        if subject_id == 1:  # Only legend on the first one to save space
            ax.legend(fontsize='x-small')
    else:
        ax.bar(range(count), importance)

    ax.set_title(f"Sub-{subject_id} Feats")
    ax.tick_params(axis='x', rotation=45, labelsize=8)


# ==========================================
# 3. SPATIAL TOPOMAP (Refactored for Grid)
# ==========================================
def plot_brain_map_ax(run, subject_id, ax, band_idx=2):
    ckpt = load_model_weights(run, subject_id)
    if ckpt is None:
        ax.axis('off')
        ax.text(0.5, 0.5, "Missing", ha='center')
        return
    gain = C.find_gain(ckpt)
    if gain is None:
        ax.axis('off')
        ax.text(0.5, 0.5, "No Spatial Layer", ha='center')
        return

    C.draw_topomap(gain[1][:, band_idx], ax)
    ax.set_title(f"Sub-{subject_id}")


def stitch(run, subjects, draw, filename, cell, suptitle=None):
    """One figure with a panel per subject; ``draw(subject_id, ax)`` fills a panel."""
    rows = math.ceil(len(subjects) / COLS)
    fig, axes = plt.subplots(rows, COLS, figsize=(COLS * cell[0], rows * cell[1]))
    axes = np.atleast_1d(axes).flatten()
    for ax, sub in zip(axes, subjects):
        draw(sub, ax)
    for ax in axes[len(subjects):]:  # Hide empty subplots
        ax.axis('off')
    fig.suptitle(f"{suptitle}\n{run.label()}" if suptitle else run.label(), y=0.995, fontsize=10)
    plt.tight_layout()
    save_path = run.results / filename
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"   Saved: {C.rel(save_path)}")


# ==========================================
# MAIN EXECUTION
# ==========================================
def visualize_run(run, subjects):
    setup = C.read_setup(run)
    subjects = [s for s in (subjects or run.folds()) if s in run.folds()]
    if not subjects:
        print(f"[{run.label()}] no finished folds; skipped")
        return
    print(f"[{run.label()}] {len(subjects)} subjects (grid {math.ceil(len(subjects) / COLS)}x{COLS})")

    stitch(run, subjects, lambda s, ax: plot_evolution_heatmap_ax(run, setup, s, ax),
           "AGGREGATED_Evolution_Heatmaps.png", (4, 3),
           "Per-class accuracy per epoch on the VALIDATION split (not the held-out subject)")
    stitch(run, subjects, lambda s, ax: plot_band_importance_ax(run, s, ax),
           "AGGREGATED_Feature_Importance.png", (4, 3), "Mean |input gain| per feature")
    stitch(run, subjects, lambda s, ax: plot_brain_map_ax(run, s, ax, band_idx=2),
           "AGGREGATED_Alpha_Topomaps.png", (3, 3), "Alpha band: |input gain| per channel")
    stitch(run, subjects, lambda s, ax: plot_brain_map_ax(run, s, ax, band_idx=4),
           "AGGREGATED_Gamma_Topomaps.png", (3, 3), "Gamma band: |input gain| per channel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_run_args(parser)
    parser.add_argument("--subjects", help="e.g. 2,11,14 or 4-15 (default: every finished fold)")
    args = parser.parse_args()

    runs = C.select_runs(args, kinds=("loso",))
    if not runs:
        print(f"No LOSO runs found (last {args.days:g} days). Try --days 30.")
    for run in runs:
        visualize_run(run, parse_subjects(args.subjects) if args.subjects else None)
    print("done.")
