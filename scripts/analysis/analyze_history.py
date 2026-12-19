"""Learning dynamics of a run: confusion-matrix evolution and per-subject error over epochs.

    python scripts/analysis/analyze_history.py --run_id 168 --model_type GCN --window_size 1s                 # session-holdout
    python scripts/analysis/analyze_history.py --run_id 174 --model_type GCN --window_size 1s --mode sub_indep   # LOSO, all folds
    python scripts/analysis/analyze_history.py --run_id 174 --model_type GCN --window_size 1s --mode sub_indep --subject 4

    --mode sub_dep   session-holdout run (Attempt_<id>_Phase2)         [default]
    --mode sub_indep LOSO run (Attempt_<id>_LOSO_Parallel); --subject all (default) or one id
    --mode diagnostic legacy Results/Diagnostic/<name>; no such runs are on disk at the moment (untested)

IMPORTANT -- what the curves are computed on. Since commit cb6f055 the per-epoch predictions in
evolution_history.npy are on the VALIDATION split (the data used to pick the checkpoint), while its
`true_labels` are the held-out TEST labels. The validation labels are therefore rebuilt from the
seeded split and PROVEN aligned (per-epoch accuracy must reproduce the logged val_acc); a fold that
cannot be proven is skipped with the reason. The figures show validation behaviour, never test.

Writes cm_evolution.png and error_heatmap.png next to each fold's evolution_history.npy.
Run with the project venv (.venv).
"""
import argparse
import os

import _common as C  # selects the Agg backend; must precede pyplot
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix


def load_metadata(data_folder, label_file, is_binary=False):
    """Reconstructs Subject and Session IDs for the test set."""
    print(f"Loading metadata from {data_folder}...")
    try:
        label_mat = scipy.io.loadmat(label_file)
    except FileNotFoundError:
        print("Label file not found.")
        return None, None

    # Load Labels to filter for Binary Mode
    trial_labels = label_mat['label'][0]
    label_map = {-1: 0, 0: 1, 1: 2}
    mapped_labels = np.array([label_map[l] for l in trial_labels])
    
    # If binary, we need the mask to filter metadata later
    keep_mask = (mapped_labels != 2) if is_binary else np.ones(len(mapped_labels), dtype=bool)
    
    # Reconstruct metadata logic
    session_list = []
    subject_list = []

    files = [f for f in os.listdir(data_folder) if f.endswith('.mat') and f != 'label.mat']
    subject_files = {}
    for f in files:
        parts = f.split('_')
        try: subj_id = int(parts[0])
        except: continue
        if subj_id not in subject_files: subject_files[subj_id] = []
        subject_files[subj_id].append(f)
        
    for subj_id in sorted(subject_files.keys()):
        s_files = sorted(subject_files[subj_id], key=lambda x: x.split('_')[1])
        for sess_idx, fname in enumerate(s_files):
            session_id = sess_idx + 1
            file_path = os.path.join(data_folder, fname)
            try: mat = scipy.io.loadmat(file_path)
            except: continue
            
            for trial_i in range(1, 16):
                trial_idx = trial_i - 1
                
                # Apply Binary Filter if needed
                if is_binary and not keep_mask[trial_idx]:
                    continue

                key = f"de_LDS{trial_i}"
                if key not in mat: continue
                data = mat[key]
                
                # Fix for transposed data in binary script vs raw data here
                # The binary script transposes, but here we load raw. 
                # Raw is (62, samples, 5). We need samples.
                num_samples = data.shape[1] 
                
                session_list.append(np.full(num_samples, session_id))
                subject_list.append(np.full(num_samples, subj_id))

    sessions = np.concatenate(session_list, axis=0)
    subjects = np.concatenate(subject_list, axis=0)
    return sessions, subjects


def analyze(results_dir, preds_history, y_true, test_subjects, split, title):
    """Confusion-matrix evolution and (if subject ids are known) per-subject error over epochs."""
    y_true_arr = np.array(y_true)

    # Determine Classes
    unique_classes = np.unique(y_true_arr)
    is_binary = (len(unique_classes) == 2)
    class_names = ['Neg', 'Neu'] if is_binary else ['Neg', 'Neu', 'Pos']
    print(f"Detected {len(unique_classes)} classes. Mode: {'Binary' if is_binary else '3-Class'}")

    # --- 1. Confusion Matrix Evolution ---
    print("Generating Confusion Matrix Evolution...")
    epochs_to_plot = [0, 10, 20, 30, 40, 50, 56, 60, len(preds_history)-1]
    epochs_to_plot = sorted({e for e in epochs_to_plot if e < len(preds_history)})

    fig, axes = plt.subplots(1, len(epochs_to_plot), figsize=(20, 4))
    if len(epochs_to_plot) == 1: axes = [axes]

    for i, epoch in enumerate(epochs_to_plot):
        cm = confusion_matrix(y_true, preds_history[epoch], labels=list(range(len(class_names))))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[i],
                    xticklabels=class_names, yticklabels=class_names)
        axes[i].set_title(f"Epoch {epoch+1}")
    fig.suptitle(f"{title} - confusion matrices on the {split} split", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "cm_evolution.png"))
    plt.close()
    print("Saved cm_evolution.png")

    # --- 2. Error Heatmap (Subject vs Epoch) ---
    if test_subjects is not None:
        print("Generating Error Heatmap...")
        unique_subs = np.unique(test_subjects)
        error_matrix = np.zeros((len(unique_subs), len(preds_history)))

        for epoch_idx, preds in enumerate(preds_history):
            preds_arr = np.array(preds)
            errors = (preds_arr != y_true_arr)
            for i, sub_id in enumerate(unique_subs):
                sub_mask = (test_subjects == sub_id)
                sub_error_rate = np.mean(errors[sub_mask])
                error_matrix[i, epoch_idx] = sub_error_rate

        plt.figure(figsize=(15, max(4, len(unique_subs)*0.5)))
        sns.heatmap(error_matrix, cmap='Reds', xticklabels=10, yticklabels=unique_subs)
        plt.title(f"Error Rate per Subject over Epochs ({split} split)\n{title}")
        plt.xlabel("Epoch")
        plt.ylabel("Subject ID")
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, "error_heatmap.png"))
        plt.close()
        print("Saved error_heatmap.png")

    # # --- 3. t-SNE Clustering Evolution ---
    # print("Generating t-SNE Clustering...")
    # avail_epochs = sorted(embeddings_history.keys())
    # if not avail_epochs:
    #     print("No embeddings found in history.")
    # else:
    #     selected_epochs = [avail_epochs[0], avail_epochs[len(avail_epochs)//2], avail_epochs[-1]]
    #     selected_epochs = sorted(list(set(selected_epochs)))
        
    #     fig, axes = plt.subplots(1, len(selected_epochs), figsize=(20, 6))
    #     if len(selected_epochs) == 1: axes = [axes] 
        
    #     indices = np.random.choice(len(y_true), min(2000, len(y_true)), replace=False)
        
    #     for i, epoch in enumerate(selected_epochs):
    #         emb = np.array(embeddings_history[epoch])[indices]
    #         labels = np.array(y_true_arr)[indices]
            
    #         tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    #         emb_2d = tsne.fit_transform(emb)
            
    #         scatter = axes[i].scatter(emb_2d[:, 0], emb_2d[:, 1], c=labels, cmap='viridis', alpha=0.6, s=10)
    #         axes[i].set_title(f"Epoch {epoch+1} Embeddings")
            
        # plt.legend(handles=scatter.legend_elements()[0], labels=class_names)
        # plt.tight_layout()
        # plt.savefig(os.path.join(results_dir, "tsne_evolution.png"))
        # plt.show()

def analyze_run(run, folds):
    """Standard (non-diagnostic) runs: rebuild + verify the validation labels, then plot."""
    setup = C.read_setup(run)
    for fold in folds:
        tag = f"{run.label()}" + (f" fold {fold}" if fold is not None else "")
        ev, hist = C.load_evolution(run, fold), C.load_history(run, fold)
        if ev is None or hist is None:
            print(f"[{tag}] no evolution_history.npy / training_history.npy (run with --no_evolution?); skipped")
            continue
        try:
            labels, subjects, split = C.evolution_labels(run, fold, ev, hist, setup)
        except ValueError as e:
            print(f"[{tag}] skipped: {e}")
            continue
        print(f"[{tag}] {len(ev['preds_history'])} epochs, {split} split ({len(labels)} samples) -- alignment verified")
        analyze(run.part(run.results, fold), ev['preds_history'], labels, subjects, split, tag)


def analyze_diagnostic(args):
    """Legacy binary-diagnostic runs under Results/Diagnostic (preds and labels on the same split)."""
    base_results_dir = os.path.join(str(C.RESULTS), "Diagnostic")
    if not os.path.isdir(base_results_dir):
        raise SystemExit(f"{C.rel(base_results_dir)} does not exist: no diagnostic runs on disk.")
    run_name = args.run_id
    if not os.path.exists(os.path.join(base_results_dir, run_name)):
        candidates = [d for d in os.listdir(base_results_dir) if args.run_id in d]
        if not candidates:
            raise SystemExit(f"Could not find diagnostic run '{args.run_id}' in {C.rel(base_results_dir)}")
        run_name = candidates[0]
        print(f"Found matching diagnostic run: {run_name}")
    results_dir = os.path.join(base_results_dir, run_name)
    history_file = os.path.join(results_dir, "evolution_history.npy")
    if not os.path.exists(history_file):
        raise SystemExit(f"File not found at {C.rel(history_file)}")
    data = np.load(history_file, allow_pickle=True).item()
    if len(data['preds_history'][0]) != len(data['true_labels']):
        raise SystemExit("preds_history and true_labels differ in length (validation-split layout); "
                         "diagnostic mode only supports the legacy same-split layout.")
    is_binary = len(np.unique(data['true_labels'])) == 2
    data_folder = str(C.DATA_DIR / f"ExtractedFeatures_{args.window_size}")
    sessions, subjects = load_metadata(data_folder, os.path.join(data_folder, "label.mat"), is_binary=is_binary)
    test_subjects = subjects[sessions == 3] if sessions is not None else None
    if test_subjects is not None and len(test_subjects) != len(data['true_labels']):
        print(f"Warning: Metadata length mismatch ({len(test_subjects)} vs {len(data['true_labels'])}). "
              "Skipping subject-specific error analysis.")
        test_subjects = None
    analyze(results_dir, data['preds_history'], data['true_labels'], test_subjects,
            "test (legacy layout)", f"Diagnostic/{run_name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run_id', type=str, required=True,
                        help="Attempt ID (int) OR Folder Name (str) for Diagnostic runs")
    parser.add_argument('--window_size', type=str, default='4s', choices=['1s', '4s'])
    parser.add_argument('--model_type', type=str, default='GCN', choices=['GCN', 'DGCNN',
                                                                               'GraphSAGE', 'ADAPTIVE_DGCNN'],
                        help="Model type used for training (GCN, DGCNN, GraphSAGE, or ADAPTIVE_DGCNN)")
    parser.add_argument('--mode', type=str, default='sub_dep', choices=['sub_dep', 'sub_indep', 'diagnostic'],
                        help="'sub_dep' (session-holdout), 'sub_indep' (LOSO) or 'diagnostic' (legacy)")
    parser.add_argument('--subject', default='all', help="LOSO only: 'all' (default) or one subject id")
    args = parser.parse_args()

    if args.mode == 'diagnostic':
        analyze_diagnostic(args)
        return

    kind = "loso" if args.mode == 'sub_indep' else "session_holdout"
    run = C.resolve_run(args.run_id, model=f"{args.model_type}_DE_{args.window_size}", kinds=(kind,))
    if kind == "loso":
        finished = run.folds()
        folds = finished if args.subject == 'all' else [int(args.subject)]
        missing = [f for f in folds if f not in finished]
        if missing or not folds:
            raise SystemExit(f"No finished fold {missing or args.subject} in {run.label()}")
    else:
        folds = [None]
    analyze_run(run, folds)


if __name__ == "__main__":
    main()
