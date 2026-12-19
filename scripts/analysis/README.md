# `scripts/analysis` — post-training analysis & visualization

**Flow.** Training (`eeg_gnn.train`) writes per-run outputs to `Results/`, `Errors/` and `Params/`.
These scripts **aggregate** the saved predictions into headline numbers and **visualize / diagnose**
them. Nothing here trains, and nothing reads raw recordings: inputs are saved predictions, histories,
checkpoints, and (for the diagnostics that need subject/trial ids) the derived DE features under `Data/`.

## Running them

- **Use the project venv**, not bare `python`. The saved `.npy` files are numpy-2 pickles; an older
  global numpy fails with `No module named 'numpy._core'`.
- **Run from any directory.** Paths are anchored to the repo root, not the working directory.
- **Nothing is hard-coded to one attempt.** Scripts take `--model` / `--attempt` (or `--run_id`); the
  ones that accept no run select **every run touched in the last 10 days** (`--days N` to change it).
- Figures are saved, never shown (headless `Agg` backend), so every command works from a plain terminal.

```powershell
$PY = ".\.venv\Scripts\python.exe"        # PowerShell, from the repo root (Git Bash: .venv/Scripts/python.exe)
```

## Command templates

```powershell
# 0. What exists (writes nothing): model, attempt, kind, LOSO folds finished, last written
& $PY scripts\analysis\aggregate_loso_results.py --list [--days 30]

# 1. Headline numbers
& $PY scripts\analysis\aggregate_session_holdout_results.py [--model M --attempt N]   # SESSION-HOLDOUT (_Phase2) runs: report + figures + table
& $PY scripts\analysis\aggregate_loso_results.py                                  # all LOSO runs of the last 10 days + comparison table
& $PY scripts\analysis\aggregate_loso_results.py --model GCN_DE_1s --attempt 174  # one run
& $PY scripts\analysis\aggregate_results.py [--model M --attempt N] [--per-subject]   # independent cross-check, parsed from the text reports
& $PY scripts\analysis\aggregate_results.py --legacy Errors\<model>\<attempt>         # old Sub<i>/Test<s> layout

# 2. Figures for a run
& $PY scripts\analysis\visualize_loso_results.py [--model M --attempt N] [--subjects 2,11,14]   # per-subject grids (LOSO)
& $PY scripts\analysis\visualize_results.py [--model M --attempt N] [--out DIR]                  # group-level input-gain maps (LOSO + session-holdout)

# 3. Diagnostics (one run at a time; --model_type is GCN | GraphSAGE | ADAPTIVE_DGCNN | DGCNN)
& $PY scripts\analysis\analyze_de_error.py  --run_id 168 --model_type GCN --window_size 1s               # session-holdout: where it fails
& $PY scripts\analysis\analyze_history.py   --run_id 168 --model_type GCN --window_size 1s               # session-holdout: learning dynamics
& $PY scripts\analysis\analyze_history.py   --run_id 174 --model_type GCN --window_size 1s --mode sub_indep [--subject 4]   # LOSO
& $PY scripts\analysis\analyze_per_trial.py --run_id 168 --model_type GCN --window_size 1s               # session-holdout
& $PY scripts\analysis\analyze_per_trial.py --run_id 174 --model_type GCN --window_size 1s --mode sub_indep   # LOSO
& $PY scripts\analysis\analyze_session_drift.py --window 4s                                              # data-level; needs no run
```

`analyze_de_error.py`, `analyze_per_trial.py` and `analyze_history.py` take one run per call. To get
ready-to-paste commands for **every** recent run (it reads what is on disk, so it never goes stale, and
marks unfinished LOSO runs), and then run them all:

```powershell
& $PY scripts\analysis\aggregate_loso_results.py --commands [--days 30]            # just print them, to pick some
& $PY scripts\analysis\aggregate_loso_results.py --commands | ForEach-Object { if ($_.Trim()) { Invoke-Expression $_ } }
# run from the repo root; ~35 s per command. analyze_de_error = session-holdout runs, analyze_per_trial = both kinds
```

Or sweep just the complete LOSO runs by hand (snapshot of 2026-09-20; regenerate with `--list`;
roughly 2 minutes per 1 s run, less for 4 s):

```powershell
$loso = @(@('GCN','1s',170), @('GCN','1s',174), @('GCN','4s',144),
          @('ADAPTIVE_DGCNN','1s',171), @('ADAPTIVE_DGCNN','4s',145), @('GraphSAGE','4s',146))
foreach ($r in $loso) {
  & $PY scripts\analysis\analyze_history.py   --model_type $r[0] --window_size $r[1] --run_id $r[2] --mode sub_indep
  & $PY scripts\analysis\analyze_per_trial.py --model_type $r[0] --window_size $r[1] --run_id $r[2] --mode sub_indep
}
```

## What each script does

Two run layouts exist (`_common.py` handles both): **LOSO** `Attempt_<N>_LOSO_Parallel/Subject_<k>/…`
(one held-out subject per fold) and **session-holdout** `Attempt_<N>_Phase2/…` (train sessions 1+2, test
session 3, all 15 subjects pooled in one prediction file).

**Analysing a session-holdout run** — start with `aggregate_session_holdout_results.py` (the text report,
per-subject accuracy, SD/SEM across subjects, confusion matrix). Then, optionally:
`analyze_de_error.py` (error breakdown), `analyze_per_trial.py --mode sub_dep` (which trials fail).
`analyze_history.py` is *learning dynamics on the validation trials* and `visualize_results.py` is *learned
input gains*: neither reports test results. `visualize_loso_results.py` is LOSO-only.

| Script | Reads | Writes |
|---|---|---|
| `aggregate_session_holdout_results.py` | session-holdout predictions + DE metadata, `training_setup.txt`, `training_history.npy` | per run: `SESSION_HOLDOUT_REPORT.txt`, `SessHold_Subject_Accuracy.png`, `SessHold_Confusion_Matrix.png`; on screen: comparison table |
| `aggregate_loso_results.py` | LOSO predictions, `training_setup.txt`, `LOSO_Global_Summary.txt` | per run: `FINAL_EXTENDED_REPORT.txt`, 3 training-curve batches, subject bar chart, global confusion matrix (in `Results/<model>/<attempt>/`); on screen: a comparison table across runs |
| `aggregate_results.py` | `classification_report.txt` (text only) | screen only. Independent of the array-based aggregator, so agreement between the two is a real check (text is rounded to 0.01) |
| `visualize_loso_results.py` | histories, evolution files, checkpoints | 4 `AGGREGATED_*.png` grids per LOSO run: per-class accuracy per epoch (validation split), feature gain, alpha/gamma topomaps |
| `visualize_results.py` | checkpoints only | `Analysis_Results/Checkpoint_Viz/viz_<run>.png`: scalp map + per-feature bars of the mean learned input gain |
| `analyze_de_error.py` | session-holdout predictions + DE metadata | confusion matrix and errors per subject |
| `analyze_history.py` | `evolution_history.npy`, `training_history.npy` | `cm_evolution.png`, `error_heatmap.png` per fold |
| `analyze_per_trial.py` | predictions + DE metadata | `Trial_Plots/<model>_<window>/<attempt>/{accuracy,bias}_heatmap.png` |
| `analyze_session_drift.py` | DE features only | `Analysis_Results/session_drift_analysis_<window>.png` and centroid-shift lines |
| `_common.py` | — | shared helpers (not a script): run discovery, loaders, validation-split reconstruction |

## Reading the outputs honestly

- **Grouping variable.** LOSO numbers are across **held-out subjects** (n = folds). A session-holdout run
  is one model tested on each subject's session 3: the spread is across those 15 test sets, not across
  training runs (one seed), and the protocol is within-subject, so never put it in a table with LOSO.
  Both aggregators print SD with
  `ddof=0` (matching `LOSO_Global_Summary.txt`), SD with `ddof=1`, and SEM, each labelled.
- **Partial runs are marked, never silently included.** A run with fewer than 15 folds is flagged
  `PARTIAL k/15` and is not a valid LOSO score. A missing report is *missing*, not 0.
- **Offline, and transductively normalised when `norm=full_session`.** Every held-out subject is z-scored
  with its own full-session statistics, so these are upper bounds, not online claims. The report says so.
- **The per-epoch curves are on the validation split, not the test subject.** Since commit `cb6f055`,
  `evolution_history.npy` holds predictions on the inner-validation split while its `true_labels` are the
  held-out test labels. The diagnostics rebuild the validation labels from the seeded split and check
  that they reproduce the logged `val_acc`; a fold that cannot be proven aligned is skipped with the reason.
- **Chance.** The report gives the majority-class rate. No permutation baseline is computed.
- **Input gain is not causal importance.** The topomaps/bars show the learned AGLI gain `|gamma|`
  (a model parameter that gets a heavier weight decay), i.e. what the network amplifies or silences.
- **Not implemented:** per-session numbers for LOSO runs (the project protocol asks for them), and
  permutation-based chance.

## Notes

- `analyze_de_error.py` / `analyze_history.py --mode sub_dep` / `analyze_per_trial.py --mode sub_dep`
  need a **session-holdout** run; `--mode sub_indep` needs a **LOSO** run. A mismatch says so and exits.
- `--mode diagnostic` (legacy `Results/Diagnostic/…`) is kept but **untested**: no such runs are on disk.
- `analyze_history.py` and `analyze_per_trial.py` contain old commented-out code blocks; they are left
  as they were.
- The gitignored root-level copies (`aggregate_*.py`, `visualize_*.py`) and the folder `results_analysis/`
  are stale January versions; use the ones here.
- Guards for the run resolution, missing-report handling and SD definitions: `tests/test_analysis_common.py`.
