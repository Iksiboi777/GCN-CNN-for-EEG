# Leaky versus clean runs, 4 s windows: Adaptive_DGCNN and GraphSAGE, Session-Holdout and LOSO

Generated 2026-09-21. Aggregates only: no participant ids, no per-subject rows. Evidence tiers: VERIFIED (read or executed this session),
REPORTED (a document says so), INFERRED (reasoned from verified facts), UNVERIFIED.
Figures are in [4s-leaky-vs-clean_figures/](4s-leaky-vs-clean_figures/). If this file disagrees with `board.json` or `PROJECT-STATE.md`, those win.

## 1. What is being compared

**Clean** = the current setup: checkpoint chosen on a validation split by validation loss, early stopping, `full_session` normalisation (so
transductive-normalised and offline). Recognised by `selection_criterion: loss` in `training_setup.txt`. Eight attempts: 140 (Session-Holdout,
Adaptive), 145 and 148 (LOSO, Adaptive), 146 and 147 (LOSO, GraphSAGE), 149, 150, 151 (Session-Holdout, GraphSAGE).

**Leaky** = test-selected: the legacy engine evaluated the held-out data every epoch and kept the best epoch (commit `cb6f055`'s message; VERIFIED in
`utils/training_utils.py` and in the pre-fix package engine). It also has no early stopping (its `train_model_with_interrupt` has no `patience`
argument; VERIFIED), so leaky runs trained all their epochs. Twenty-seven attempts: 9 + 3 Adaptive, 10 + 5 GraphSAGE. Only Attempts 63 and 64 (plots
only) are still on disk; the rest were recovered from git, from the parent of commit `da60517`, which pruned them
(`Errors/*/classification_report.txt`, `FINAL_EXTENDED_REPORT.txt`, plots). `DGCNN_DE_4s` Attempt 10 is excluded: it is a different model.

**Same-model rule.** A model name is not a model: the class body was compared across commits, ignoring comments and blank lines (VERIFIED by diff).

| Model | Version | Dates | Differences | Attempts that used it |
|---|---|---|---|---|
| Adaptive_DGCNN | v1 | Jan 16 | pure dynamic graph, hidden 64, 5 input features by default | 25, 36-39 |
| | v2 | Jan 24-27 | pure dynamic graph, hidden 128 passed by the trainer | 63, 64 |
| | v3 | Feb 8 | pure dynamic graph, hidden 128, 10 features | 110-113 |
| | **v4 = package** | Feb 9 on | static adjacency blended with the learned one (`learnable_alpha`), q/k width hidden/2, `BatchNorm1d(num_nodes)`; identical to `adaptive_dgcnn.py` | 129 (INFERRED: 4 s run counter 120 was committed Feb 9, 125/127 Feb 10), 140, 145, 148 |
| GraphSAGE | v1 | Jan 16-17 | | 27 |
| | v2 | Jan 24-31 | | 70-72 |
| | v2b | Feb 4 | | possibly 84-92 |
| | **v3 = package** | Feb 8 on | class body identical to `graphsage.py` except a loop variable name | 103-105 (likely), 125, 127, 146-151; 84-92 uncertain (run Feb 4-8) |

Consequence: for **Adaptive Session-Holdout no leaky attempt used the package architecture**, so 140 cannot be compared like-for-like with 110-113.
Also identical in both eras (VERIFIED): the per-batch training step (`train_epoch`, including the 0.005 input noise), the loss definitions, the
feature pipeline by design (LDS DE, rolling variance window 3, per-subject-per-session z-score), and the optimiser's gamma rule.

## 2. Attempts, setups and results

Hyperparameters of leaky runs were **not recorded by the runs**. They are taken from the thesis tables (REPORTED) and from the trainer script at
the commit that added the attempt (INFERRED: the script may have been edited between running and committing, and the two sources conflict in places).
SD is across the 15 subjects. Session-Holdout is one pooled run, so it has no spread.

### A. Adaptive_DGCNN, 4 s, Session-Holdout

| # | Era / version | Setup (source) | Features | Accuracy | Recall neg / neu / pos |
|---|---|---|---|---|---|
| 25 | leaky, v1 | bs 64, lr 5e-4, 120 epochs, ReduceLROnPlateau, weighted CE + smoothing (recorded args + script) | n/a | 77.0 | .66 / .70 / .93 |
| 36-39 | leaky, v1 | same | not recorded | 74, 62, 62, 73 | 36: .71/.68/.84; 37: .65/.46/.74; 38: .65/.48/.73; 39: .68/.60/.89 |
| 110 | leaky, v3 | bs 128, lr 2.5e-4, 100 epochs, OneCycle, weighted CE + smoothing (script; thesis Table 2 agrees) | 10 DE + SE (thesis Konf 4) | 76.0 | .78 / .60 / .88 |
| 111 | leaky, v3 | same | 10 DE, no SE (Konf 3) | 74.0 | .72 / .65 / .85 |
| 112 | leaky, v3 | same | 5 DE, no SE (Konf 1) | 62.0 | .63 / .47 / .76 |
| 113 | leaky, v3 | same | 5 DE + SE (Konf 2) | 62.0 | .66 / .47 / .72 |
| **140** | **clean, v4** | **lr 0.0041 (typo, fixed to 4e-4 since)**, bs 1024, 100 epochs, patience 33, OneCycle, loss criterion | 10 DE + SE | **78.01** | .71 / .71 / .91 |

Attempts 110-113 are thesis Table 7 (accuracies 0.76, 0.74, 0.62, 0.62 match; REPORTED).

### B. Adaptive_DGCNN, 4 s, LOSO

| # | Era / version | Setup (source) | Accuracy | Recall neg / neu / pos |
|---|---|---|---|---|
| 63 | leaky, v2 | bs 512, lr 4e-4, weight decay 5e-3, 100 epochs, cosine, focal loss (script @ `0d29f5d`) | 70.08 ± 10.37 | .67 / .67 / .76 |
| 64 | leaky, v2 | same era; **no report on disk or in git, plots only** | unknown | unknown |
| 129 | leaky, v4 (INFERRED) | script @ `734c498`: bs 128, lr 2.5e-4, 60 epochs, **OneCycle**, focal. Thesis text says cosine, 100 epochs: **unresolved** | **77.79 ± 6.98** (= thesis Table 13) | .74 / .72 / .87 |
| **145 = 148** | **clean, v4** | bs 1024, lr 5e-4 (package default), 60 epochs, patience 20, OneCycle (148 records it), loss criterion | **61.01 ± 12.68** | .64 / .47 / .72 |

145 and 148 agree in all 15 folds (accuracy, best epoch, and the whole training-loss trajectory to 1e-6; VERIFIED). That reproduces the run
and shows 145 used OneCycle, the scheduler 148 records.

### C. GraphSAGE, 4 s, Session-Holdout

| # | Era / version | Setup (source) | Features | Accuracy | Recall neg / neu / pos |
|---|---|---|---|---|---|
| 27 | leaky, v1 | bs 128, lr 1e-4, 120 epochs, ReduceLROnPlateau, **unweighted CE, no smoothing** (script; plot agrees: train loss reaches about 0.02) | n/a | 67.0 | .63 / .67 / .70 |
| 84 | leaky, v2b or v3 | not recoverable; the plot shows 72 epochs | not recorded | 74.0 | .73 / .58 / .90 |
| 85 | same | 45 epochs | not recorded | 68.0 | .66 / .64 / .73 |
| 86 | same | 120 epochs | not recorded | 75.0 | .72 / .66 / .87 |
| 87 | same | 200 epochs | not recorded | 74.0 | .80 / .60 / .81 |
| 90 | same | 120 epochs | not recorded | 67.0 | **.91 / .33 / .77** |
| 92 | same | 107 epochs | not recorded | 71.0 | **.94 / .38 / .79** |
| 103 | leaky, v3 | bs 128, lr 5e-4, 100 epochs, OneCycle (script); thesis Table 2 says lr 2.5e-4 | 10 DE, no SE (Konf 3) | 76.0 | .58 / .74 / .95 |
| 104 | same | same | 5 DE, no SE (Konf 1) | 66.0 | .66 / .52 / .79 |
| 105 | same | same | 5 DE + SE (Konf 2) | 65.0 | .56 / .53 / .84 |
| **149** | **clean, v3** | lr 4e-4, bs 1024, 100 epochs, patience 33, OneCycle | 10 DE + SE | **65.23** | .72 / .59 / .65 |
| **150** | **clean, v3** | lr 1e-4, bs 1024, interrupted at epoch 52 | 10 DE + SE | **64.44** | .71 / .57 / .66 |
| **151** | **clean, v3** | lr 1e-4, bs 256 | 10 DE + SE | **64.32** | .71 / .55 / .66 |

The thesis Table 5 accuracies 0.66, 0.65, 0.76, 0.75 match 104, 105, 103 and one of 84-87 (REPORTED, matched by accuracy).

### D. GraphSAGE, 4 s, LOSO

| # | Era / version | Setup (source) | Accuracy | Recall neg / neu / pos |
|---|---|---|---|---|
| 70 | leaky, v2 | bs 128, lr 1e-4, 100 epochs, cosine, focal (script @ `6c761cf`) | 68.65 ± 11.70 | .73 / .55 / .77 |
| 71 | same | same | 69.14 ± 11.25 | .70 / .55 / .81 |
| 72 | same | same | 70.17 ± 10.05 | .72 / .58 / .79 |
| 125 | leaky, v3 | thesis Table 3: **bs 128, lr 5e-4** (the script at `77d5562` shows bs 1024, lr 1e-3, equal to the thesis 1 s row, so probably edited for the next run) | 75.74 ± 9.72 | .70 / .68 / .89 |
| 127 | leaky, v3 | same | 75.32 ± 8.60 (= thesis Table 12) | .76 / .61 / .89 |
| **146** | **clean, v3** | bs 512, lr 4e-4, 60 epochs, patience 20, OneCycle (INFERRED from start time), loss criterion | **65.29 ± 12.25** | .74 / .57 / .65 |
| **147** | **clean, v3** | bs 256, lr 2e-4; **6 of 15 folds only** | 65.51 ± 14.89 (6 folds) | not computed |

## 3. What sticks out

**F1. The leak alone does not explain the 4 s gap.** Measured leak size (held-out rule minus validation rule) on the clean 1 s LOSO runs was
2.5 (GCN_DE) and 4.1 (Adaptive_DGCNN) points. Against that, the leaky-to-clean drops at 4 s are: Adaptive LOSO 77.79 to 61.01 (**-16.8**),
GraphSAGE LOSO 75.32 to 65.29 (**-10.0**), GraphSAGE Session-Holdout about 76 to 65 (**-11**). At 1 s the same drops were -4.6 (Adaptive) and -3.8 (GCN_DE).
Reading the pooled Session-Holdout curves, the "best epoch on the test session" minus the late-epoch value is +0.5 to +6 for most runs and up to +12 for the weakest (section 4).

**F2. The reported accuracies of several weak configurations are the very first epochs.** Attempts 27, 37, 38 (and the 5-feature runs 112, 113) score
best at epoch 0 to 8 and then fall by 2 to 11 points while training accuracy goes to 100%. The reported 62% for 37 and 38 is roughly the epoch-1 value
of a barely trained model; the same configuration at the end of training sits at about 52-57%.

**F3. The clean GraphSAGE loses the Positive class; the clean Adaptive loses Neutral.** Pooled confusion matrices (LOSO): Positive recall 0.65 (clean 146)
against 0.89 (leaky 125, 127); 22.6% of Positive windows are called Negative, against 7-9%. Session-Holdout shows the same: Positive recall 0.65-0.66 against
0.87-0.95. Adaptive LOSO: Neutral recall 0.47 (clean 145) against 0.72 (129), with 44.8% of Neutral windows called Negative, against 22.7%.

**F4. A later checkpoint recovers most of it (checked by evaluating saved weights, inference only).** The split of a finished run was rebuilt and the saved
weights scored on session 3. The reconstruction reproduces the recorded accuracy exactly for 149, 150 and 151 (65.23, 64.44, 64.32). For Attempt 150:

| Weights | Test accuracy | Test loss | Positive recall | Validation accuracy | Validation loss |
|---|---|---|---|---|---|
| best validation loss (epoch 33) | 64.44 | 0.817 | 0.66 | 55.3 | 0.933 |
| interrupted (epoch 52, 19 epochs later) | **68.23** | 0.815 | **0.82** | 52.0 | 1.012 |

Test loss is flat while test accuracy rises 3.8 points and Positive recall 0.16; validation gets worse. One run, and epoch 52 is still in
OneCycle's high-learning-rate phase. So selecting by validation loss picks a worse checkpoint for accuracy, and the loss criterion is nearly blind to
what accuracy does here.

**F5. Loss and accuracy move differently in the leaky curves too.** Two patterns in the leaky Session-Holdout plots (loss and accuracy on the evaluated test session):
(a) Adaptive 110-113 and GraphSAGE 27, 85: the loss is lowest at epochs 1-18 and then rises, while accuracy plateaus (110, 111) or is best early (112, 113, 27, 85);
(b) GraphSAGE 84, 86, 87, 92: the loss rises to a peak near epochs 20-25, when training accuracy reaches about 100%, then **descends below its early minimum** (0.96 to 0.77
in Attempt 86) while accuracy climbs from about 65 to 74. A loss-based rule with patience 20-33 ends near the first minimum and never sees (b). INFERRED; consistent
with F4, where the weights 19 epochs after the loss minimum score 3.8 points higher.

**F6. The validation split is a poor proxy and identical in every Session-Holdout run.** It is 68 of 450 trials (3,811 samples), fixed by the seed. Validation accuracy
is 52-57% for GraphSAGE and 67.5% for Adaptive 140, while test accuracy is 64-68% and 78.0%: test minus validation is +7.4 to +10.5 in all four clean runs. Validation loss
is also higher than test loss (0.93 against 0.82). With 68 whole clips the estimate is coarse.

**F7. Early stopping cuts the schedule short.** Clean LOSO runs stop at a median of 31-35 of 60 epochs with the best epoch at 11-15; clean Session-Holdout GraphSAGE
stops at 52 of 100 with the best at 19-33. OneCycle peaks at 30% of the epochs and has not annealed by then. Leaky runs trained all 60-200 epochs.

**F8. Hyperparameters and features move results more than the leak does.** Within the leaky family alone: Adaptive LOSO 70.08 (63) to 77.79 (129), +7.7, with a
changed model, batch, learning rate, weight decay and scheduler; GraphSAGE LOSO 68.7-70.2 (70-72) to 75.3-75.7 (125, 127), +5 to +7; Session-Holdout 5 versus 10
features: +12 to +14 (Adaptive 62 to 74-76) and +10 (GraphSAGE 65-66 to 76). The clean runs use batch 256-1024 where the leaky ones used 128, a 2 to 8 times smaller number of updates per epoch.

**F9. Adaptive 140 is not a result.** Its learning rate was 0.0041. Training accuracy hits 100% by epoch 20 and a loss spike occurs near epoch 33;
the validation-loss checkpoint (epoch 36) lies right after it. Its 78.01% beats every leaky Adaptive run, on a different architecture, at 16 times the leaky learning rate.

**F10. GraphSAGE and Adaptive never got the strong penalty on the input gain.** The optimiser matches the name `static_norm.gamma`, which only GCN_DE has (VERIFIED, and
identical in the legacy trainers); GraphSAGE calls it `agli.gamma` and Adaptive `adaptive_input.gamma`. The thesis (section 5.5.2) describes the stronger L2 as applied.
A per-subject panel I opened by mistake (section 6) showed gain magnitudes of about 0.8-1.0 for every band in the clean runs, near their initial value 1.0; INFERRED consistent.

**F11. Scheduler records conflict.** The thesis says LOSO used cosine annealing over 100 epochs. The trainer script at the Feb 10 commits (`734c498`,
`77d5562`) uses OneCycleLR with 60 epochs for the LOSO path, while the Feb 8 and Jan versions use cosine. Whether 125, 127 and 129 ran cosine or OneCycle cannot be
settled from the record.

**F12. "Arch Mismatch".** The aggregated feature-importance plot of leaky Attempt 125 contains only "Arch Mismatch" panels: the analysis script could not load its
weights into the default architecture. INFERRED: 125 may not have used the default 128-wide, 2-layer configuration. Not verified.

## 4. Image comparisons

Only pooled or aggregated images were opened. Panels are labelled with attempt, date and result; blue = leaky, red = clean. In the leaky plots "Val" is the
**test session**; in the clean plots it is the **validation split**: the curves are not measuring the same thing.

| Figure | Shows |
|---|---|
| [summary_accuracy_by_attempt.png](4s-leaky-vs-clean_figures/summary_accuracy_by_attempt.png) | every attempt of the four groups; hollow = older architecture, light = uncertain version, red = clean |
| [A_sesshold_leaky_feb.png](4s-leaky-vs-clean_figures/A_sesshold_leaky_feb.png) | Adaptive 110-113: 10 features train to 100% and hold 74-76%; 5 features peak near 62% at epochs 3-8 then decay to 54-59% |
| [A_sesshold_leaky_jan.png](4s-leaky-vs-clean_figures/A_sesshold_leaky_jan.png) | Adaptive 36-39: train accuracy 100% within about 10 epochs; test accuracy flat at 72-73, 56, 52, 70 |
| [A_sesshold_best_leaky_vs_clean.png](4s-leaky-vs-clean_figures/A_sesshold_best_leaky_vs_clean.png) | 110 against 140: 140's validation accuracy climbs slowly to 67-70% and a loss spike sits near epoch 33 |
| [S_sesshold_leaky_84-87.png](4s-leaky-vs-clean_figures/S_sesshold_leaky_84-87.png) | GraphSAGE 84-87: test accuracy rises slowly for tens of epochs; test loss has a **second descent after epoch 25** (0.96 to 0.77) |
| [S_sesshold_leaky_27_90_92_103.png](4s-leaky-vs-clean_figures/S_sesshold_leaky_27_90_92_103.png) | 27: test accuracy falls from 66 to 55 while loss reaches 2.4 (unweighted, unsmoothed CE); 90/92: noisy, neutral collapse; 103: stable 72-75 |
| [S_sesshold_leaky_vs_clean.png](4s-leaky-vs-clean_figures/S_sesshold_leaky_vs_clean.png) | 104, 105 against 149, 151: clean validation accuracy peaks near 56% at epoch 7-8 and declines, validation loss minimum at epoch 17-19 |
| [A_loso_confusion.png](4s-leaky-vs-clean_figures/A_loso_confusion.png) | pooled LOSO confusion, Adaptive 63, 129, 145: the clean run's Neutral row is the weak one |
| [S_loso_confusion.png](4s-leaky-vs-clean_figures/S_loso_confusion.png) | pooled LOSO confusion, GraphSAGE 70, 72, 125, 127, 146: the clean run's Positive row is the weak one |

Approximate "reported minus late-epoch" test accuracy read from the pooled Session-Holdout plots (visual estimate, about ±1.5 points; the number is the
reported accuracy, the peak-versus-end gap in brackets): Adaptive 110 76 (+1.5), 111 74 (+0.5 to 1), 112 62 (+2 to 4), 113 62 (+7 to 9), 36 74 (+1 to 2), 37 62 (+4 to 6),
38 62 (+9 to 11), 39 73 (+2 to 4); GraphSAGE 84 74 (+1 to 3), 85 68 (+4 to 6), 86 75 (0 to 1), 87 74 (+5 to 6), 27 67 (+10 to 12), 90 67 (+3 to 5), 92 71 (+3 to 5),
103 76 (+3 to 4), 104 66 (+2 to 3), 105 65 (+1 to 3).

## 5. What could not be established

- Hyperparameters of every leaky run (only inferred); the model version of Attempts 84-92; 129's model version and scheduler; Attempt 64's result.
- The per-epoch held-out curve of any clean LOSO run: `--log_heldout_per_epoch` was not on. So the leak size at 4 s, the terminal-epoch accuracy and the
  cost of early stopping have not been measured.
- Whether the data files were the same ones: the pipelines match by design, not numerically.
- Per-fold leaky LOSO curves: deliberately not opened (section 6).

## 6. Handling of participant-derived images

Pooled and aggregated images only: Session-Holdout training curves (one model over all subjects), pooled confusion matrices. Not opened: per-subject fold plots,
per-subject bar charts and per-subject heatmaps. One image, "AGGREGATED_Feature_Importance" of the clean runs, turned out to contain 15 per-subject panels; it was
opened before that was known, no per-subject value is used here, and the montage containing it was deleted. The Session-Holdout evaluation in F4 ran locally and printed
pooled accuracy only.

## 7. Next steps (yours to run; nothing was launched)

1. **Measure the leak, the rule and the early-stopping cost at 4 s in one run per model** (Adaptive LOSO took about 11 minutes):
   `python -m eeg_gnn.train --mode sub_indep --window_size 4s --model_type ADAPTIVE_DGCNN --patience 10000 --epochs 60 --log_heldout_per_epoch --no_evolution --run_id 9401`
   `python -m eeg_gnn.train --mode sub_indep --window_size 4s --model_type GraphSAGE --patience 10000 --epochs 60 --log_heldout_per_epoch --no_evolution --run_id 9402`
   then `python scripts\experiments\run_audit.py rules ADAPTIVE_DGCNN_DE_4s:9401 GraphSAGE_DE_4s:9402` (terminal, best-validation-accuracy, best-validation-loss and held-out oracle in one table).
2. Re-run the 4 s setups with the thesis Table 3 values (GraphSAGE bs 128, lr 5e-4) to separate batch size from checkpointing.
3. Session-Holdout has no per-epoch held-out logging (`--log_heldout_per_epoch` is LOSO-only); extending it would give the same rule table there. Code change; your call.
4. Fix Attempt 140 by re-running Adaptive 4 s Session-Holdout at 4e-4 before quoting it.
