# Contradiction log

A contradiction that survives confound-differencing is a GENUINE CONFLICT and is
publishable material. One explained by a protocol difference is a CONFOUND - still worth
logging, because the confound itself is often the finding.

## CTR-001 - "subject-independent accuracy on SEED" is not one quantity

- **A** PAP-0001 (RGNN) subject-independent: leave-one-subject-out, train on 14 subjects,
  test on the remaining one. *VERIFIED quote, §6.2 Classification Settings.*
- **B** PAP-0001 (RGNN) subject-dependent: for each subject, first 9 trials train and the
  remaining 6 test. *VERIFIED quote, §6.2 Classification Settings.*
- **Differing factors:** evaluation protocol (across-subject vs within-subject); what the
  held-out unit is (a subject vs a set of trials).
- **Verdict:** CONFOUND - `differing_factor: "LOSO vs within-subject trial split"`.
- **Why it is logged anyway:** both numbers appear in the same paper's tables, and papers
  citing "SEED accuracy" downstream frequently do not say which they took. The confound is
  the mechanism by which the literature's SEED numbers became non-comparable.

## CTR-002 - the best model depends on which frequency band you look at

- **VERIFIED quote, §7.3 Performance Comparison of Frequency Band:** "In subject-dependent
  experiments, STRNN achieves the highest accuracy in delta, theta and alpha bands, BiDANN
  performs best in beta band, and our model performs best in gamma band."
- **Verdict:** GENUINE CONFLICT, in a useful sense - there is no single winner. A paper
  reporting a single headline accuracy has selected a band, and the selection is a degree
  of freedom that is rarely reported as one.
- **Feeds:** RQ-001, and it strengthens the band-selection trap in
  `references/domain-emotion.md` from UNVERIFIED scaffold to VERIFIED.

## CTR-003 (PROVISIONAL, abstract-level) - "LOSO accuracy on DEAP" spans ~57% to ~99%

Logged 2026-09-12 from the Consensus harvest (`logs/harvest/consensus-2026-09-12.json`,
QC-5/QC-6). **Every value below is REPORTED from an abstract; none is VERIFIED against a
results table or a split section.** Nothing here is citable until bridged and read.

- Jana 2022 (CapsNet, DEAP, LOSO): average 0.572 - and the same paper reports a
  best-case 0.854, side by side.
- He 2022 (TCN+ADDA, DEAP, LOSO): 64.33 valence / 63.25 arousal.
- Li Jinyu 2022 (MSRN+MTL, DEAP): 71.29 / 71.92.
- Dhara 2023 (fuzzy ensemble, DEAP, "subject-independent"): 90.84 / 91.65; AMIGOS 99.38.
- Bagherzadeh 2024 (EC-map CNN ensemble, DEAP + MAHNOB-HCI, "LOSO"): 98.66-98.88.
- Hua 2021 (MF-DFS, DEAP, LOSO, **3-class per dimension**): 0.48-0.50.

- **Differing factors visible from abstracts alone:** class count (binary vs 3-class per
  dimension); label thresholding on DEAP's continuous ratings (unstated); whether
  windows from one trial can straddle train/test (unstated); whether any target-subject
  data is used (Quan 2023 says yes for SEED); post-hoc temporal smoothing (Cimtay 2020's
  median filter); and - the INQ-001 factor - how the reported checkpoint was chosen,
  which no abstract states.
- **Verdict:** UNRESOLVED. The two ~99% rows carry a QUALITY flag: four-class LOSO on
  DEAP at 98.8% would exceed every review-level summary in QC-2 (which report a large SD
  vs SI gap), so either the split is not what the abstract calls it or something else is
  leaking. That is a hypothesis to test by reading the split section, not a conclusion.
- **Why it is logged now:** the spread itself is the phenomenon INQ-001 asks about. If
  architecture explained it, the ordering would track model class; on the abstracts it
  tracks reporting practice instead. This is the strongest motivation for the RQ so far
  and is exactly the kind of claim that must not be asserted from abstracts.

## Residual not explained by either confound

Neither confound addresses **how the reported checkpoint was chosen**. On PAP-0001,
`search_paper_text` returned **zero** passages for "hyperparameter" and zero for
"model selection". Under LOSO with no stated inner-validation split, the checkpoint's
provenance is simply unreported. That absence is the seed of RQ-001.

## CTR-004 - one paper, one dataset, three accuracies: 91.07 / 79.28 / 60.93 (Read, 2026-09-14)

- **A** PAP-0380 (*Identifying Stable Patterns*, SEED) headline: DE + LDS + GELM, "a 5-fold
  cross-validation scheme", 91.07 +/- 7.54. *VERIFIED quote, outline 6.1 (paper V-B.1).*
- **B** same paper, train and test on different sessions of one participant: mean 79.28.
  *VERIFIED quote, outline 6.1 (paper V-B.4).*
- **C** same paper, "leave-one-out cross validation ... in a subject-independent approach",
  **linear SVM**: 60.93 +/- 13.95. *VERIFIED quote, outline 6.1 (paper V-B.4).*
- **Differing factors:** split (within-subject k-fold / cross-session / subject-independent)
  **and classifier** (GELM vs linear SVM) change together between A and C.
- **Verdict:** CONFOUND. The ~30-point gap cannot be assigned to protocol alone.
- **Why it matters:** the dataset-introducing paper already carries the subject-dependent vs
  independent gap INQ-001 is built on, and the lineage's headline citation is row A.

## CTR-005 - the architecture ranking depends on the validation protocol (Read, 2026-09-14)

- **A** PAP-0017, LOSO: DeepConvNet best on the clinical tasks (Parkinson's 100.00%,
  Alzheimer's 90.62% median balanced accuracy). *VERIFIED quote, outline 7 (paper 3.3).*
- **B** same data, nested LOSO: "it is ShallowConvNet, the smallest architecture, that
  achieves the highest performance". *VERIFIED quote, outline 7 (paper 3.3).*
- **Differing factor:** only the validation protocol (non-nested vs nested); architectures
  and data held fixed; the non-nested comparator early-stops on the set it is scored on.
- **Verdict:** GENUINE CONFLICT between the two rankings, resolved by the protocol - the
  strongest verified instance in the pool of INQ-001's claim. **Domain caveat:** BCI and
  clinical EEG, raw-signal ConvNets; not affect, not DE-feature graph models.
- **Feeds:** RQ-001 - narrows it to "does the reversal hold on SEED-family DE models?".

## CTR-006 - "LOSO" hides at least three different model-selection regimes (Read, 2026-09-14)

- **A** PAP-0010 (EEGain benchmark): inner 80/20 split, checkpoint = best validation accuracy
  (VERIFIED 6.2) - but the framework section says the split samples "equally from all the
  classes" (VERIFIED 5.3); subject-disjointness of the inner split is stated inconsistently.
- **B** PAP-0011: 9 train / 3 validation / 3 test subjects per fold; validation-selected
  checkpoint (VERIFIED outline 3). Same authors show test-set selection adds +0.1036 on
  subject-dependent SEED trajectories (VERIFIED outline 4, 5.1).
- **C** PAP-0005 (CLISA, SEED LOSO): early stopping on "validation accuracy", no validation
  set separate from the held-out subject defined (VERIFIED 4.4; absence recorded as a named
  search). PAP-0001 (RGNN) and PAP-0310 (BiHDM): no rule stated (zero-hit searches), and
  BiHDM's discriminator also consumes the test subject's unlabelled EEG (VERIFIED §4).
- **Verdict:** CONFOUND inside every published "SEED LOSO" comparison table: rows with
  subject-disjoint inner validation, unspecified validation, and transductive access sit
  side by side. Unresolvable from the text for C and for RGNN/BiHDM.

## CTR-006 update - DGCNN adds a fourth independent zero-hit instance (Read continuation, 2026-09-14)

- **D** PAP-0009 (DGCNN, the architecture root of this repo's own GCN_DE/Adaptive_DGCNN
  models) read in full from a manually-fetched IEEE PDF, not abstract-derived. Its LOSO
  table (Table 3: 14 train / 1 test, repeated per subject) is never tied to a
  model-selection split independent of the test subject. `hyperparameter`, `model
  selection`, and `early stopping` do not appear anywhere in the 10-page text; the only
  "cross validation" occurrences name the outer LOSO test scheme itself (S4.2.2), never an
  inner tuning split. Algorithm 1's stopping rule is stated only as "until the iterations
  satisfy the predefined algorithm convergence condition" - undefined. *VERIFIED, full text
  read, `logs/read/PAP-0009.json`.*
- **Updated verdict:** four of four architecture anchors read so far (RGNN, BiHDM, CLISA,
  now DGCNN) share the identical gap. Two domain-adaptation anchors read in the same pass
  (PAP-0016 multisource transfer, PAP-0008 latent-representation DA) do NOT share it - both
  explicitly disclose their hyperparameter-selection procedure (leave-one-out CV on
  calibration data; early stopping on training loss, respectively). This sharpens the
  finding: undocumented model-selection is common among the pure architecture-comparison
  papers specifically, not a field-wide inevitability - some papers in the same pool show
  it is possible to disclose this and don't.

## CTR-007 (PROVISIONAL, abstract-level) - three T2 abstracts independently quantify the exact mechanism INQ-001 asks about

Logged 2026-09-14 from 3 of the 19 T2 cards given minimal coverage in `ADR-008`. **Every
value below is REPORTED from an abstract; none is VERIFIED against a results table or a
methods section.** Nothing here is citable until a full read bridges it - queued as the
highest-priority candidates for the next Read pass.

- PAP-0084 (*The Role of Review Process Failures in Affective State Estimation*, 101 DEAP
  studies reviewed, controlled error-injection experiment): "such methodological flaws can
  inflate the classification accuracy by up to 46%" and "nearly 87% of the reviewed papers
  contained one or more of these errors" (data leakage from improper segmentation, flawed
  hyperparameter optimization, among others). This is the same error family as CTR-005/006,
  independently measured at survey scale rather than shown in one architecture pair.
- PAP-0241 (*Capsule neural networks on spatio-temporal EEG frames*, DEAP, CapsNet): its own
  abstract reports "a best-case accuracy of 0.85396 and average case accuracy of 0.57165 for
  LOO subject, and a best case of 1.0 and average case of 0.51071 for unseen-subject-unseen-
  record classification" - a ~0.49 best-case-vs-average-case gap stated by the authors
  themselves, in the same abstract, without flagging it as a reporting concern.
- PAP-0227 (*What Causes Performance Degradation in Cross-Subject EEG Classification?*):
  attributes the drop to two mechanisms - "inter-subject variability and shortcut learning" -
  neither of which is validation-protocol choice or architecture. A third candidate
  explanation, independent of the two CTR-005/006 have documented so far.
- **Verdict:** UNRESOLVED, provisional. Three independent abstracts, none read in full,
  converge on the same family of finding CTR-004 through CTR-006 established from full-text
  reads: reported SEED/DEAP accuracy is highly sensitive to exactly how the checkpoint or
  sample split was chosen, at a magnitude (up to 46 points; a 0.49 best/average gap) larger
  than most architecture deltas in this pool.
- **Why it is logged now:** the same reason as CTR-003 - the pattern recurring at
  abstract-scale, independently of the full-text instances already verified, is itself
  evidence that INQ-001's question is a real fault line in the field rather than an artifact
  of the four architecture anchors chosen for T1.

## CTR-008 - no two SEED cross-subject headline numbers are comparable on the text; PAP-0043's abstract outruns its body (Extract run 1, 2026-09-14)

- **A** `logs/benchmarks.json`: 28 cross-paper pairs over the SEED headline numbers of 8 T1
  papers (RGNN 85.30, CLISA 86.4, PAP-0008 88.28, DGCNN 79.95, EEGain DeepConvNet 0.55,
  PAP-0011 strict 0.5348, PAP-0016 87.22, BiHDM 85.40). **0 of 28 comparable.** 26 differ on
  at least one trap stated in both papers (most often input features 22, bands 13, split 13,
  target access 12, selection 10); the other 2 (RGNN-BiHDM, PAP-0008-DGCNN) fail only on
  traps neither paper states. Normalisation scope is unstated in 28 of 28 pairs, session
  handling in 25. *Each attribute VERIFIED against source text or recorded UNSTATED.*
- **B** RGNN, a SOTA LOSO row cited as inductive in four earlier passes, trains NodeDAT on
  "unlabelled target/testing data" (§IV-B). Three of the five highest SEED LOSO rows (RGNN,
  BiHDM, PAP-0008) are transductive; PAP-0016's rows use labelled calibration trials of the
  test subject.
- **C** PAP-0043 abstract: accuracy-based early stopping selects "checkpoints with lower test
  accuracy than both loss-based early stopping and post-hoc selection". Body (§5, Table 2):
  each criterion is tested only against the test-optimal checkpoint; the evidence is an
  acceptance rate (0.43% accuracy vs ~5-6% loss-based, cross-entropy training), and no direct
  accuracy comparison between criteria is reported. All three "lower" phrasings occur in the
  Abstract and §1 only. Data are 52 UCI tabular datasets, not EEG.
- **Verdict:** A and B CONFOUND - the leaderboard is a mixture of protocols, not a ranking. C
  CONFOUND between an abstract's claim and its own evidence - the direction holds (accuracy is
  the weaker selection signal), the magnitude is unreported.
- **Feeds:** RQ-001 (its prediction cannot be tested from published tables; it needs the
  experiment) and O-2 (PAP-0043 supports loss-based selection, not the size of the gain).

## CTR-009 - how big "the selection effect" is depends on whether a compared rule touches the test subject (Synthesise, 2026-09-15)

- **A** Contrasts where one arm has test access. PAP-0011 (SEED, subject-dependent trajectories,
  DGCNN): test-set repeated evaluation beats the terminal-epoch checkpoint by +0.1036 (BR-005,
  *VERIFIED §5.1*). PAP-0017 (clinical and BCI EEG): the non-nested comparator early-stops on the
  set it is scored on, and moving to nested LOSO reverses the architecture ranking (CTR-005,
  *VERIFIED §3.3*).
- **B** Contrast between three clean rules. PAP-0060 (LibEER), SEED-IV cross-subject, subjects
  split 0.6/0.2/0.2 (RD-0060-01), sessions treated as distinct subjects (RD-0060-02). Rules: best
  validation epoch, last epoch with validation merged into training, first epoch where
  validation loss improves by less than 1% within 10 epochs (RD-0060-04, *VERIFIED V-C.3*).
  Table VIII (*VERIFIED p. 14*): per-architecture range across rules 0.00-7.74 points (mean
  2.94); the architecture average moves 32.74-34.54 (1.80); the architecture range within a rule
  is 12.21 / 13.00 / 12.60. DGCNN is first under all three rules; ranks 2-5 reorder (DBN goes
  from 2nd to 5th) (*INFERRED arithmetic on VERIFIED values*).
- **Differing factors:** (1) whether any arm has test-subject access - yes in A, no in B;
  (2) SEED subject-dependent or non-affect EEG vs SEED-IV cross-subject; (3) LOSO or nested LOSO
  vs one 60/20/20 split; (4) B reports no spread and no seed for Table VIII, and LibEER's own
  V-C.4 finds seed alone moves CDCN by about 20% (RD-0060-07), larger than B's largest rule effect.
- **Verdict:** CONFOUND. The two are not measuring the same thing. *Reconciliation, INFERRED:*
  a selection "effect" is large when one arm leaks and small-to-moderate between clean rules; the
  top architecture was stable under clean rules in B, but the middle of the ranking was not.
- **Feeds:** RQ-001. Its prediction (b) - inner-split strategy moves accuracy by an amount
  comparable to architecture gaps - is **not supported for clean rules on SEED-IV cross-subject**
  in the one paper that tests it (architecture range about 4 times the mean rule range). It is not
  killed (1 paper, not LOSO, no spread, possible session-level subject overlap). RQ-001's contrast
  must separate leaky from clean rules; in this repo the leaky arm is the test-subject
  normalisation (`ADR-010` D6), not the checkpoint rule.
- **Provisional note (abstract-level, not a verdict):** two affect reviews conclude that transfer
  or adaptation methods do best cross-subject - PAP-0085 "transfer learning methods seem to perform
  better than other approaches", PAP-0082 "domain adaptation and multimodal fusion partially close
  this gap" (*REPORTED, abstracts*). The top adaptation rows those conclusions would rest on use
  test-subject data (CTR-008 B), so the conclusions may partly measure target access. Unverified
  until the reviews' tables are read.

## Phase 7 verdict review (Synthesise, 2026-09-15)

Every entry above re-checked for a verdict. Nothing was deleted; this table is the ruling
carried into phase 8.

| CTR | Verdict | Firm or provisional | What changed at phase 7 |
|---|---|---|---|
| CTR-001 | CONFOUND | firm (VERIFIED, RGNN §6.2) | nothing |
| CTR-002 | GENUINE CONFLICT (no single band winner, within one paper) | firm (VERIFIED, RGNN §7.3) | nothing |
| CTR-003 | **PROVISIONAL CONFOUND** - class count and label scheme visibly differ across rows (binary vs 3-class per dimension); the ~99% rows remain UNRESOLVED | **provisional, carried into phase 8** | 5 of 6 rows now bridge to pool cards at title-token overlap 1.00: Jana -> PAP-0241, Bagherzadeh -> PAP-0039, He -> PAP-0163 (T3), Li Jinyu -> PAP-0033, Dhara -> PAP-0019; Hua 2021 is not in the pool. None read in full. The CTR-003 numbers came from Consensus summaries; PAP-0019's own abstract sentence gives 99.38% "subject-independent" without naming the dataset (CTR-003 says AMIGOS) - consistent, unverified. Still not citable. |
| CTR-004 | CONFOUND | firm (VERIFIED, PAP-0380) | nothing |
| CTR-005 | GENUINE CONFLICT, resolved by protocol | firm (VERIFIED, PAP-0017 §3.3); non-affect caveat stands | now bounded by CTR-009: its non-nested arm has test access |
| CTR-006 | CONFOUND | firm (VERIFIED, 4 full reads + update D) | PAP-0060 V-A reports the same absence of a three-way split for all 17 models it re-runs (RD-0060-03; REPORTED as a claim about those papers) |
| CTR-007 | **PROVISIONAL - no CONFOUND/GENUINE CONFLICT verdict assignable.** It is a set of three corroborating abstracts, not two conflicting claims. The one latent conflict - PAP-0084 (methodological flaws) vs PAP-0227 (inter-subject variability and shortcut learning) as the cause of cross-subject loss - names mechanisms that are not mutually exclusive: a CONFOUND candidate. | **provisional, carried into phase 8** | none of PAP-0084, PAP-0227, PAP-0241 read in full since; all three PDFs are on disk (`sources/manual-fetch/`), so firming it up is a read, not a fetch |
| CTR-008 | CONFOUND (A, B, C) | firm (VERIFIED) | nothing |
| CTR-009 | CONFOUND | firm on the VERIFIED values; reconciliation INFERRED; review-conclusion note provisional | new |

## CTR-007 phase 8 update - read in full or in part, verdict CONFOUND (Interrogate, 2026-09-15)

All three papers were read from the PDFs on disk (`ADR-012`; records `logs/read/PAP-0084.json`,
`PAP-0227.json`, `PAP-0241.json`, quotes machine-matched).

- **PAP-0084** (main text in full). Every experiment is subject-dependent DEAP with kNN on PSD.
  Leak-vs-clean contrasts on valence: segment-level k-fold vs leave-one-trial-out gap about 45
  points (RD-0084-04); hyperparameters tuned on test data +21.9 points (RD-0084-03); global feature
  selection +15.2. 88 of 101 reviewed papers carry at least one of four pitfalls ("almost 87%",
  RD-0084-01). The abstract's "up to 46%" matches no body figure. *VERIFIED.*
- **PAP-0227** (full text). **No emotion dataset** (RD-0227-02; body text 0 hits for DEAP and
  DREAMER). With one architecture (EEGConformer), moving from a pooled sample-level split to a
  subject-level split costs multi-class-per-subject tasks 0.60-1.86 F1 and single-class-per-subject
  tasks 30.66-49.77 F1 (RD-0227-04). Label permutation shows the latter is a subject-identity
  shortcut (RD-0227-05). The abstract's placement of emotion recognition among the tasks "mainly
  affected by inter-subject variability" (RD-0227-01) is untested in the paper. *VERIFIED.*
- **PAP-0241** (targeted). "Best case" is the best test epoch or run (RD-0241-01/02), and the
  authors themselves name the 51.071% unseen-subject-unseen-record average as "a proper gauge"
  (RD-0241-03). **Correction to the original CTR-007 entry:** "without flagging it as a reporting
  concern" is FALSE for the body; it holds for the abstract only. The paper also z-scores each
  subject with its own statistics before splitting (RD-0241-08). *VERIFIED.*

- **The latent conflict.** PAP-0084 finds segment-level splitting inflates DEAP by about 45 points.
  PAP-0227 finds a pooled sample-level split costs multi-class-per-subject tasks under 2 F1.
- **Differing factors:**
  1. *What the shared unit is.* In PAP-0084 it is segments of one trial, all carrying that trial's
     label. In PAP-0227's multi-class tasks, each sample carries its own label.
  2. *Scope of the split.* Within-subject in PAP-0084; pooled across subjects in PAP-0227.
  3. *Model and input.* kNN on PSD vs EEGConformer on raw EEG.
  4. *Data.* DEAP vs non-affect datasets.
- **Verdict: CONFOUND.** Firm on the VERIFIED values.
- **Reconciliation (INFERRED).** PAP-0227's own mechanism predicts PAP-0084's result: a shortcut
  appears when an identity unit carries a constant label. SEED and DEAP label per trial, so under
  segment-level splits an emotion dataset behaves like PAP-0227's single-class-per-subject case,
  at the trial level.
- **Status:** no longer provisional.
- **Consequence for this repo (VERIFIED by reading code):** Session-Holdout validation is carved
  by trial, not by sample, at HEAD (`src/eeg_gnn/train.py:266-279`), with trial ids unique per
  subject, session and trial (`src/eeg_gnn/data/seed.py`). The trial shortcut does not apply to
  its checkpoint selection.

## CTR-009 phase 8 update - three more measurements, one caveat removed (Interrogate, 2026-09-15)

- **Leaky arm, one more instance:** PAP-0084, hyperparameters tuned on test data, +21.9 points
  (DEAP subject-dependent, kNN; RD-0084-03). Consistent with "large when a rule touches the test
  set". *VERIFIED.*
- **Session caveat on B removed:** SEED and SEED-IV cross-subject tasks in LibEER use only the first
  session (RD-0060-10), so Table VIII cannot place one person on both sides. SEED-V uses all three
  sessions (RD-0060-11), so a straddle is possible there (INFERRED). *VERIFIED.*
- **Architecture range under the clean rule is wider than Table VIII's five models:** Table VI, 17
  deep models, cross-subject, validation-F1 checkpoint, seed 2024 (RD-0060-09, -13): SEED 28.24
  points, SEED-IV 30.52 points (RD-0060-14/15; INFERRED arithmetic).
- **LibEER itself falls back to test-set selection** when no validation set exists (RD-0060-12). Its
  Table IV reproductions (train:test splits only) sit a mean 24.57 points above Table VI for 7
  models on SEED cross-subject. That gap is confounded by training size, sessions and probable
  test-set selection (INFERRED), so it is not a clean leaky-arm measurement.
- **Target access, within one paper:** RGNN Table III (§VII-A, subject-independent): removing
  NodeDAT costs -3.38 (SEED) and -2.19 (SEED-IV). That is more than any graph-structure ablation in
  the same table (largest -2.88) (VERIFIED values from cached arXiv text; INFERRED arithmetic).
- **Verdict unchanged:** CONFOUND.
- **Research questions:** generated from CTR-009, CTR-008 and the normalisation gap are RQ-002,
  RQ-004 and RQ-005 (alive), and RQ-003 (killed); see `logs/rqs.json`.

## Phase 8 verdict review (Interrogate, 2026-09-15)

| CTR | Verdict | Firm or provisional | Change at phase 8 |
|---|---|---|---|
| CTR-001 | CONFOUND | firm | none |
| CTR-002 | GENUINE CONFLICT | firm | none |
| CTR-003 | PROVISIONAL CONFOUND; ~99% rows UNRESOLVED | **still provisional** | none of its papers was read this run (brief item 2 named CTR-007's three); carried past phase 8 as an open read |
| CTR-004 | CONFOUND | firm | none |
| CTR-005 | GENUINE CONFLICT, resolved by protocol | firm | none |
| CTR-006 | CONFOUND | firm | none |
| CTR-007 | **CONFOUND** | **firm** (was provisional, no verdict) | all three papers read; one original claim about PAP-0241 corrected as FALSE for the body |
| CTR-008 | CONFOUND | firm | none |
| CTR-009 | CONFOUND | firm; reconciliation INFERRED | PAP-0084 leaky arm added; LibEER session caveat removed for SEED/SEED-IV; RGNN target-access ablation added |
