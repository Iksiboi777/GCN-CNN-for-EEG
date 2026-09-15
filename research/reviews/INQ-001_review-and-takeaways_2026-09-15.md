# INQ-001 — review and takeaways

| | |
|---|---|
| **Inquiry** | `INQ-001` — does inner-validation split choice account for more cross-subject SEED-family variance than architecture choice does? |
| **Written at** | Phase 8 (Interrogate → Ship), 2026-09-15, after Synthesise run 1 (`ADR-011`) and Interrogate run 1 (`ADR-012`), same date. Supersedes `INQ-001_review-and-takeaways_2026-09-14.md`. |
| **Evidence base** | 15 of 15 T1 papers read from full text (75 verified quotes with section ids); PAP-0043 read in full; PAP-0227 and PAP-0084 read in full; PAP-0060 (LibEER, 17 quotes) and PAP-0241 targeted; other T2 at abstract level. 106 T1+T2 papers in 8 clusters. 5 RQs kill-checked at title/abstract level (3 alive). Gate 5 reached by recorded override (`ADR-009`). |
| **Source of truth** | `board.json`. Where this file disagrees with it, this file is stale. |

---

## 1. The answer in three sentences

**Not settled, and the evidence now splits by whether a selection rule touches the test
subject:** when it does, the effect matches architecture gaps — about 10 points for one DGCNN on
SEED (PAP-0011), and a reversed architecture ranking on clinical EEG (PAP-0017). When only clean
rules are compared, the one SEED-family test — LibEER on SEED-IV, one subject split, not LOSO
(PAP-0060 §V-C.3, Table VIII) — finds the architecture range (about 12–13 points) roughly four
times the mean effect of switching rule (2.94), with the top model unchanged. Published
leaderboards cannot arbitrate (0 of 138 cross-paper SEED pairs are comparable), and the kill checks
leave three questions that only an experiment on this repo can answer: whether a leaky checkpoint
rule outweighs architecture while clean rules do not (RQ-002), whether access to the held-out
subject's unlabelled data outweighs architecture (RQ-004), and how much of the known gain from
per-subject normalisation survives when that normalisation may only use data already seen (RQ-005).

## 2. Reading map

The located reading map (three tables, every row a paper + section) is in the report,
`reports/inner-validation-split-vs-architecture_2026-09-15.md` §5. The shortest useful path:

| To… | Read | Section |
|---|---|---|
| get the vocabulary | PAP-0014 Kapoor & Narayanan | taxonomy, [L1] and [L1.2] |
| see the conclusion's best evidence | PAP-0017 Del Pup et al. | §3.3, Table 4 |
| see the SEED-specific effect size | PAP-0011 Suo & Li | §5.1 and Limitations |
| see the gap in this repo's own lineage | PAP-0009 DGCNN | §4.2.2 and Algorithm 1 (§3.2) |
| implement the comparator | PAP-0017 | §2.3, Fig. 1 (nested LOSO) |
| see the counter-evidence | PAP-0060 LibEER | §V-C.3, Table VIII; the split in §III-B.2, §III-C and §III-D |
| see target access outweigh graph structure in the lineage's own table | PAP-0001 RGNN | §VII-A, Table III |

## 3. The revelations

1. **An architecture ranking is not stable under a change of validation protocol.**
   PAP-0017 §3.3: DeepConvNet wins under LOSO, ShallowConvNet under nested LOSO (RD-0017-01).
   *Surprising to the field*: the paper frames it as a finding. *Surprising to me*: the
   larger model gained most from the leakier protocol, which is exactly the direction that
   would inflate "new architecture beats old" results. VERIFIED, non-affect domain.
2. **SOTA SEED LOSO numbers are mostly transductive.** RGNN's NodeDAT uses "unlabelled
   target/testing data" (§IV-B), BiHDM's discriminator uses unlabelled testing data
   (§III-B, RD-0310-02), PAP-0008 calls itself "a transductive machine learning design"
   (RD-0008-02). *Surprising to me*: RGNN's transductive use was only found in this run,
   after four earlier passes described RGNN as a plain LOSO model. VERIFIED.
3. **The lineage root is silent.** DGCNN (PAP-0009), the model this repo descends from,
   never names a hyperparameter, model-selection or early-stopping rule; its stopping rule
   is "the predefined algorithm convergence condition" (RD-0009-03). VERIFIED.
4. **Disclosure is possible in the same literature.** PAP-0016 restricts hyperparameter
   search to calibration data (RD-0016-02); PAP-0008 early-stops on training loss
   (RD-0008-03). Silence in the architecture papers is a convention, not a necessity. VERIFIED.
5. **No published SEED cross-subject number is comparable to another paper's.** 0 of 138
   cross-paper measurement pairs pass a trap-by-trap check (`logs/benchmarks.json`, CTR-008);
   normalisation scope is unstated in every headline pair, session handling in 25 of 28.
   RGNN (85.30) and BiHDM (85.40), a 0.10-point "SOTA" margin, differ on nothing either paper
   states and share five traps neither states. *Surprising to me*: I expected DGCNN and BiHDM,
   which share an author (W. Zheng, per BiHDM ref. [28]), to share a protocol; they differ on input features. VERIFIED (per-trap, against source).
6. **"Don't stop me now" is weaker than its abstract.** PAP-0043's abstract says accuracy-based
   early stopping selects checkpoints with lower test accuracy than the alternatives; its §5
   and Table 2 only test each criterion against the test-optimal checkpoint and report
   acceptance rates (0.43% vs ~5–6%), not an accuracy gap, on 52 tabular UCI datasets
   (RD-0043-03/05). The direction is supported; the size is not reported. VERIFIED.
7. **This repo's own LOSO normalises the held-out subject with its own statistics.**
   `src/eeg_gnn/data/seed.py:152-154` is called before the LOSO branch
   (`src/eeg_gnn/train.py:331,337` at HEAD). *Surprising to me*: `PROJECT-STATE.md` states
   LOSO is unaffected by the normalisation leak. VERIFIED by reading code, not by a run.
8. **Between clean selection rules, architecture dominates — in the one place it was measured.**
   LibEER re-ran five architectures on SEED-IV cross-subject under three checkpoint rules, none
   touching the test set: architecture range 12.21–13.00 points within a rule, one architecture's
   range across rules 0.00–7.74 (mean 2.94); DGCNN first under all three, ranks 2–5 reordered
   (PAP-0060 §V-C.3, Table VIII, RD-0060-04..06). *Surprising to me*: the PDF had been on disk
   since `ADR-008`, pinned T2 as "code and re-measurement rather than an argument to read"; only
   clustering, which made LibEER the lone affect benchmark re-running this repo's lineage,
   prompted the search that found it. VERIFIED values, INFERRED arithmetic; one split, no spread for
   the R1/R2 columns; the SEED-IV cross-subject task uses one session per person, so it does not
   straddle (RD-0060-10, settled at phase 8) (CTR-009).
9. **What this repo's audit calls a leak, other papers publish as a method.** Per-subject or
   per-experiment normalisation is presented as a cross-subject gain at least four times:
   PAP-0032 (stratified normalisation); Li G. et al. 2022, where experiment-level batch
   normalisation takes SEED from 73.33% to 89.63% with logistic regression; Li G. et al. 2023;
   and Chen et al. 2023 (Personal-Zscore). All four are abstracts, so this is REPORTED, and it
   killed RQ-003. PAP-0241 applies subject-wise z-scoring inside its own cross-subject pipeline
   (§3.2.1, VERIFIED). *Surprising to me*: none of them frames the gain as unlabelled test-subject
   access. What stays unmeasured is how much of it needs data from later in the test session
   (RQ-005).
10. **In the lineage's own ablation table, target access outweighs graph structure.** RGNN Table III
    (§VII-A, subject-independent): removing NodeDAT, which trains on unlabelled test-subject data,
    costs −3.38 on SEED. The largest graph-structure ablation costs −2.88 and a random adjacency
    matrix −1.73. *Surprising to me*: RGNN presents NodeDAT as a regulariser for robustness, not as
    a change of protocol. VERIFIED values from cached arXiv text, INFERRED arithmetic.
11. **Three abstracts in the pool outrun their own bodies.** PAP-0043 (phase 6, revelation 6);
    PAP-0084, whose "up to 46%" matches no figure in the body (about 45 points for segmentation,
    +21.9 for test-set tuning); and PAP-0227, whose abstract files emotion recognition under the
    tasks "mainly affected by inter-subject variability" although it tests no emotion dataset
    (RD-0227-01/02). VERIFIED. The 85 abstract-only placements behind the clusters inherit that
    risk.

**What clustering surfaced, stated plainly.** Placing 106 papers in 8 clusters (`board.json`,
`ADR-011`) produced **one new revelation (8)** and **two new, provisional rows in §4**:
normalisation scope as an unreported gain mechanism, and review-level "adaptation does best"
conclusions. Everything else the clusters show is already above:
- graph-model silence on selection: revelations 2–3;
- adaptation papers' test-subject access and their disclosures: revelations 2 and 4;
- the protocol cluster's magnitudes: revelation 1 and report §4.5.

The non-graph architecture and feature-engineering clusters (25 papers, none read) contribute
no usable evidence, so nothing from them is added.

**What interrogation added (phase 8).** Revelations 9–11 and two rows in §4: emotion data
under the shortcut taxonomy, and LibEER's fallback to test-set selection. The normalisation row
lost its "provisional" label and changed type: it is now a reporting gap, not a research question.

## 4. What the literature did not consider

| Omission | Evidence | Gap type | Cost |
|---|---|---|---|
| How the LOSO checkpoint and hyperparameters were chosen, in architecture papers | zero-hit `arxiv.search_paper_text`: RGNN "hyperparameter" 0 / "model selection" 0; BiHDM "hyperparameter" 0 / "epoch" 0; DGCNN full text, terms absent; CLISA validation set undefined | methodological-artifact | 1–6-point architecture deltas in SEED tables cannot be attributed to architecture |
| Model selection as a coded dimension in the evaluation review | PAP-0010 `search_paper_text("model selection")` = 0 | neglect | the field's own audit undercounts the problem |
| A named leakage subtype for selection on the test fold | PAP-0014 full taxonomy read, no such subtype | confusion | this repo's historical defect has no citable name |
| Transductive vs inductive LOSO as different protocols | RGNN §IV-B, BiHDM §III-B, PAP-0008 §IV.B | confusion | mixed leaderboards overstate the inductive state of the art |
| Split rule × architecture on an affect dataset, under LOSO, with a leaky arm | PAP-0011 Limitations (RD-0011-04); PAP-0017 non-affect; PAP-0060 V-C.3 crosses only *clean* checkpoint rules on one SEED-IV split | application (narrowed at phase 7) | the leaky-vs-clean contrast INQ-001 turns on is unmeasured on the SEED family |
| Normalisation scope as test-subject access | UNSTATED in 28 of 28 cross-paper benchmark pairs (VERIFIED per trap); LibEER pipeline never names it; PAP-0241 §3.2.1 subject-wise z-score (VERIFIED); gain published as a method ≥4 times (RQ-003 kill, abstracts); PAP-0084 names global preprocessing statistics as a pitfall and never measures it (RD-0084-05) | confusion — a reporting gap; **not** a research question since RQ-003 was killed | a gain mechanism this repo uses is invisible on every leaderboard; its causal share is RQ-005 |
| Emotion data under the subject-shortcut taxonomy | PAP-0227 abstract (RD-0227-01) vs body: no emotion dataset (RD-0227-02) | confusion | per-trial labels make a trial a constant-label unit, so segment-level splits can carry a trial shortcut the taxonomy says emotion tasks lack (INFERRED) |
| A benchmark library that silently reverts to test-set selection | PAP-0060 §IV-3 (RD-0060-12), against its own §III-E criticism (RD-0060-08) | methodological-artifact | its Table IV "reproductions" are probably test-selected (INFERRED) |
| Review conclusions that adaptation does best, over rows with test-subject access — *provisional* | PAP-0085, PAP-0082 abstracts (REPORTED); CTR-008 B (VERIFIED) | confusion | "DA closes the cross-subject gap" may partly measure target access; unverified until the reviews' tables are read |

## 5. The setbacks

- **Gate 5 was overridden.** Three Elsevier T2 papers (PAP-0246, PAP-0255, PAP-0272) have no
  open-access copy; they are abstract-less and unread. Cost: low for the conclusion — they
  are architecture papers, not protocol studies — but the T2 layer is incomplete forever.
- **arXiv rate-limited and timed out** through most of Read run 1; seven T1 papers had to be
  fetched by hand, and six of 37 transcribed quotes drifted from the printed text before
  machine-checking caught them (`ADR-007` D3). Cost: a real fabrication risk, contained.
- **No S2 API key**, so the C36 body-text novelty check has never run. Phase 8 ran every check at
  title/abstract level. The threat to RQ-001 was real: once PAP-0084 was read, it met criterion (a)
  and killed RQ-001. Cost: a body-text search could still kill RQ-002, RQ-004 or RQ-005.
- **arXiv was unreachable for the whole phase-8 session** (`check_alerts` timed out twice, one
  search timed out). Cost: the four topic watches went unchecked.
- **PAP-0043** was read in full this run and complicates its own abstract (revelation 6):
  it can justify *which* signal to select on, not a claimed accuracy gain.
- **Gate 3's seeds predicate reads a stale list** — a silent pass left unfixed.
- **Gate 7's coded check counts clusters, not coverage**, so it passed before this run on two
  stubs, one of them empty. The clusters now cover 106 of 106 papers, but 89 placements rest on
  an abstract or a title. Cost: the adaptation-vs-generalisation boundary may move once read.
- **A load-bearing paper was mis-pinned.** LibEER sat at T2 as "code and re-measurement" through
  three Read passes; it holds the only SEED-family selection-rule × architecture experiment.
  Cost: one run of the review carried an answer ("no published source for SEED") that the pool
  already contradicted. Its unified tables (IV–VI) were read at phase 8; §I–II and VI–VII still are not.
- **CTR-007 is firmed (CONFOUND), but one of its original claims was wrong.** CTR-007 said PAP-0241
  did not flag its best-case/average gap; its body does (RD-0241-03). Cost: an abstract-level
  contradiction entry carried a false statement for one phase. **CTR-003 remains provisional.**

## 6. What I take away

**Changes to this repo's code**

| file:line (HEAD) | What changes | Verify after |
|---|---|---|
| `src/eeg_gnn/data/seed.py:152-154` via `src/eeg_gnn/train.py:331` | normalisation statistics must not come from the held-out LOSO subject (or the transductive rule must be declared) | LOSO accuracy with training-only statistics, same seeds |
| `src/eeg_gnn/training/engine.py:364` | the checkpoint is kept on best validation **accuracy**; switch the selection signal to validation loss (PAP-0043 §5, Table 2 — tabular data, INFERRED transfer) | selected epoch and LOSO accuracy per fold, accuracy- vs loss-selected |
| `src/eeg_gnn/training/engine.py:378-391` | the patience rule is now enabled in the uncommitted working tree (`patience` 20) but still stops on validation **accuracy**, PAP-0043's weakest signal — switch it to validation loss along with line 364; PAP-0011 §5.2 shows subject-disjoint validation peaks at epoch 2–3 on SEED | selected-epoch distribution per fold |
| `src/eeg_gnn/train.py:131-139` | add a nested-LOSO option (PAP-0017 §2.3) as the comparator for the current 2-subject inner split | per-fold accuracy, current vs nested |
| `src/eeg_gnn/training/engine.py:345-364` (checkpoint loop) | validation loss and accuracy are already logged per epoch (`manager.update_history`, line 363 at HEAD); add **held-out-subject accuracy per epoch** as a diagnostic log that the selection rule never reads | RQ-002's four rules read post hoc from one trajectory reproduce the checkpoint the current rule picks |

**Changes to how this repo reports numbers**

| Number | Now | Must say |
|---|---|---|
| README LOSO accuracies (82.3 / 77.5 / 76.9) | pre-fix test-set selection, plus test-subject normalisation | not reportable as inductive held-out accuracy; after O-0 they remain transductive-normalised until O-1 lands, and must say so |
| "~82% vs 90–93% SOTA" gap | compares against transductive rows | compare only to inductive rows with a stated selection rule |
| Epoch count behind each reported run | the docs now say 60 (`config.py:67`; reconciled 2026-09-14), and early stopping is enabled in the working tree, so runs no longer share one epoch count | the selected epoch per fold, reported with each number |

**Changes to the planned experiment**

- The crossed experiment (O-3) is now three RQs on one grid:
  - **Grid:** architectures {GCN_DE, Adaptive_DGCNN, GraphSAGE} × normalisation {training-only,
    full-session per-subject, causal running statistics}, LOSO, 3 seeds.
  - **Checkpoint rules:** read post hoc from the per-epoch log.
  - **What each RQ uses:** RQ-002 the training-only arm; RQ-005 the three normalisation arms;
    RQ-004 adds ≥2 transductive models with an ablatable target-data component.
  - Without the architecture factor no ratio comes out, and LibEER shows the answer is that ratio.
- Keep the leaky and clean arms separate. In this repo the checkpoint rule is already clean
  (validation subjects, `src/eeg_gnn/train.py:131-139` at HEAD; about `:185-195` in the uncommitted
  working tree); the leaky arm is the test-subject normalisation (`src/eeg_gnn/data/seed.py:152-154`).

**Changes to how the next inquiry is designed**

- Record *selection regime* and *target access* on every benchmark row from the start; they
  were invisible in every abstract and decisive in every full text.
- Never treat a paper's own comparison table as a benchmark source: RGNN, BiHDM and CLISA
  tables mix reproduced and literature-copied rows.

## 7. What this means for the project's other inquiries

There is no other open inquiry. On the objectives ladder in `PROJECT-STATE.md`:

- **O-0** (re-run the sweeps): `NEXT-STEPS.md` deliberately runs O-0 before O-1/O-2 so the
  checkpoint-selection fix gets a clean before/after comparison. That ordering stands; the
  consequence of this review is that O-0's LOSO numbers will still use test-subject
  normalisation statistics and must be labelled as such, or O-1 must land before any of them
  is reported as inductive held-out accuracy.
- **O-2** (early stopping) has two verified reference points — PAP-0011 §5.2 (validation
  peaks at epoch 2–3 on SEED) and PAP-0043 §5 (select on loss, not accuracy) — and one caution:
  enabling the existing commented-out rule would adopt the worse signal.
- **O-5** (domain adaptation) can no longer take the 90–93% SEED figure as an inductive target.
- **O-3** (the crossed experiment) gains an architecture factor (§6).
- **INQ-001 is at phase 8.** RQ-001 and RQ-003 are killed; RQ-002, RQ-004 and RQ-005 are alive and
  falsifiable (`logs/rqs.json`). The literature can no longer move them; only the experiment can.
- **O-1** (training-only normalisation) now has a published counterweight: per-subject normalisation
  is a known gain (revelation 9). The fix is still right for LOSO held-out accuracy, but expect the
  number to drop, and report RQ-005's causal arm next to it.

## 8. Confidence statement

The central claim — that published SEED cross-subject numbers cannot currently separate
architecture from validation protocol — would be wrong if the architecture papers' unstated
selection procedures were in fact independent of the test subject and their transductive
components contributed little. Checking that needs either the authors' code (none of RGNN,
BiHDM, DGCNN or CLISA links one in the text read) or a re-run. The claim that split rule
*outweighs* architecture on SEED is **not** established, and phase 7 added evidence against it
for clean rules. Its supporting evidence is outside the affect domain (PAP-0017) or
single-architecture (PAP-0011). The one SEED-family cross (PAP-0060) favours architecture, but
rests on one split with no spread for the alternative rules (its SEED-IV split uses one session per
person, so a person does not straddle train and test). The reading of CTR-009 — large effects only when a rule touches the
test subject — is INFERRED from three papers on three protocols. It would be wrong if a LOSO
study found clean-rule effects as large as architecture ranges. All three surviving RQs passed a
kill check at title/abstract level only; a body-text search (S2 `search_snippets`, unavailable
without an API key) could find prior answers. The experiment that would test them — this repo's
pipeline under crossed architecture × normalisation × checkpoint rule — has not been run.
