> **SUPERSEDED 2026-09-15** by `INQ-001_review-and-takeaways_2026-09-15.md` (phase 7, `ADR-011`).

# INQ-001 — review and takeaways

| | |
|---|---|
| **Inquiry** | `INQ-001` — does inner-validation split choice account for more cross-subject SEED-family variance than architecture choice does? |
| **Written at** | Phase 6 (Extract), 2026-09-14, after Extract run 1 (`ADR-010`). Supersedes `INQ-001_review-and-takeaways_2026-09-12.md`. |
| **Evidence base** | 15 of 15 T1 papers read from full text (75 verified quotes with section ids); T2 at abstract level only. Gate 5 reached by recorded override (`ADR-009`). |
| **Source of truth** | `board.json`. Where this file disagrees with it, this file is stale. |

---

## 1. The answer in three sentences

**Not yet, and no published source answers it for SEED:** the only study that crosses
validation protocol with architecture (PAP-0017) is on clinical and BCI EEG, where changing
LOSO to nested LOSO reversed which architecture won. On SEED, the only controlled
measurement shows test-set checkpoint selection is worth about 10 points for a single
architecture (PAP-0011), which is the same order as the architecture gaps SEED leaderboards
report — but those leaderboards cannot be used to settle it, because every architecture
paper read either states no selection rule or trains on the test subject's unlabelled data.
The benchmark table built in this run makes that concrete: of 138 pairs of SEED
cross-subject measurements from different papers, **none** is comparable on the text, so the
question is open, well-posed, and cheap to test only on this repo's own pipeline.

## 2. Reading map

The located reading map (three tables, every row a paper + section) is in the report,
`reports/inner-validation-split-vs-architecture_2026-09-14.md` §5. The shortest useful path:

| To… | Read | Section |
|---|---|---|
| get the vocabulary | PAP-0014 Kapoor & Narayanan | taxonomy, [L1] and [L1.2] |
| see the conclusion's best evidence | PAP-0017 Del Pup et al. | §3.3, Table 4 |
| see the SEED-specific effect size | PAP-0011 Suo & Li | §5.1 and Limitations |
| see the gap in this repo's own lineage | PAP-0009 DGCNN | §4.2.2 and Algorithm 1 (§3.2) |
| implement the comparator | PAP-0017 | §2.3, Fig. 1 (nested LOSO) |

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

## 4. What the literature did not consider

| Omission | Evidence | Gap type | Cost |
|---|---|---|---|
| How the LOSO checkpoint and hyperparameters were chosen, in architecture papers | zero-hit `arxiv.search_paper_text`: RGNN "hyperparameter" 0 / "model selection" 0; BiHDM "hyperparameter" 0 / "epoch" 0; DGCNN full text, terms absent; CLISA validation set undefined | methodological-artifact | 1–6-point architecture deltas in SEED tables cannot be attributed to architecture |
| Model selection as a coded dimension in the evaluation review | PAP-0010 `search_paper_text("model selection")` = 0 | neglect | the field's own audit undercounts the problem |
| A named leakage subtype for selection on the test fold | PAP-0014 full taxonomy read, no such subtype | confusion | this repo's historical defect has no citable name |
| Transductive vs inductive LOSO as different protocols | RGNN §IV-B, BiHDM §III-B, PAP-0008 §IV.B | confusion | mixed leaderboards overstate the inductive state of the art |
| Split rule × architecture on an affect dataset | PAP-0011 Limitations (RD-0011-04); PAP-0017 non-affect | application | INQ-001 has no direct source |

## 5. The setbacks

- **Gate 5 was overridden.** Three Elsevier T2 papers (PAP-0246, PAP-0255, PAP-0272) have no
  open-access copy; they are abstract-less and unread. Cost: low for the conclusion — they
  are architecture papers, not protocol studies — but the T2 layer is incomplete forever.
- **arXiv rate-limited and timed out** through most of Read run 1; seven T1 papers had to be
  fetched by hand, and six of 37 transcribed quotes drifted from the printed text before
  machine-checking caught them (`ADR-007` D3). Cost: a real fabrication risk, contained.
- **No S2 API key**, so the C36 body-text novelty check has never run. Cost: this is the
  live threat to RQ-001's kill criterion (a); PAP-0084 (abstract-level, 101 DEAP papers) may
  already partly answer it.
- **PAP-0043** was read in full this run and complicates its own abstract (revelation 6):
  it can justify *which* signal to select on, not a claimed accuracy gain.
- **Gate 3's seeds predicate reads a stale list** — a silent pass left unfixed.

## 6. What I take away

**Changes to this repo's code**

| file:line (HEAD) | What changes | Verify after |
|---|---|---|
| `src/eeg_gnn/data/seed.py:152-154` via `src/eeg_gnn/train.py:331` | normalisation statistics must not come from the held-out LOSO subject (or the transductive rule must be declared) | LOSO accuracy with training-only statistics, same seeds |
| `src/eeg_gnn/training/engine.py:364` | the checkpoint is kept on best validation **accuracy**; switch the selection signal to validation loss (PAP-0043 §5, Table 2 — tabular data, INFERRED transfer) | selected epoch and LOSO accuracy per fold, accuracy- vs loss-selected |
| `src/eeg_gnn/training/engine.py:378-391` | do **not** simply uncomment the patience rule: as written it would be accuracy-based early stopping, PAP-0043's worst setting; PAP-0011 §5.2 shows subject-disjoint validation peaks at epoch 2–3 on SEED | selected-epoch distribution per fold |
| `src/eeg_gnn/train.py:131-139` | add a nested-LOSO option (PAP-0017 §2.3) as the comparator for the current 2-subject inner split | per-fold accuracy, current vs nested |

**Changes to how this repo reports numbers**

| Number | Now | Must say |
|---|---|---|
| README LOSO accuracies (82.3 / 77.5 / 76.9) | pre-fix test-set selection, plus test-subject normalisation | not reportable as inductive held-out accuracy; after O-0 they remain transductive-normalised until O-1 lands, and must say so |
| "~82% vs 90–93% SOTA" gap | compares against transductive rows | compare only to inductive rows with a stated selection rule |
| "fixed 100 epochs" in `CLAUDE.md` / `PROJECT-STATE.md` | `src/eeg_gnn/config.py:67` defaults to 60 at HEAD | the epoch count actually used by each reported run |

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

## 8. Confidence statement

The central claim — that published SEED cross-subject numbers cannot currently separate
architecture from validation protocol — would be wrong if the architecture papers' unstated
selection procedures were in fact independent of the test subject and their transductive
components contributed little. Checking that needs either the authors' code (none of RGNN,
BiHDM, DGCNN or CLISA links one in the text read) or a re-run. The claim that split rule
*outweighs* architecture on SEED is **not** established: its best evidence is outside the
affect domain (PAP-0017) or single-architecture (PAP-0011), and the one experiment that
would test it — this repo's own pipeline under crossed inner-split and normalisation rules —
has not been run.
