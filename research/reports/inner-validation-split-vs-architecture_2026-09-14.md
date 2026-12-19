> **SUPERSEDED 2026-09-15** by `inner-validation-split-vs-architecture_2026-09-15.md` (phase 7, `ADR-011`).

# Does inner-validation split choice account for more cross-subject SEED-family variance than architecture choice does?

| | |
|---|---|
| **Inquiry** | `INQ-001` |
| **Project** | GCN-CNN-for-EEG (MSc thesis) |
| **Report date** | 2026-09-14 — supersedes `inner-validation-split-vs-architecture_2026-09-12.md` |
| **Runs covered** | Run 1 (2026-09-10) · Runs 2 / 2b (Harvest + Expand) · Runs 2c / 2d (Triage + correction) · Read run 1 (`ADR-006`) · Read continuation (`ADR-007`) · T2 continuation (`ADR-008`) · Gate 5 override (`ADR-009`) · **Extract run 1 (`ADR-010`, this report)** |
| **Phase** | 6 — Extract |
| **Gates** | 1 PASS · 2 PASS · 3 PASS (incl. canon accounted for; seeds predicate reads a stale list, §11) · 4 PASS (1 recorded identifier override) · **5 BEHIND — overridden** (3 permanently closed-access T2 cards, `ADR-009`) · 6 PASS on 39 real rows (repro predicate is a thin pass, §11) |
| **Honest status** | 15 of 15 T1 papers read from full text with 75 verified quotes. The benchmark table is built from those quotes and is the first real Extract work; **no number in it is directly comparable to any number from another paper** (§4.6). The inquiry's question is still not answered by any single source. |

This file is the human-readable entry point. The machine-readable source of truth is
`board.json` plus the ledgers below; where this file and `board.json` disagree,
**`board.json` wins** and this file is stale.

---

## 1. Header

See the table above. Phase 6 was reached through a **recorded Gate 5 override**, not a
genuine pass (`ADR-009` D3): three Elsevier T2 papers (PAP-0246, PAP-0255, PAP-0272) have no
open-access copy anywhere and stay thin. `build_board.py` renders this as permanent debt:
`GATE 5 BEHIND: T2 minimally covered (3 thin)`.

## 2. Where everything is

```
research/
├── reports/                          <- THIS FILE (2026-09-14). The 2026-09-12 file is superseded.
├── reviews/INQ-001_review-and-takeaways_2026-09-14.md   the review (understanding + actions)
├── PROJECT-STATE.md                  project memory + objectives ladder
├── NEXT-STEPS.md                     living checklist of open issues
├── board.json / board.html           machine state; `python research/build_board.py` recomputes gates
├── papers/PAP-*.json                 424 cards: 421 included (T1 15 · T2 90 · T3 316), 1 carried, 2 recorded exclusions
├── sources/manual-fetch/             29 hand-fetched PDFs named by PAP id — GITIGNORED (publisher copyright)
├── probes/
│   ├── triage_*.py                   the phase-4 screen. DO NOT re-run triage_cards.py (ADR-006)
│   ├── read_apply.py                 merges a logs/read/<id>.json record into its card
│   ├── read_t2_minimal.py            T2 abstract-level coverage (verbatim sentences)
│   └── extract_benchmarks.py         builds logs/benchmarks.json from recorded measurements (this run)
└── logs/
    ├── benchmarks.json               the Extract table (§4.6)
    ├── contradictions.md             CTR-001 .. CTR-008 (+ CTR-006 update)
    ├── read/<PAP-id>.json            one read record per paper read or blocked (ADR-006)
    ├── rqs.json                      RQ-001
    ├── prisma.md                     per-run PRISMA ledger
    ├── triage/                       the screen, row by row (population, enriched, screen, overrides,
    │                                 tier-pins, canon-review, regression-set)
    ├── decisions/ADR-001 .. ADR-010  every scoping choice and gate override
    └── harvest/merged-2026-09-12.json the 418 harvested candidate rows — NOT paper cards until
                                      Triage writes them (it has, for the 421 included)
```

Outside `research/`: `.semantic_scholar_mcp/` holds the S2 server's PDF/markdown cache and
auto-written "memories" (gitignored since `ADR-007`); `~/.arxiv-mcp-server/papers/` holds
the arXiv server's cached papers.

## 3. What the run established — VERIFIED counts

| Stage | Result |
|---|---|
| Harvest | 615 raw rows → 418 unique titles (S2 269 · arXiv 139 · Consensus 72); 24 surveys |
| Title Bridge | 35 of 36 Consensus rows resolved at overlap 1.0 |
| Expand | 81 seeds; reference-side new-rate `0.435 → 0.231 → 0.174 → 0.074 → 0.014`; canon 122 papers cited by ≥3 seeds |
| Triage | 532 screened · 421 included · 111 excluded, each coded; canon 73 in / 49 hand-reviewed out / 0 rule-only |
| Read — T1 | **15 / 15 verified from full text, 75 quotes with section ids.** 8 via arXiv / S2 full text (`ADR-006`, 39 quotes incl. T3 PAP-0380, machine-matched 39/39); 7 via hand-fetched PDFs (`ADR-007`, 37 quotes: 31 auto-matched, 6 corrected after diagnosis) |
| Read — T2 | 88 of 91 covered at abstract level (verbatim sentences, REPORTED); 3 permanently thin |
| Tier changes | BiHDM promoted T2→T1, BiDANN demoted T1→T2 (`ADR-006` D3) |
| Extract | see §4.6 |

## 4. Findings — tiered

### 4.1 Validation protocol can reverse an architecture ranking — VERIFIED, non-affect domain

PAP-0017 (clinical and BCI EEG, 4 ConvNets × 5 CV schemes): moving from LOSO to nested LOSO
lowers every model's median balanced accuracy, and the best model flips from DeepConvNet to
ShallowConvNet on the two clinical tasks. *§3.3 (arXiv outline 7), Table 4; quote RD-0017-01.*
Transfer to SEED-family DE-feature models is **INFERRED**.

### 4.2 On SEED, test-set checkpoint selection is worth ~10 points for one architecture — VERIFIED

PAP-0011: 0.8892 (checkpoint chosen by repeated test-set evaluation) vs 0.7855 (terminal
epoch 80), same 30 DGCNN subject-session trajectories, paired difference 0.1036, 28/30
positive. *§5.1; RD-0011-01.* Measured under a **subject-dependent** protocol, one
architecture; the authors say a multi-architecture study is still needed (*Limitations;
RD-0011-04*). Under strict subject-disjoint training, mean validation accuracy peaks at epoch 2
(SEED) and epoch 3 (SEED-IV), then ends lower (*§5.2; RD-0011-06*).

### 4.3 The architecture papers do not tie LOSO results to an independent selection split — VERIFIED, n = 4 of 4

| Paper | Model-selection rule under LOSO | Test-subject data used in training? |
|---|---|---|
| PAP-0001 RGNN | not stated — 0 hits "hyperparameter", "model selection" | **yes** — NodeDAT uses "unlabelled target/testing data" (§IV-B, this run) |
| PAP-0310 BiHDM | not stated — 0 hits "hyperparameter", "epoch" | **yes** — discriminator uses unlabelled testing data (§III-B) |
| PAP-0005 CLISA | early stopping on "validation accuracy", validation set never defined apart from the held-out fold | partly — adaptive online normalisation from the test subject's incoming data (§4.4) |
| PAP-0009 DGCNN | not stated — "hyperparameter", "model selection", "early stopping" absent; stop rule "predefined algorithm convergence condition" (Alg. 1) | not stated |

Two domain-adaptation anchors **do** disclose a rule (PAP-0016: leave-one-out CV on
calibration data only, §IV.D.1; PAP-0008: early stopping on training loss, §IV), which shows
disclosure is possible in this literature (`ADR-007` D5).

### 4.4 The field's own evaluation review does not code model selection — VERIFIED

PAP-0010: 216 papers reviewed; split type indeterminate in 19.1% (*§III-C; RD-0010-01*);
`search_paper_text("model selection")` = 0 hits.

### 4.5 Adjacent-domain magnitudes — VERIFIED

Segment-level holdout: >99% vs 53.0% (chance-including CI) for an Alzheimer's CNN (PAP-0006
§3.1). Feature-selection leakage: ~10 points on clinical EEG (PAP-0013, Table 2). Leakage
most unpredictable in small samples (PAP-0007). Validation strategy explains 59.8% of
leakage variance in neonatal seizure detection, leakage 20.2% of reported performance
(PAP-0012, Abstract). Complex-ML advantage over LR collapses once leakage is fixed
(PAP-0014, Finding 1).

### 4.5a REPORTED (abstract-level only, not citable)

CTR-007: PAP-0084 (flaw injection inflates DEAP accuracy by up to 46%; 87% of 101 papers
contain a flaw), PAP-0241 (best-case 1.0 vs average 0.51 in one abstract), PAP-0227
(shortcut learning as a third mechanism). PAP-0043 is now read in full: its abstract's
"accuracy-based early stopping performs worst" rests on acceptance rates against the
test-optimal checkpoint, not on a reported accuracy gap (CTR-008; card `PAP-0043`).

### 4.6 Extract — the benchmark table (`logs/benchmarks.json`, `ADR-010`)

**Method.** 18 SEED measurements from the 8 T1 papers that report SEED results, each carrying
14 comparability traps: the nine named in `CLAUDE.md` (dependence, split, sessions, window,
LDS, bands, normalisation, metric, spread + n) plus dataset, classes, input, **selection
regime** and **target access**. Every attribute was checked in the paper's own text on this
machine; anything the text does not state is `UNSTATED`, never inferred. Built by
`probes/extract_benchmarks.py`; the rule is in its docstring and in `ADR-010` D2.

**The measurements (VERIFIED values)**

| Paper | Protocol | Value | Selection regime | Target access |
|---|---|---|---|---|
| PAP-0001 RGNN | LOSO 14/1, 1 session | 85.30 ± 6.72 | unstated | transductive (NodeDAT) |
| PAP-0001 RGNN | trials 9/6, 2 sessions | 94.24 ± 5.95 | unstated | unstated |
| PAP-0009 DGCNN | LOSO 14/1 | 79.95 ± 9.02 | unstated | unstated |
| PAP-0009 DGCNN | trials 9/6, 2 sessions | 90.40 ± 8.49 | unstated | unstated |
| PAP-0310 BiHDM | LOSO 14/1 | 85.40 ± 7.53 | unstated | transductive |
| PAP-0310 BiHDM | trials 9/6 | 93.12 ± 6.06 | unstated | transductive |
| PAP-0310 BiHDM | trials 9/6, discriminator removed | 91.07 | unstated | inductive |
| PAP-0005 CLISA | LOSO 14/1 | 86.4 ± 6.4 | early stop on undefined "validation accuracy" | test-subject statistics |
| PAP-0008 latent-rep DA | Many-to-One, 1 session | 88.28 ± 11.44 | early stop on training loss | transductive |
| PAP-0016 multisource | 3 labelled target trials / 12 test | 87.22 (Table II; §V text gives 88.92) | LOO-CV on calibration only | labelled calibration |
| PAP-0016 multisource | same, semi-supervised | 91.31 | same | + unlabelled test features |
| PAP-0011 | 5-fold 9/3/3 subjects, session 1 | 0.5348, 95% BCa [0.4667, 0.5985] | validation-selected (3 subjects) | inductive |
| PAP-0011 | trial-disjoint, sessions 1–2 | 0.8892 (window acc.) | test-set repeated evaluation | test labels |
| PAP-0011 | same trajectories | 0.7855 | terminal epoch 80 | none |
| PAP-0010 EEGain | LOSO, raw 4 s @128 Hz | DeepConvNet 0.55 · ShallowConvNet 0.49 · TSception 0.48 · EEGNet 0.46 (± statistic unstated) | best validation accuracy, 20% subject split | unstated |

**What the 39 rows show**

- **0 of 28 cross-paper headline pairs are comparable.** 26 differ on at least one trap
  both papers state: input features (22 pairs), bands (13), split (13), target access (12),
  selection (10). The closest pairs, RGNN–BiHDM (85.30 vs 85.40) and PAP-0008–DGCNN, differ on
  no stated trap. They fail only because sessions, window, LDS, normalisation and selection are
  stated by neither paper.
- **Normalisation scope is unstated in all 28 pairs; session handling in 25.** These are two
  of the comparability traps `CLAUDE.md` names, and the literature almost never reports them.
- **5 rows are comparable, all within one paper:**
  - PAP-0011's selection contrast, BR-005: +0.1036.
  - EEGain's three architecture contrasts, BR-006..008: 0.06–0.09.
  - PAP-0016's target-access contrast, BR-009: +4.09.
- **BR-003:** BiHDM's own ablation shows its test-subject discriminator is worth 2.05 points
  (93.12 → 91.07). It is flagged not comparable only because no spread is reported for 91.07.
- **BR-039 is INQ-001's question in one row, and it is `comparable: false`.** On SEED, a
  selection effect of +10.4 points (one architecture, subject-dependent) and an architecture
  spread of 9 points (four ConvNets, LOSO on raw windows) are the same order of magnitude.
  That is INFERRED to be consistent with RQ-001's prediction. But the two come from different
  papers under six different traps, so they cannot be set against each other.

**Tier note.** Every value is VERIFIED against source. The RGNN (Tables I–II), BiHDM (Table I)
and EEGain (Table IV) values were read from the cached paper text in this run; the others come
from quotes already on the cards.

## 5. Reading map

**A — to understand the topic** (a reading path, in order)

| # | Paper | Section | Why this section | Tier |
|---|---|---|---|---|
| 1 | PAP-0014 Kapoor & Narayanan | *Toward a solution: A taxonomy of data leakage* — [L1], [L1.2] | the vocabulary of leakage types | VERIFIED |
| 2 | PAP-0006 Brookshire et al. | §1 Introduction | why segmenting a recording leaks subject identity | VERIFIED |
| 3 | PAP-0017 Del Pup et al. | §1 Introduction; §2.3 + Fig. 1 | the CV families and the nested-vs-non-nested leak | VERIFIED |
| 4 | PAP-0010 EEGain review | §II-C Data Splitting | subject-dependent vs independent splits in EEG emotion work | VERIFIED |
| 5 | PAP-0011 Suo & Li | §1 Introduction | target quantity vs development procedure vs reporting rule | VERIFIED |

**B — to understand the conclusion**

| # | Paper | Section | The load it bears | Quote anchor |
|---|---|---|---|---|
| 1 | PAP-0017 | §3.3, Table 4 | the only verified case of a protocol change reversing an architecture ranking; if wrong, the "split ≥ architecture" premise loses its best evidence | RD-0017-01 |
| 2 | PAP-0011 | §5.1; Limitations | the only SEED measurement of a selection effect; bounds its size at ~10 points for one model | RD-0011-01, RD-0011-04 |
| 3 | PAP-0009 DGCNN | §4.2.2; §3.2 Algorithm 1 | lineage root of this repo; its LOSO number is unanchored to any selection rule | RD-0009-02, RD-0009-03 |
| 4 | PAP-0010 | §III-C; §V-D | the field-level reporting gap and a same-protocol architecture spread on SEED | RD-0010-01, CTR-006 |
| 5 | PAP-0001 RGNN / PAP-0310 BiHDM | §V-B / §III-B.2 | SOTA LOSO tables that are transductive and silent on selection | CLM-01, RD-0310-01/02 |

**C — to implement something from it**

| # | Paper | Section | What you get | Already in this repo? |
|---|---|---|---|---|
| 1 | PAP-0017 | §2.3, Fig. 1 | nested LOSO (N-LOSO) construction | **not implemented** — repo uses one non-nested inner split of 2 training subjects (`src/eeg_gnn/train.py:131-139` at HEAD) |
| 2 | PAP-0011 | §6.4, Table 6 | minimum reporting checklist | not implemented |
| 3 | PAP-0010 | §V-B Implementation Details | LOSO with a subject-wise 80/20 inner split and best-validation checkpoint, six datasets; code github.com/EmotionLab/EEGain | **partially** — same shape as the repo's inner split + checkpoint on validation (`train.py:131-139`, `training/engine.py`) |
| 4 | PAP-0016 | §IV.D.1 | hyperparameter search restricted to calibration data | not applicable (repo has no calibration stage) |
| 5 | PAP-0005 | §4.4 | stratified and adaptive normalisation | **different** — repo z-scores per (subject, session) over all samples (`src/eeg_gnn/data/seed.py:152-154`) |

## 6. Research questions

**RQ-001 — alive, narrowed.** Claim, prediction and kill criterion in `logs/rqs.json`.

- **Gap type:** application (a methodological effect measured elsewhere, not in SEED-family affect decoding), with a methodological-artifact component (§4.3).
- **Kill criterion (b)** — ≥3 papers run an inner-split ablation under LOSO on a criteria dataset. **Not met by the 15 T1 papers read.** PAP-0011 is the only SEED paper measuring a selection effect, and it uses one architecture and a subject-dependent contrast. PAP-0017 runs the ablation, but not on an affect dataset.
- **Kill criterion (a)** — a published survey already tabulates inner-split reporting in EEG affect. **Not met:** PAP-0010 codes split type, not model selection (0-hit search).
- **Novelty check: still INCOMPLETE.** `s2.search_snippets` (C36 body-text check) has no API key. PAP-0084 (REPORTED) is an unread threat to criterion (a).

## 7. Contradictions

| Id | One line | Verdict |
|---|---|---|
| CTR-001 | RGNN's LOSO and trial-split numbers are different quantities | CONFOUND |
| CTR-002 | the best model depends on the frequency band | GENUINE CONFLICT |
| CTR-003 | DEAP "LOSO" spans ~57–99% (abstract-level) | UNRESOLVED, provisional |
| CTR-004 | PAP-0380: 91.07 / 79.28 / 60.93 on SEED under three schemes | CONFOUND |
| CTR-005 | LOSO vs nested LOSO reverses the architecture ranking | GENUINE CONFLICT, resolved by protocol |
| CTR-006 (+update) | "SEED LOSO" hides different selection regimes; 4 of 4 architecture anchors silent, 2 DA anchors disclose | CONFOUND |
| CTR-007 | three T2 abstracts quantify the mechanism (up to 46 points) | UNRESOLVED, provisional |

| CTR-008 | 0 of 28 SEED cross-paper pairs comparable; RGNN transductive; PAP-0043's abstract outruns its body | CONFOUND |

## 8. Decisions on record

- **ADR-001** Run 1 advanced past a failing Gate 2 as a scale demonstration.
- **ADR-002** Full sweep blocked by TLS interception; METHOD track added.
- **ADR-003** Saturation judged on the reference side; REST bookkeeping labelled VERIFIED-via-API; S2 coverage bias recorded.
- **ADR-004** Triage: not-retrieved ≠ rejected; dataset excluded only on positive evidence; T1 by question arms.
- **ADR-005** Triage correction: PROTOCOL on positive evidence; canon hand review + regression set + Gate 3 canon predicate; **Gate 4 identifier override** for 3 DOI-less venues.
- **ADR-006** Read run 1: full text only for T1; blocked cards left empty; BiHDM↔BiDANN swap (judgement); T2 from verbatim abstract sentences; quotes machine-checked.
- **ADR-007** The 7 blocked T1 PDFs fetched by hand and read; 6 transcription drifts corrected; DGCNN a fourth zero-hit instance; two DA anchors disclose.
- **ADR-008** 19 T2 cards covered from hand-fetched PDFs (abstract only); CTR-007 added; 3 Elsevier papers confirmed closed-access via Unpaywall.
- **ADR-009** Final 3 arXiv T2 cards covered; **Gate 5 overridden** on the 3 Elsevier papers at the user's direction, rendered as permanent debt; phase 6; PAP-0043 flagged for T1 promotion.
- **ADR-010** Extract run 1: benchmark table from 18 measurements × 14 traps under one stated rule; silence recorded as UNSTATED, never as a value; RGNN found transductive; PAP-0043 read in full and left at T2 (promotion is the user's call); repo code findings recorded, no code changed.

## 9. What the literature did not consider

| Omission | How established | Gap type | Why missed | What it costs |
|---|---|---|---|---|
| Architecture papers on SEED do not state how the LOSO checkpoint/hyperparameters were chosen | Zero-hit `arxiv.search_paper_text`: RGNN "hyperparameter" 0, "model selection" 0; BiHDM "hyperparameter" 0, "epoch" 0; DGCNN full-text read, terms absent; CLISA validation set undefined (grep over S2 full text) | methodological-artifact | the SOTA-table convention reports the outer protocol only; the inner rule is treated as implementation detail | every cross-paper SEED LOSO comparison mixes unknown selection regimes, so architecture deltas of 1–6 points in those tables cannot be attributed to architecture |
| The evaluation-protocol review does not code model selection | `arxiv.search_paper_text("model selection")` on PAP-0010 = 0 | neglect | reviews inherit the same outer-split framing | the reported 19.1% "indeterminate split" undercounts what is unreported |
| The most-cited leakage taxonomy has no named "selection on the test fold" subtype | PAP-0014 full taxonomy and Fig. 1 read (`ADR-007`); none of 8 subtypes names it | confusion | L1 subsumes it generically | this repo's own historical defect sits in an unnamed category |
| Transductive test-subject access is reported as ordinary LOSO | RGNN §IV-B "unlabelled target/testing data"; BiHDM §III-B; PAP-0008 §IV.B "transductive machine learning design" | confusion | domain adaptation is framed as a method, not a protocol change | transductive and inductive LOSO rows share leaderboards (BiHDM Table III, RGNN Table II) |
| No SEED study crosses split rule × architecture | PAP-0011 Limitations (quoted); PAP-0017 is non-affect | application | single-architecture method papers dominate | INQ-001's comparison has no direct source |

## 10. Implementation consequences for this repo

**Code**

| Target (HEAD) | Change | Verify after |
|---|---|---|
| `src/eeg_gnn/data/seed.py:152-154`, called unconditionally at `src/eeg_gnn/train.py:331` before the mode branch (`:337`) | Per-(subject, session) z-scoring uses each held-out LOSO subject's own full-session statistics — unlabelled test-subject information, the "transductive covariate-normalization rule" PAP-0011 names. Make normalisation statistics come from training subjects only, or record the transductive rule explicitly | LOSO accuracy with and without test-subject statistics, same seeds |
| `src/eeg_gnn/training/engine.py:364` | checkpoint kept on best **validation accuracy**, post-hoc. PAP-0043 §5/Table 2 (tabular MLPs, not EEG): accuracy is the weakest selection signal (2.56% vs 5.56–6.84% acceptance under cross-entropy training) | select on validation loss; compare selected epochs and LOSO accuracy |
| `src/eeg_gnn/training/engine.py:378-391` | early stopping commented out. Uncommenting it as written would give accuracy-based early stopping, PAP-0043's worst setting (0.43%); PAP-0011 §5.2 shows subject-disjoint SEED validation peaks at epoch 2–3 | the validation-selected epoch distribution across folds |
| `src/eeg_gnn/train.py:131-139` | one non-nested inner split of `val_subjects=2` random training subjects; PAP-0017 §3.3 shows non-nested selection inflates LOSO | compare against N-LOSO on one model |

**Reporting**

| Number | What is wrong now | What it must say |
|---|---|---|
| README LOSO accuracies (GCN_DE 82.3, Adaptive_DGCNN 77.5, GraphSAGE 76.9) | pre-`cb6f055` test-set selection (already marked); **and** test-subject normalisation statistics, not previously flagged | offline, transductive-normalisation, pending re-measurement |
| Any comparison of this repo's LOSO to "SOTA SEED 90–93%" | the SOTA rows are transductive (RGNN, BiHDM, PAP-0008) and silent on selection | not a like-for-like gap (§4.6) |

**Research design**

| Inquiry | Assumption it can no longer make | Instead |
|---|---|---|
| INQ-001 | that published SEED LOSO numbers can be pooled as one quantity | stratify by selection regime and target access (§4.6) |
| O-5 (domain adaptation) | that the 90–93% SOTA gap is achievable inductively | compare only against inductive rows |

Note: `CLAUDE.md` and `PROJECT-STATE.md` state "every run is a fixed 100 epochs"; `src/eeg_gnn/config.py:67` defaults `epochs` to **60** at HEAD. Not resolved here.

## 11. What is NOT done

- **Gate 5 is overridden, not passed.** 3 T2 cards thin forever unless institutional access appears.
- **The benchmark table covers the 8 T1 papers with SEED numbers only.** SEED-IV, DREAMER and T2/T3 SEED papers are not tabulated; T3 PAP-0380 (91.07 / 79.28 / 60.93, CTR-004) is not in the pair matrix.
- **One headline measurement per paper enters the cross-paper pairs**; a different choice of representative row changes individual reasons but not the result: across **all 138 cross-paper measurement pairs** the same rule finds 0 comparable (checked in this run).
- **PAP-0016's MS-S-STM value is ambiguous** (87.22 in Table II per the card, 88.92 in §V); the configuration behind 88.92 is not attributed.
- **Gate 6's "T1 repro ledger filled" is a thin pass**: 10 of 15 `code_url` values are "none found" or "not located".
- **PAP-0043 is read in full but not promoted**; **PAP-0312, PAP-0313, PAP-0084** remain abstract-only — REPORTED.
- **The C36 novelty kill-check has never run over body text** (no S2 API key).
- **Gate 3's "3–8 seeds" predicate reads a stale 3-entry list** (81 seeds were used).
- **98 `protocol_unverified` / 149 `dataset_unverified` flags remain on unread T2/T3 cards.**
- **The reference pool (1,554) and citation backlog (~13,600) are unscreened** by design.
- **`research/` is untracked in git**; `.semantic_scholar_mcp/` and `sources/manual-fetch/` are gitignored.
- **Uncommitted working-tree changes** exist in `src/eeg_gnn/config.py`, `src/eeg_gnn/train.py`, `run_config.json`; line numbers above are HEAD.
- **The normalisation-scope finding in §10 is from reading code, not from a run.**

## 12. Next step

Run one controlled experiment on this repo's own GCN_DE, LOSO, 3 seeds: inner-split rule
{none/terminal epoch, current 2-subject split, nested LOSO} × normalisation statistics
{per-subject incl. test, training-only}. It is the smallest experiment that answers RQ-001's
prediction on SEED directly, which no paper in the pool does.
