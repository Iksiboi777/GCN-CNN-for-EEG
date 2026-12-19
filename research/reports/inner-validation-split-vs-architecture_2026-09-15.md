# Does inner-validation split choice account for more cross-subject SEED-family variance than architecture choice does?

| | |
|---|---|
| **Inquiry** | `INQ-001` |
| **Project** | GCN-CNN-for-EEG (MSc thesis) |
| **Report date** | 2026-09-15 — supersedes `inner-validation-split-vs-architecture_2026-09-14.md` (and `_2026-09-12.md`) |
| **Runs covered** | Run 1 (2026-09-10) · Runs 2 / 2b (Harvest + Expand) · Runs 2c / 2d (Triage + correction) · Read run 1 (`ADR-006`) · Read continuation (`ADR-007`) · T2 continuation (`ADR-008`) · Gate 5 override (`ADR-009`) · Extract run 1 (`ADR-010`) · Synthesise run 1 (`ADR-011`) · **Interrogate run 1 (`ADR-012`, this report, same date)** |
| **Phase** | 8 — Interrogate → Ship (advanced 2026-09-15) |
| **Gates** | 1 PASS · 2 PASS · 3 PASS (incl. canon accounted for; seeds predicate reads a stale list, §11) · 4 PASS (1 recorded identifier override) · **5 BEHIND — overridden** (3 permanently closed-access T2 cards, `ADR-009`) · 6 PASS on 39 real rows (repro predicate is a thin pass, §11) · **7 PASS on 8 real clusters covering 106 of 106 T1+T2 papers** (the coded predicate only counts clusters, §11) · **8 PASS**: 3 alive RQs, all 5 RQs novelty-checked at title/abstract level (body-text search unavailable, §6), bibliography regenerated (105 entries) |
| **Honest status** | 15 of 15 T1 papers read from full text with 75 verified quotes. The benchmark table is built from those quotes and is the first real Extract work; **no number in it is directly comparable to any number from another paper** (§4.6). The inquiry's question is still not answered by any single source. **New at phase 7:** LibEER (PAP-0060) crosses three clean checkpoint rules with five architectures on SEED-IV cross-subject, and there architecture range is about four times the mean selection-rule effect (§4.8) — the first SEED-family evidence against RQ-001's prediction, from one split, not LOSO. **Phase 8:** CTR-007 firmed to CONFOUND by reading its three papers (§4.9); three research questions survive a kill check and each is an experiment on this repo (§6, §12). |

**Addendum 2026-09-20 (§13):** the code changes §10 and §12 asked for are built, the RQ grid has not run, and two finished LOSO runs give an exploratory look at RQ-002. No literature finding in §3-§9 changed.

This file is the human-readable entry point. The machine-readable source of truth is
`board.json` plus the ledgers below; where this file and `board.json` disagree,
**`board.json` wins** and this file is stale.

---

## 1. Header

See the table above. Phase 6 was reached through a **recorded Gate 5 override**, not a
genuine pass (`ADR-009` D3): three Elsevier T2 papers (PAP-0246, PAP-0255, PAP-0272) have no
open-access copy anywhere and stay thin. `build_board.py` renders this as permanent debt:
`GATE 5 BEHIND: T2 minimally covered (3 thin)`. Phase 7 was reached through a passing Gate 6
(`ADR-011` D6); phase 8 was not entered because only one research question is alive.

## 2. Where everything is

```
research/
├── reports/                          <- THIS FILE (2026-09-15). The 2026-09-14 and 2026-09-12 files are superseded.
├── reviews/INQ-001_review-and-takeaways_2026-09-15.md   the review (understanding + actions)
├── PROJECT-STATE.md                  project memory + objectives ladder
├── NEXT-STEPS.md                     living checklist of open issues
├── board.json / board.html           machine state; `python research/build_board.py` recomputes gates;
│                                     `clusters` = the 8 phase-7 clusters (§4.7)
├── papers/PAP-*.json                 424 cards: 421 included (T1 15 · T2 90 · T3 316), 1 carried, 2 recorded exclusions
├── sources/manual-fetch/             29 hand-fetched PDFs named by PAP id — GITIGNORED (publisher copyright)
├── probes/
│   ├── triage_*.py                   the phase-4 screen. DO NOT re-run triage_cards.py (ADR-006)
│   ├── read_apply.py                 merges a logs/read/<id>.json record into its card
│   ├── read_t2_minimal.py            T2 abstract-level coverage (verbatim sentences)
│   ├── extract_benchmarks.py         builds logs/benchmarks.json from recorded measurements (ADR-010)
│   ├── synthesise_clusters.py        writes board.json clusters; refuses to write unless 106/106 assigned once (ADR-011)
│   ├── read_phase8_records.py        read records for PAP-0084/0227/0241/0060, every quote machine-matched (ADR-012)
│   ├── interrogate_rqs.py            writes logs/rqs.json; refuses an alive RQ with an empty field or >=3 answering papers (ADR-012)
│   └── export_bib.py                 bib/gcn-cnn-eeg.bib from resolved identifiers only (ADR-012)
└── logs/
    ├── benchmarks.json               the Extract table (§4.6)
    ├── contradictions.md             CTR-001 .. CTR-009 (+ CTR-006 update) + phase-7 verdict review table
    ├── read/<PAP-id>.json            one read record per paper read or blocked (ADR-006); PAP-0060 targeted (this run)
    ├── rqs.json                      RQ-001..RQ-005 (3 alive, 2 killed), each with its novelty check
    ├── prisma.md                     per-run PRISMA ledger
    ├── triage/                       the screen, row by row (population, enriched, screen, overrides,
    │                                 tier-pins, canon-review, regression-set)
    ├── decisions/ADR-001 .. ADR-011  every scoping choice and gate override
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
| Extract | 39 benchmark rows, 0 of 28 cross-paper SEED pairs comparable (§4.6) |
| Read — targeted (phase 7) | PAP-0060 LibEER: sections III-B, III-C, V-A, V-C; 8 quotes machine-matched 8/8; Table VIII column reading confirmed by the average row |
| Read — phase 8 | PAP-0227 full (6 quotes), PAP-0084 main text (10), PAP-0241 targeted (9), PAP-0060 +III-D/E, IV, Tables IV–VI (+9); 41 PDF-checked quotes matched (38 whitespace-normalised, 3 hyphen-insensitive) |
| Interrogate | 5 RQs recorded; RQ-001 and RQ-003 killed, RQ-002/004/005 alive; novelty checks title/abstract level; `bib/gcn-cnn-eeg.bib` 105 entries |
| Synthesise | 8 clusters; 106 of 106 T1+T2 papers assigned exactly once; basis 16 full text · 1 targeted · 85 abstract · 4 title only (§4.7); 9 contradictions verdict-reviewed, 2 carried provisional (§7) |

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

### 4.5a Formerly abstract-level — now read (phase 8)

CTR-007's three papers are read (§4.9). PAP-0043 was read in full at phase 6: its abstract's
"accuracy-based early stopping performs worst" rests on acceptance rates against the test-optimal
checkpoint, not on a reported accuracy gap (CTR-008).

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
  papers under six different traps, so they cannot be set against each other. A within-paper
  version exists on SEED-IV, for clean rules only (§4.8).

**Tier note.** Every value is VERIFIED against source. The RGNN (Tables I–II), BiHDM (Table I)
and EEGain (Table IV) values were read from the cached paper text in this run; the others come
from quotes already on the cards.

### 4.7 Synthesise — the clusters (`board.json` `clusters`, `ADR-011`)

One primary cluster per paper, by main contribution as its card states it; `basis` computed from
the card. **89 of 106 assignments rest on an abstract sentence or a title, so those placements
are INFERRED.**

| Id | Cluster | n | T1 | Read in full | What the cluster adds for INQ-001 |
|---|---|---|---|---|---|
| CL-01 | graph-topology architectures | 8 | 2 | 2 | This repo's lineage. Both reads (DGCNN, RGNN) are silent on selection; RGNN is transductive. LibEER reports no three-way split in any original setting of the 17 models it re-runs (RD-0060-03, secondary claim) |
| CL-02 | domain adaptation / transfer | 26 | 3 | 3 | All 3 reads use test-subject data. At abstract level 6 more name a target-data regime and 17 state none |
| CL-03 | domain generalisation / subject-invariant | 8 | 1 | 1 | CLISA has no adaptation module but uses test-subject statistics. PAP-0032 proposes per-participant normalisation as the method (REPORTED) |
| CL-04 | non-graph deep architectures | 16 | 0 | 0 | Highest numbers in the pool (97–99% "LOSO"), all abstract-level; unusable until read (CTR-003) |
| CL-05 | feature engineering / classical ML | 9 | 0 | 0 | Two abstracts disclose a selection procedure; nothing beyond §4.3's disclosure point |
| CL-06 | evaluation protocol / leakage | 23 | 8 | 9 | Best-read cluster. 3 of 23 are affect papers, and only PAP-0011 is read and on SEED. Its effect sizes all come from contrasts with test-subject access |
| CL-07 | benchmarks and libraries | 3 | 1 | 1 (+1 targeted) | The only affect sources holding protocol fixed across architectures; LibEER supplies §4.8 |
| CL-08 | surveys and reviews | 13 | 0 | 0 | Two abstracts conclude transfer/adaptation does best cross-subject (PAP-0085, PAP-0082); may inherit the target-access confound (CTR-009 note, provisional) |

Cluster definitions, secondary memberships, CL-02's target-access breakdown and CL-06's domain
breakdown are in `board.json`.

### 4.8 A selection-rule × architecture experiment on SEED-IV — VERIFIED values, one split, clean rules only

PAP-0060 (LibEER, arXiv 2410.09767), §V-C.3, Table VIII. SEED-IV cross-subject, subjects split
0.6/0.2/0.2 (RD-0060-01, §III-B.2), sessions treated as distinct subjects (RD-0060-02, §III-C).
The three rules (RD-0060-04): **Ours** = best validation epoch; **R1** = last epoch with the
validation set merged into training; **R2** = first epoch where validation loss improves by <1%
within 10 epochs. None of the three selects on the test set.

| Architecture | Ours | R1 | R2 | Range across rules |
|---|---|---|---|---|
| DBN | 36.82 | 29.08 | 30.68 | 7.74 |
| HSLT | 30.33 | 30.33 | 30.33 | 0.00 |
| CDCN | 31.03 | 29.35 | 32.94 | 3.59 |
| ACRNN | 31.97 | 32.86 | 30.33 | 2.53 |
| DGCNN | 42.54 | 42.08 | 42.93 | 0.85 |
| **Average** (paper's row) | 34.54 | 32.74 | 33.44 | 1.80 |
| **Range across architectures** | 12.21 | 13.00 | 12.60 | |

- **Architecture range is about 4× the mean per-architecture rule range** (12.21–13.00 vs 2.94).
  DGCNN ranks first under all three rules. Ranks 2–5 reorder: DBN is 2nd under Ours and 5th
  under R1. *(INFERRED arithmetic on VERIFIED values.)*
- **Caveats.**
  - One split, not LOSO.
  - No spread and no seed reported for this table; LibEER's own §V-C.4 finds seed alone moves
    CDCN by about 20% (RD-0060-07).
  - ~~The session-as-subject convention may put one person on both sides of the split.~~
    **Settled at phase 8:** SEED and SEED-IV cross-subject tasks use only the first session
    (RD-0060-10), so no person straddles; SEED-V uses all three sessions (RD-0060-11). The "no seed"
    caveat is also corrected: the benchmark seed is fixed at 2024 (RD-0060-13), and Table VI gives SDs
    for the "Ours" column.
  - HSLT's constant 30.33 accuracy and 11.64 F1 suggest a degenerate one-class solution;
    dropping it gives architecture ranges of 11.51 / 13.00 / 12.60.
  - Across all 17 deep models in Table VI (same clean rule) the architecture range is wider:
    28.24 points on SEED, 30.52 on SEED-IV (RD-0060-14/15; INFERRED arithmetic).
- **Why it matters (CTR-009).** PAP-0011's +10.4 points and PAP-0017's ranking reversal compare a
  leaky arm with a clean one. LibEER compares clean rules with each other. The evidence is
  consistent with: *large when a rule touches the test subject, modest between clean rules* —
  INFERRED from 3 papers on 3 different protocols.

### 4.9 Interrogate — CTR-007 read, and what the reads add (`ADR-012`) — VERIFIED

- **PAP-0084** (DEAP review of 101 papers + controlled experiments; main text in full).
  - **Setting:** all experiments are subject-dependent, kNN on PSD.
  - **Leak magnitudes:** segment-level k-fold vs leave-one-trial-out about 45 points (RD-0084-04);
    hyperparameters tuned on test data +21.9 points (RD-0084-03).
  - **Prevalence:** 88 of 101 papers carry at least one of four pitfalls (RD-0084-01).
  - **Hyperparameter-selection coding:** papers count as valid only "when a dedicated validation set
    was used for optimization" (RD-0084-09); 33 invalid, 13 undetermined (RD-0084-10).
  - **Abstract vs body:** the abstract's "up to 46%" matches no body figure.
- **PAP-0227** (full text).
  - **No emotion dataset** (RD-0227-02). Its abstract still places emotion recognition among the
    tasks "mainly affected by inter-subject variability" (RD-0227-01).
  - **Drop to a subject-level split:** multi-class-per-subject tasks lose 0.60–1.86 F1;
    single-class-per-subject tasks lose 30.66–49.77 F1, through a subject-identity shortcut
    (RD-0227-04/05).
- **PAP-0241** (targeted).
  - **"Best case" is the best test epoch or run** (RD-0241-01/02). The body names the 51.071% average
    as the realistic figure (RD-0241-03), so the original CTR-007 line about it is **FALSE** for the
    body.
  - **Normalisation:** z-scores each subject with its own statistics (RD-0241-08).
- **CTR-007 verdict: CONFOUND.** PAP-0084's and PAP-0227's contrasts differ in the shared unit:
  trial segments carrying one label vs samples with their own labels.
  - *INFERRED reconciliation:* SEED and DEAP label per trial, so under segment-level splits an emotion
    dataset behaves like PAP-0227's single-class-per-subject case, at the trial level.
- **LibEER, new and VERIFIED:** without a validation set, the library reports the best test-set result
  (RD-0060-12). Its Table IV reproductions list only train:test splits.
- **Gap from the RGNN ablation table (§VII-A, cached arXiv text, machine-matched).** Removing NodeDAT,
  the component that uses unlabelled test-subject data, costs −3.38 on SEED. That is more than any
  graph-structure ablation in the same table (largest −2.88). Evidence for RQ-004 inside one paper.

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
| 6 | PAP-0060 LibEER | §V-C.3, Table VIII | the only SEED-family selection-rule × architecture cross; the counter-evidence to RQ-001 for clean rules; its SEED/SEED-IV cross-subject split uses one session per person (III-D), so it does not straddle | RD-0060-04..06, RD-0060-10 |
| 7 | PAP-0001 RGNN | §VII-A, Table III | removing target-data access (NodeDAT) costs more than any graph-structure ablation — the in-paper instance behind RQ-004 | Table III row, `logs/rqs.json` RQ-004 |

**C — to implement something from it**

| # | Paper | Section | What you get | Already in this repo? |
|---|---|---|---|---|
| 1 | PAP-0017 | §2.3, Fig. 1 | nested LOSO (N-LOSO) construction | **not implemented** — repo uses one non-nested inner split of 2 training subjects (`src/eeg_gnn/train.py:131-139` at HEAD) |
| 2 | PAP-0011 | §6.4, Table 6 | minimum reporting checklist | not implemented |
| 3 | PAP-0010 | §V-B Implementation Details | LOSO with a subject-wise 80/20 inner split and best-validation checkpoint, six datasets; code github.com/EmotionLab/EEGain | **partially** — same shape as the repo's inner split + checkpoint on validation (`train.py:131-139`, `training/engine.py`) |
| 4 | PAP-0016 | §IV.D.1 | hyperparameter search restricted to calibration data | not applicable (repo has no calibration stage) |
| 5 | PAP-0005 | §4.4 | stratified and adaptive normalisation | **different** — repo z-scores per (subject, session) over all samples (`src/eeg_gnn/data/seed.py:152-154`) |
| 6 | PAP-0060 | §III-B.2; §V-C.3 | a subject-level train/validation/test split and three named checkpoint rules to run side by side | **partially** — repo has a 2-subject inner validation split (`src/eeg_gnn/train.py:131-139` at HEAD) and one rule, best validation accuracy (`training/engine.py:364`) |
| 7 | PAP-0227 | §III-D, Table V | label-permutation control that separates a genuine signal from an identity shortcut | **not implemented** — a cheap sanity check for any LOSO number here |

## 6. Research questions (`logs/rqs.json`, `probes/interrogate_rqs.py`)

Generated from the contradiction log (C37), each phrased as a claim and kill-checked (C36): **≥3
papers already answering it kills it.**

**Level of every check: title/abstract.**
- `s2.search_snippets` failed with E3001 RateLimitError (no API key configured).
- `arxiv.search_papers` timed out.
- The checks used `consensus.search` (3 queries), `s2.search_papers` (4, one rate-limited), a scan
  over the 424 local cards, and full texts already on disk.
- A body-text search could still find papers these missed.

| RQ | Claim (short) | From | Status | Answering papers |
|---|---|---|---|---|
| RQ-001 | inner-split choice explains more SEED cross-subject variance than architecture; affect LOSO papers under-report inner splits | CTR-001 (2026-09-10) | **killed** on criterion (a): PAP-0084 already tabulates model-selection validity in 101 affect papers (RD-0084-09/-10). Criterion (b) unmet; folded into RQ-002 | 1 |
| RQ-002 | on SEED LOSO a checkpoint rule that reads held-out labels moves accuracy by ≥ the architecture range, while clean rules move it by < half of it | CTR-009 | **alive** | 0 (near-misses PAP-0060, PAP-0011, PAP-0017, PAP-0084) |
| RQ-003 | per-subject z-scoring with the test subject's own statistics raises SEED cross-subject accuracy | CTR-008 A; normalisation gap | **killed** | 4: PAP-0032; Li G. et al. 2022; Li G. et al. 2023; Chen et al. 2023 (Personal-Zscore) — abstracts; the three outside the pool Title-Bridged through S2 at overlap 1.00 |
| RQ-004 | removing access to the held-out subject's unlabelled data costs more than the inductive architecture range under one pipeline | CTR-008 B | **alive** | 1: RGNN Table III, within one model |
| RQ-005 | causal (online) per-subject normalisation keeps ≥ half of the offline full-session gain | RQ-003 kill; offline-vs-online convention | **alive** | 0 (near-misses CLISA §4.4, SCROSS, GRU-MCC) |

- **What the kills mean.**
  - **RQ-003:** the *gain* from per-subject normalisation is known and published as a method. What
    stays unmeasured is how much of it depends on future test-subject data (RQ-005), and nobody
    reports it as test-subject access (§9).
  - **RQ-001:** the reporting survey it wanted exists for DEAP. Its experimental half is sharper as
    RQ-002.
- **Falsifiability.** Every alive RQ has a predicted outcome, a disconfirming outcome, a minimum
  experiment, required data and a kill criterion, and all three experiments run on data already on
  this machine.
  - **RQ-002** needs no extra training beyond logging per-epoch validation and held-out accuracy.
    Its test-oracle rule is a labelled diagnostic of the leak's size, never a reported result.

## 7. Contradictions

| Id | One line | Verdict |
|---|---|---|
| CTR-001 | RGNN's LOSO and trial-split numbers are different quantities | CONFOUND |
| CTR-002 | the best model depends on the frequency band | GENUINE CONFLICT |
| CTR-003 | DEAP "LOSO" spans ~57–99% (abstract-level); 5 of 6 rows bridged, none read | **PROVISIONAL CONFOUND** — still open after phase 8 |
| CTR-004 | PAP-0380: 91.07 / 79.28 / 60.93 on SEED under three schemes | CONFOUND |
| CTR-005 | LOSO vs nested LOSO reverses the architecture ranking | GENUINE CONFLICT, resolved by protocol |
| CTR-006 (+update) | "SEED LOSO" hides different selection regimes; 4 of 4 architecture anchors silent, 2 DA anchors disclose | CONFOUND |
| CTR-007 (+phase-8 update) | segment-level leakage +~45 points (PAP-0084) vs < 2 F1 for multi-class-per-subject tasks (PAP-0227): different shared units | **CONFOUND** — firmed at phase 8 |
| CTR-008 | 0 of 28 SEED cross-paper pairs comparable; RGNN transductive; PAP-0043's abstract outruns its body | CONFOUND |
| CTR-009 (+phase-8 update) | selection effects with a leaky arm vs between clean rules are different quantities | CONFOUND (reconciliation INFERRED) |

The per-entry ruling is the phase-8 table at the end of `logs/contradictions.md`.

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
- **ADR-011** Synthesise run 1: 8 clusters, one primary membership per paper with computed basis; LibEER term-searched then targeted-read before any claim; CTR-009; verdict review with CTR-003/007 carried provisional; phase 7, not 8.
- **ADR-012** Interrogate run 1: CTR-007's three papers read and firmed to CONFOUND; LibEER straddle settled; gap typology; 5 RQs kill-checked at title/abstract level (RQ-001 and RQ-003 killed, RQ-002/004/005 alive); bibliography regenerated from resolved identifiers; phase 8.

## 9. What the literature did not consider

| Omission | How established | Gap type | Why missed | What it costs |
|---|---|---|---|---|
| Architecture papers on SEED do not state how the LOSO checkpoint/hyperparameters were chosen | Zero-hit `arxiv.search_paper_text`: RGNN "hyperparameter" 0, "model selection" 0; BiHDM "hyperparameter" 0, "epoch" 0; DGCNN full-text read, terms absent; CLISA validation set undefined (grep over S2 full text) | methodological-artifact | the SOTA-table convention reports the outer protocol only; the inner rule is treated as implementation detail | every cross-paper SEED LOSO comparison mixes unknown selection regimes, so architecture deltas of 1–6 points in those tables cannot be attributed to architecture |
| The evaluation-protocol review does not code model selection | `arxiv.search_paper_text("model selection")` on PAP-0010 = 0 | neglect | reviews inherit the same outer-split framing | the reported 19.1% "indeterminate split" undercounts what is unreported |
| The most-cited leakage taxonomy has no named "selection on the test fold" subtype | PAP-0014 full taxonomy and Fig. 1 read (`ADR-007`); none of 8 subtypes names it | confusion | L1 subsumes it generically | this repo's own historical defect sits in an unnamed category |
| Transductive test-subject access is reported as ordinary LOSO | RGNN §IV-B "unlabelled target/testing data"; BiHDM §III-B; PAP-0008 §IV.B "transductive machine learning design" | confusion | domain adaptation is framed as a method, not a protocol change | transductive and inductive LOSO rows share leaderboards (BiHDM Table III, RGNN Table II) |
| No SEED-family LOSO study crosses split or selection rule × architecture | PAP-0011 Limitations (quoted); PAP-0017 is non-affect. **Narrowed at phase 7:** PAP-0060 V-C.3 crosses three *clean* checkpoint rules × 5 architectures on one SEED-IV split — not LOSO, and no arm with test-subject access | application | single-architecture method papers dominate; the one benchmark that ran it reports it as a training-method ablation | the leaky-vs-clean contrast that RQ-001 turns on is still unmeasured on the SEED family |
| Normalisation scope as test-subject access | Benchmark table: normalisation UNSTATED in 28 of 28 cross-paper pairs (VERIFIED per trap); LibEER's pipeline never names it (pypdf "normaliz" = 1 hit, related work); PAP-0241 §3.2.1 z-scores each subject with its own statistics (RD-0241-08, VERIFIED); the gain is published as a *method* at least 4 times (RQ-003 kill: PAP-0032, Li G. 2022, Li G. 2023, Chen 2023 — abstracts) | confusion — **no longer a research question** (RQ-003 killed); stays a reporting gap | treated as a preprocessing method, not as unlabelled test-subject access; PAP-0084 names global preprocessing statistics as a pitfall (RD-0084-05) but never measures it | leaderboards mix normalisation regimes silently; whether the gain survives causal normalisation is RQ-005 |
| Emotion recognition filed as a multi-class-per-subject task in the shortcut-learning analysis | PAP-0227 abstract (RD-0227-01) vs body: 0 hits DEAP, 0 DREAMER, no emotion dataset (RD-0227-02) | confusion | per-trial labels in SEED/DEAP make segments of one trial a constant-label unit, which the MCPS/SCPS split does not consider (INFERRED) | segment-level splits of emotion data can carry a trial-identity shortcut the taxonomy says they lack; this repo's Session-Holdout validation is trial-disjoint at HEAD (`train.py:266-279`), so it is not exposed |
| A benchmark library that reverts to test-set selection when no validation set is configured | PAP-0060 IV-3 (RD-0060-12) and its own III-E criticism of best-test-epoch reporting (RD-0060-08) | methodological-artifact | a convenience default in the toolkit | Table IV "reproduction" numbers are probably test-selected (INFERRED), so "reproduced within 10%" compares like with like only if the originals were too |
| Review conclusions that transfer/adaptation does best cross-subject are drawn over rows with test-subject access (provisional) | PAP-0085 and PAP-0082 abstracts (REPORTED); CTR-008 B (VERIFIED: 3 of the top 5 SEED LOSO rows transductive) | confusion | target access is framed as a method property, not a protocol | the field-level "DA closes the gap" message may partly measure access to the test subject; unverified until the reviews' tables are read |

## 10. Implementation consequences for this repo

**Code**

| Target (HEAD) | Change | Verify after |
|---|---|---|
| `src/eeg_gnn/data/seed.py:152-154`, called unconditionally at `src/eeg_gnn/train.py:331` before the mode branch (`:337`) | Per-(subject, session) z-scoring uses each held-out LOSO subject's own full-session statistics — unlabelled test-subject information, the "transductive covariate-normalization rule" PAP-0011 names. Make normalisation statistics come from training subjects only, or record the transductive rule explicitly | LOSO accuracy with and without test-subject statistics, same seeds |
| `src/eeg_gnn/training/engine.py:364` | checkpoint kept on best **validation accuracy**, post-hoc. PAP-0043 §5/Table 2 (tabular MLPs, not EEG): accuracy is the weakest selection signal (2.56% vs 5.56–6.84% acceptance under cross-entropy training) | select on validation loss; compare selected epochs and LOSO accuracy — **implemented 2026-09-18 as `--selection_criterion loss` (§13)** |
| `src/eeg_gnn/training/engine.py:378-391` | early stopping commented out at HEAD; **enabled in the uncommitted working tree (2026-09-14, `patience` 20), still on validation accuracy** — PAP-0043's weakest signal (0.43% acceptance with patience 10 or 50); PAP-0011 §5.2 shows subject-disjoint SEED validation peaks at epoch 2–3 | the validation-selected epoch distribution across folds |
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
| O-3 (the crossed experiment) | that one architecture suffices to answer RQ-001 | add an architecture factor measured on the same pipeline — LibEER shows the verdict turns on the ratio of the two ranges (§4.8) |

Note: the "fixed 100 epochs" discrepancy was resolved on 2026-09-14 outside this pipeline — `CLAUDE.md` and `PROJECT-STATE.md` now state 60, matching `src/eeg_gnn/config.py:67`.

## 11. What is NOT done

- **Gate 5 is overridden, not passed.** 3 T2 cards thin. Consensus returned PAP-0255's abstract this run, which could cover one of them. Not acted on: it changes an `ADR-009` override state.
- **The benchmark table covers the 8 T1 papers with SEED numbers only.** SEED-IV, DREAMER, T2/T3 SEED papers and LibEER's Tables VI/VIII are not tabulated; any LibEER row needs the 14-trap check first.
- **One headline measurement per paper enters the cross-paper pairs**; across all 138 cross-paper measurement pairs the same rule finds 0 comparable.
- **PAP-0016's MS-S-STM value is ambiguous** (87.22 in Table II, 88.92 in §V).
- **Thin gate passes:**
  - **Gate 6:** "T1 repro ledger filled" accepts 10 of 15 "none found".
  - **Gate 7:** counts clusters, not coverage.
  - **Gate 8:** "novelty check ran on all" accepts any integer, and every check here was title/abstract level.
- **Gate 3's "3–8 seeds" predicate reads a stale 3-entry list.**
- **None of the three alive RQs has been run.** Each is an experiment on this repo (§12). *Still true on 2026-09-20: 0 of 405 grid folds exist; an exploratory read of two finished LOSO runs is in §13.3.*
- **The novelty checks never reached body text:**
  - **S2 `search_snippets`:** no API key.
  - **arXiv search and `check_alerts`:** both timed out twice this session, so the arXiv watches were not checked.
- **CTR-003 is still provisional** — none of its papers is read.
- **PAP-0241 and PAP-0060 are targeted reads, not full ones.** PAP-0060 §I–II, VI–VII are unread.
- **Bibliography:**
  - **Authors:** taken from S2 records, not checked against publisher pages.
  - **PAP-0313:** left out because it has no DOI or arXiv id.
  - **Titles:** kept from the cards.
- **89 of 106 cluster placements rest on an abstract or a title.**
- **98 `protocol_unverified` / 149 `dataset_unverified` flags remain on unread T2/T3 cards;** the reference pool (1,554) and citation backlog (~13,600) are unscreened by design.
- **`research/` is untracked in git;** `.semantic_scholar_mcp/` and `sources/manual-fetch/` are gitignored.
- **Uncommitted working-tree changes** exist in `src/eeg_gnn/config.py`, `train.py`, `training/engine.py`, `run_config.json`, plus new untracked files (`src/eeg_gnn/training/fold_normalization.py`, `tests/test_fold_normalization.py`, `scripts/experiments/`). Line numbers above are HEAD unless marked; working-tree lines are in §13.
- **The code findings in §10 are from reading code, not from a run.**

## 12. Next step

*Status 2026-09-20: step 1 is done, step 2 is built but not run (0 of 405 folds), step 3 (RQ-004) is not runnable on this machine; see §13.*

**The literature phase is done. The next step is to run the three surviving RQs as one experiment
on this repo's pipeline.**

1. **Instrument once.** Validation loss and accuracy are already logged per epoch
   (`engine.py:363`, `manager.update_history`, HEAD); add held-out-subject accuracy per epoch for
   every LOSO fold. With that log, RQ-002's four rules (terminal epoch, best validation
   accuracy, best validation loss, labelled test-oracle diagnostic) are post-hoc reads of the same
   trajectory.
   - *INFERRED:* adding the log to the O-0 re-runs costs no extra training and does not change which
     checkpoint O-0 selects.
2. **Run:** SEED DE features, LOSO, 3 seeds, architectures {GCN_DE, Adaptive_DGCNN, GraphSAGE},
   normalisation {training-only, full-session per-subject (current `seed.py:152-154`), causal
   running statistics}.
   - That grid answers RQ-002 on the training-only arm.
   - It answers RQ-005 across the three normalisation arms.
3. **Then RQ-004:** add ≥2 transductive models with an ablatable target-data component (RGNN
   NodeDAT, DANN; LibEER re-implements both) under the same normalisation and selection rule.

**Optional literature work, not needed to run the experiment:**
- a body-text novelty check once an S2 API key exists;
- reading CTR-003's papers (PAP-0241 is already partly read, PAP-0039, PAP-0033, PAP-0019);
- reading PAP-0085's and PAP-0082's tables for the "adaptation does best" gap.

## 13. Addendum, 2026-09-20: status against the working tree and the runs

Everything below is reproduced by `.venv/Scripts/python.exe scripts/experiments/run_audit.py <runs|rules|shpick|timing>`
(aggregates only). The fuller version is `research/PROJECT-STATE.md` §6a. Where this addendum and `board.json` disagree,
`board.json` wins.

### 13.1 What §10 and §12 asked for, and where each stands

| Ask | State on 2026-09-20 |
|---|---|
| Log held-out accuracy per epoch (§12 step 1) | **Done.** `engine.py:417-437`, `--log_heldout_per_epoch`; a test shows the torch RNG stream is bit-identical with it on or off; on Attempts 170 and 171 the engine's own score equals the post-hoc rule in 15 of 15 folds |
| Normalisation without test-subject statistics (§10, `seed.py:152-154`) | **Built as an option for LOSO only:** `--norm {full_session,train_only,causal}`, `training/fold_normalization.py`, `train.py:229-242`. Default stays `full_session`. **New finding:** Session-Holdout's test session is also z-scored with its own statistics (`normalization.py:36`), and the option is refused there (`train.py:448`) |
| Select on validation loss (§10, `engine.py:364`) | **Implemented as a switch:** `--selection_criterion loss` (`config.py:104`, `engine.py:238`). Default is accuracy; every recorded run since 2026-09-18 used loss |
| Early stopping (§10, `engine.py:378-391`) | **Enabled** (`engine.py:439`, `patience` 20 LOSO / 33 Session-Holdout) |
| Nested LOSO (§10, `train.py:131-139`) | **Not implemented** |
| Run the grid (§12 step 2) | **Not run.** 0 of 405 folds |
| RQ-004 arm (§12 step 3) | **Not runnable here:** no model has a switchable target-data component and no LibEER, RGNN or DANN code is on disk |

### 13.2 Post-fix results, Adaptive_DGCNN with GCN_DE beside it

All rows: single seed 42, `full_session` normalisation (**transductive-normalised, offline**), validation-loss checkpoint,
1 s windows. LOSO ± is the pipeline's population SD across 15 subjects. Session-Holdout is pooled accuracy over the 15
subjects' session 3, one run, no spread.

| Model | LOSO | LOSO F1 neg / neu / pos | Session-Holdout | SH F1 neg / neu / pos |
|---|---:|---|---:|---|
| GCN_DE | 78.54 ± 6.43 (Attempt_170) | 0.73 / 0.74 / 0.89 | 83.24 (168) | 0.78 / 0.81 / 0.90 |
| Adaptive_DGCNN | 72.85 ± 7.12 (171) | 0.66 / 0.69 / 0.84 | 76.58 (173, lr 1e-3); 76.94 (172, lr 4e-4) | 0.71 / 0.73 / 0.86; 0.70 / 0.74 / 0.86 |

Adaptive_DGCNN 4 s Session-Holdout, 78.01 (140), was trained at learning rate 0.0041 (`config.py:135` read `41e-4`; the owner fixed it to
`4e-4` on 2026-09-20) and must not be quoted until it is re-run. GraphSAGE has no post-fix run; no 4 s LOSO finished. Neutral↔negative remains the
dominant confusion: in Attempt_171, 13,940 neutral windows were called negative and 11,076 negative windows neutral
(summed over the 15 subjects).

### 13.3 An exploratory look at RQ-002 (not the pre-registered test)

Attempts 170 and 171 carry the held-out diagnostic, so every rule can be read post hoc from their trajectories. Mean
held-out accuracy by rule (early stopping cut the trajectories to 24-48 epochs):

| | terminal | best val acc | best val loss (the run's own rule) | oracle (labelled diagnostic) |
|---|---:|---:|---:|---:|
| GCN_DE (170) | 78.87 | 78.79 | 78.54 | 81.03 |
| Adaptive_DGCNN (171) | 75.17 | 73.04 | 72.85 | 76.90 |

Pre-registered arithmetic applied literally (INFERRED): the best clean rule on average is the terminal epoch; the
architecture range under it is 3.70; the oracle gaps are 2.16 and 1.73, so **(i) fails**; the clean-rule ranges are 0.33
and 2.33 against half the range, 1.85, so **(ii) fails for Adaptive_DGCNN**. Both failing is what `rqs.json` calls the
experiment's kill condition. **This is not a decision.** It is two architectures, the `full_session` arm instead of
`train_only`, one seed, and trajectories cut by early stopping, which shortens the oracle's search and moves the terminal
rule. It shows two things: the oracle margin over clean rules on this pipeline is about 2 points, against PAP-0011's 10
(subject-dependent, one architecture), and for Adaptive_DGCNN the validation-loss rule picks epoch 12 while held-out
accuracy keeps rising to epoch 32.

**Size of the fixed leak (INFERRED):** the oracle rule is what the pre-`cb6f055` code did, so the leak on these runs is
2.49 points (GCN_DE) and 4.05 (Adaptive_DGCNN). The README's pre-fix figures (82.3 and 77.5) sit 1.3 and 0.6 above the oracle
values, which fits that reading; no pre-fix trajectories exist to confirm it.

**Design caveat for the grid (INFERRED):** the thesis LOSO table has no Adaptive_DGCNN row, so Attempt_171 used package
defaults while GCN_DE and GraphSAGE use tuned rows (`config.py:139-142`). Part of the 5.7-point architecture gap may be
tuning, and RQ-002 compares against the architecture range.

### 13.4 Was Session-Holdout run, and were its configurations chosen on the test session?

It was run: 9 attempts since 2026-09-18 (GCN_DE 1 s: 168; GCN_DE 4 s: 135-139; Adaptive_DGCNN 1 s: 172, 173; Adaptive_DGCNN 4 s:
140). Attempt_136 left no report. Within each model and window the configuration changed between attempts (learning rate,
batch size, width, patience), all scored on the same session 3:

| Group | Validation loss picks | Test session picks | Test-selection bonus | Spread over attempts |
|---|---|---|---:|---:|
| GCN_DE 1 s (165-168) | 166 (82.91) | 167 (83.96) | 1.05 | 3.12 |
| GCN_DE 4 s (135, 137-139) | 138 (77.52) | 138 | 0.00 | 4.06 |
| Adaptive_DGCNN 1 s (172, 173) | 173 (76.58) | 172 (76.94) | 0.36 | 0.36 |

Reporting the best of N by session-3 accuracy would overstate by up to about 1 point here; picking by validation and stating
N avoids it. Hyperparameters move Session-Holdout accuracy by 0.4-4.1 points, the same order as the architecture gap.

### 13.5 Runtime of the grid

Measured from the two finished 3-parallel LOSO runs (they may have shared the GPU): GCN_DE 15.3 s wall per fold-epoch
(Attempt_170: 2.52 h, 592 fold-epochs), Adaptive_DGCNN 6.8 s (Attempt_171: 0.94 h, 496). A cell is 900 fold-epochs: about
3.8 h and 1.7 h; GraphSAGE is unmeasured. **One seed (9 cells) is about 22-28 h and 27 cells about 65-84 h**, not the 1-1.5
days quoted on 2026-09-15 (that estimate came from a 2-epoch, single-fold benchmark).

### 13.6 Problems found on 2026-09-20

1. `config.py:135`: `41e-4` (0.0041); **fixed to `4e-4` by the owner on 2026-09-20**; Attempt_140 must be re-run.
2. Session-Holdout is transductive-normalised, and no clean option exists for it.
3. Session-Holdout configurations were tried 2-5 times per model against one test session.
4. Adaptive_DGCNN has no tuned LOSO row.
5. Attempts 141, 142 (GCN_DE 4 s LOSO) and 169 (GCN_DE 1 s LOSO) are incomplete.
6. The 2026-09-15 detached-launch command was invalid (one file for both redirects; PowerShell refuses it), so the grid
   could not have started from that runbook. `NEXT-STEPS.md` has the tested form.
7. `NEXT-STEPS.md` and `PROJECT-STATE.md` still described the grid instrumentation as to-do, the criterion as accuracy-only,
   and Session-Holdout as normalised only across the training pool; corrected the same day.

### 13.7 Next step, in order

1. **Close the test-selection paths (code): done 2026-09-20, except the two decisions.** Legacy engine and root `train.py` raise on import (opt-in `EEG_ALLOW_TEST_SELECTED_LEGACY=1`); the package engine raises when `val_loader` is None and the two too-few-splits warnings raise; the modal orchestrator is retired; the default criterion is loss and the RQ QC follows the recorded criterion; the LOSO scheduler is now the `--scheduler` argument, default `onecycle` (`NEXT-STEPS.md` rows 22-23). 52 tests pass. **Still open and not code:** NEXT-STEPS rows 14 (choose Session-Holdout configurations by validation, state the attempts) and 16 (a validated LOSO row for Adaptive_DGCNN), and row 15 (`train_only` for Session-Holdout).
2. **Freeze the pipeline:** hyperparameters chosen on validation, including a LOSO row for Adaptive_DGCNN (row 16); nested LOSO only if wanted
   (not implemented, no document makes it a prerequisite).
3. **O-0, the corrected re-run of the 12 setups** (missing: GraphSAGE, every 4 s LOSO, Adaptive_DGCNN 4 s Session-Holdout after the lr fix,
   further seeds). This is the thesis table. LOSO runs before 2026-09-20 05:59 used cosine annealing and later ones OneCycleLR (`NEXT-STEPS.md` row 22), so the two eras are not
   comparable except the 170 / 174 pair; decide the scheduler, then re-run the LOSO setups that used the other one.
4. **Only then the 27-cell RQ grid** (`NEXT-STEPS.md` runbook). `train_only` and `causal` are its arms, not part of O-0.
5. **Independent of all of this and CPU-only:** INQ-002's RQ-202 step 0, if RAM allows.
