> **SUPERSEDED 2026-09-14** by `reports/inner-validation-split-vs-architecture_2026-09-14.md` (Extract run 1, `ADR-010`). Kept for provenance; do not update.

# Does inner-validation split choice account for more cross-subject SEED-family variance than architecture choice does?

| | |
|---|---|
| **Inquiry** | `INQ-001` |
| **Project** | GCN-CNN-for-EEG (MSc thesis) |
| **Report date** | 2026-09-12, revised 2026-09-13 (Triage correction), 2026-09-14 (Read run 1) |
| **Runs covered** | Run 1 (2026-09-10), Run 2 (Consensus only), Run 2b (arXiv + S2 after TLS fix), Run 2c (Triage), Run 2d (Triage correction), Read run 1 (2026-09-14) |
| **Phase** | 5 — Read, in progress: 8 of 15 T1 verified, 7 blocked on full-text access. |
| **Gates** | 1 PASS · 2 PASS · 3 PASS (incl. canon accounted for) · 4 PASS (1 recorded override, §9) · **5 BLOCKED** (7 T1 cards incomplete, 25 T2 thin) |
| **Status** | 532 screened, 421 included, 424 cards. **8 T1 cards citable** (full text, 39 machine-verified quotes with section ids across the read cards); **7 T1 blocked-needs-manual-fetch** (§10). |

This file is the human-readable entry point. The machine-readable source of truth is
`board.json` plus the ledgers below; where this file and `board.json` disagree,
**`board.json` wins** and this file is stale.

---

## 1. Where everything is

```
research/
├── reports/                          <- THIS FILE. One per inquiry per run date.
├── board.json                        source of truth: phase, gates, PRISMA, saturation
├── board.html                        generated view - `python research/build_board.py`
├── build_board.py                    renderer; recomputes all 8 gates at render time
├── TOOLS.md                          verified MCP tool surface for THIS machine
├── vocab/gcn-cnn-eeg.json            the 7-synonym terminology ladder
├── papers/PAP-*.json                424 cards: 421 included, 1 carried, 2 recorded exclusions
├── bib/gcn-cnn-eeg.bib               BibTeX for the read papers
└── logs/
    ├── triage/                       the phase-4 screen, row by row
    │   ├── population-2026-09-12.json    532 screened rows + stage-1 verdicts
    │   ├── enriched-2026-09-12.json      abstracts + external ids (REST)
    │   ├── screen-2026-09-12.json        the two-gate decision per row, with codes
    │   ├── overrides.json                33 reviewed corrections to the rule pass
    │   ├── tier-pins.json                11 reviewed tier corrections, each with a reason
    │   ├── canon-review.json             83 hand decisions on canon papers, each with a reason
    │   ├── regression-set.json           run-1 cards + canon: must never drop silently
    │   ├── crossref-abstracts.json       4 abstracts Crossref could supply
    │   └── cards-manifest.json           card id -> title/tier/ids
    ├── read/                         one read record per paper read or blocked (2026-09-14):
    │                                 card fields, verbatim quotes + section ids + tool,
    │                                 zero-hit searches, manual-fetch attempts
    ├── prisma.md                     per-run PRISMA ledger (runs 1, 2, 2b, 2c) - the most
    │                                 complete narrative bookkeeping in the tree
    ├── rqs.json                      RQ-001 with claim, prediction, disconfirming test
    ├── contradictions.md             CTR-001 .. CTR-006 (004-006 from Read)
    ├── benchmarks.json               BR-001 (one row)
    ├── decisions/
    │   ├── ADR-001-phase4-reduced-scale-run.md
    │   ├── ADR-002-full-sweep-blocked-by-tls-interception.md
    │   ├── ADR-003-run2b-harvest-expand.md
    │   ├── ADR-004-triage.md
    │   ├── ADR-005-triage-correction.md
    │   └── ADR-006-read-phase.md
    └── harvest/
        ├── merged-2026-09-12.json    **THE 418 CANDIDATES LIVE HERE**, with per-row
        │                             server provenance, queries, track, ids
        ├── arxiv-2026-09-12.json     arXiv leg, per-query rows
        ├── s2-2026-09-12.json        S2 leg (parsed from saved pages, not context)
        ├── consensus-2026-09-12.json 89 rows, hashed, with track + venue + citations
        ├── bridge-2026-09-12.json    Title Bridge results, 35/36 resolved
        ├── recs-2026-09-12.json      C6 recommendation harvest (78 new titles)
        └── expand/
            ├── summary.json          2.1 MB - rounds, 81 seeds, 122-paper canon,
            │                         19,034 normalised snowball titles, top-200
            └── <arxiv-id|s2-hash>.json   one reference/citation dump per seed (~90 files)
```

**Answering the question directly: the 418 harvested papers are not in `papers/`.**
They are rows in `logs/harvest/merged-2026-09-12.json`. A row becomes a
`papers/PAP-*.json` card only when it passes Triage screening — which has not run. The
three existing cards are from Run 1's reduced-scale demonstration.

---

## 2. What this run established — VERIFIED

**Harvest (Gate 2 PASS).** 615 raw rows across three servers → **418 unique titles**
after title-normalised dedupe.

| Server | Unique titles |
|---|---|
| Semantic Scholar | 269 |
| arXiv | 139 |
| Consensus | 72 |

58 titles appeared on more than one server. 24 are surveys or reviews. All 7 vocabulary
synonyms were swept, plus 3 model-selection probes.

**Two vocabulary terms are dead on arXiv** — `calibration-free` returned 0 hits and bare
`LOSO` returned 1. That is a finding about the field's own language, not a search failure:
this literature does not use those strings in titles/abstracts on arXiv.

**Title Bridge.** 35 of 36 Consensus-only rows resolved to an identifier, **every one at
token overlap 1.0** — 34 via Semantic Scholar (journal-only, exactly as the domain note
predicted) and 1 via arXiv. One rejection recorded. The pool now carries an id on
**417/418** titles.

**Expand (Gate 3 PASS).** Seven rounds, 81 seeds. Reference-side new-rate fell
monotonically: `0.435 → 0.231 → 0.174 → 0.074 → 0.014`. Two consecutive rounds under
0.10 is the stopping rule, so saturation is real — **on the reference side only** (§6).

**Co-citation canon.** 122 papers cited by ≥3 independent seeds. Headed by Zheng & Lu
2015, DGCNN, the Alarcão & Fonseca survey, RGNN, and BiHDM — which independently
corroborates the canon list that the domain scaffold had only asserted from model priors.

---

## 3. Findings

### 3.1 The inner-split effect is already established — in adjacent domains, not this one

The Consensus leg's METHOD track surfaced a mature literature on leakage-driven
performance inflation. All **REPORTED** (abstract-level; none bridged, read, or quoted):

| Paper | Year | Why it matters |
|---|---|---|
| Leakage and the reproducibility crisis in machine-learning-based science | 2023 | The canonical cross-field statement of the problem |
| Data leakage in deep learning studies of translational EEG | 2024 | Same failure class, EEG, non-emotion |
| Don't stop me now: Rethinking Validation Criteria for Model Parameter Selection | 2026 | Validation-selected vs test-optimal checkpoint — the exact mechanism of this repo's historical leak |
| Generalization or mirage? Data leakage and reported performance in neonatal EEG seizure detection models | 2026 | Systematic review; quantifies inflation |
| Data Leakage in Deep Learning for Alzheimer's Disease Diagnosis: A Scoping Review | 2025 | Scoping review of methodological rigor |
| Unmasking data leakage in EEG-ADHD literature | 2026 | Same, ADHD |
| Inflated prediction accuracy of neuropsychiatric biomarkers caused by data leakage in feature selection | 2021 | Feature-selection variant |
| Data leakage inflates prediction performance in connectome-based ML models | 2024 | Neuroimaging variant |
| Risk of data leakage in … computer-aided system for psychiatric disorders | 2023 | Clinical variant |
| Machine learning algorithm validation with a limited sample size | 2019 | Small-n validation |

**Consequence for RQ-001: narrowed, not killed.** The phenomenon is documented in
seizure, Alzheimer's, ADHD, psychiatric and connectome work — but not, on this evidence,
quantified on the SEED family or in cross-subject EEG *emotion* recognition. The gap type
moves from **neglect** to **application**. That is a weaker but still real claim, and it
changes how the paper would have to be framed.

### 3.2 CTR-003 (provisional, abstract-level)

Reported LOSO accuracy on DEAP spans roughly **57% to ~99%** across the harvested pool.
The spread appears to track *reporting practice* rather than model class — the INQ-001
phenomenon in miniature. Two ~99% rows carry a QUALITY flag to be tested, not asserted.
**Provisional: abstract-level only, no paper read.**

---

## 4. RQ-001 — alive

> **Claim.** In cross-subject EEG emotion recognition, inner-validation split choice
> accounts for more reported variance than architecture choice does — and the literature
> cannot currently rule this out because most papers do not state their model-selection
> strategy under LOSO.

- **Gap type:** methodological-artifact → *application*
- **From contradiction:** CTR-001
- **Predicted:** holding architecture fixed on SEED/SEED-IV and varying only inner-validation
  strategy (none / held-out training subject / k-fold over training subjects) shifts LOSO
  accuracy by **>5 points**, comparable to or exceeding published architecture-to-architecture gaps.
- **Disconfirming:** inner-split strategy shifts LOSO accuracy by **<1 point** across all
  three architectures, making it negligible beside architecture effects.
- **Novelty check: INCOMPLETE.** `s2.search_snippets` — the body-text check C36 depends on —
  is unavailable without an API key. The check ran on titles and abstracts only and is
  **weaker than the design intends**. One adjacent paper found ("The Necessity of Leave One
  Subject Out (LOSO) Cross Validation", 2021) argues *for* LOSO without quantifying
  inner-split effects. Not a kill.

---

## 5. Contradictions

- **CTR-001** — feeds RQ-001.
- **CTR-002** — see `logs/contradictions.md`.
- **CTR-003** — provisional, abstract-level (§3.2).
- **CTR-004** — *Identifying Stable Patterns* reports 91.07 (within-subject 5-fold), 79.28
  (cross-session) and 60.93 (subject-independent, different classifier) on SEED. CONFOUND.
- **CTR-005** — PAP-0017: switching LOSO to nested LOSO reverses the architecture ranking.
  GENUINE CONFLICT resolved by protocol; non-affect domain.
- **CTR-006** — "SEED LOSO" tables mix subject-disjoint inner validation, undefined
  validation and transductive test-subject access. CONFOUND.

---

## 6. Decisions on record

**ADR-001** — Run 1 advanced past a failing Gate 2 deliberately, as a scale demonstration.

**ADR-002** — The full sweep was blocked mid-run by Avast's regenerated TLS-interception
root; the Consensus leg completed, arXiv and S2 failed with `CERTIFICATE_VERIFY_FAILED`.
Criteria were widened with a **METHOD track** so the evaluation-methodology literature
would stop being SCOPE-excluded — which is what produced §3.1.

**ADR-003** — Three choices worth knowing:

1. **Saturation is judged on the reference side.** The citation side of canon papers with
   800–1000+ citers is effectively the whole field and cannot saturate by walking
   (all-pool rate still 0.13). It is kept as a capped Triage backlog. **This is a scoping
   choice, not a gate override** — it can be argued differently.
2. **REST bookkeeping is labelled VERIFIED-via-API**, with the MCP `citation_graph` call
   on RGNN as the anchor proving both paths return identical ids.
3. **Coverage bias recorded, not absorbed:** S2 holds no reference list for **9 of 24**
   closed-access canon seeds, which flattens the saturation tail.

**ADR-004** — Triage. Six decisions, of which three matter most: an unretrievable
abstract is recorded as *not retrieved*, never as a rejection; a dataset is only ruled
out on positive evidence of a private corpus (the naive rule discarded EmT, a seed paper
already on the board); and T1 is defined by the two arms of the question rather than by a
keyword score. The METHOD track was widened to admit non-EEG methodology (`METHOD-ADJ`),
which makes the board consistent with an RQ already anchored on Vabalas and Kapoor.

**ADR-005** — Triage correction. The PROTOCOL rule had excluded 79 papers on silence,
leaving 98 of 122 canon papers out while every gate passed. PROTOCOL now needs positive
evidence (3 papers), every canon exclusion carries a hand review, the canon is a regression
set, and Gate 3 checks it. T1 is unchanged; four high-co-citation readmissions were
considered for T1 and pinned T2 instead. One narrow, board-visible Gate 4 identifier
override covers three papers from venues that issue no DOIs.

---

## 7. Triage — what the screen did, as corrected on 2026-09-13

Population: the 418-title harvest pool unioned with the 122-paper co-citation canon on
the same normalised title `harvest_merge.py` uses. 8 titles in both → **532 screened**.
All 81 Expand seeds are inside this population (checked by identifier).

| Stage | 2026-09-12 | **2026-09-13** |
|---|---|---|
| screened | 532 | **532** |
| excluded — SCOPE | 81 | 95 |
| excluded — PROTOCOL | 79 | **3** |
| excluded — NOABSTRACT (*not retrieved*) | 60 | **6** |
| excluded — DATASET | 2 | 3 |
| excluded — DUPLICATE | 2 | 2 |
| excluded — UNRESOLVABLE | 1 | 2 |
| **included** | 307 | **421** |
| canon included | 24 / 122 | **73 / 122** |
| canon excluded by a rule alone | **98** | **0** |

Balance **532 − 111 = 421**. Tiers T1 15 · T2 90 · T3 316. Tracks EMOTION 354 ·
METHOD 26 · SURVEY 19 · LINEAGE 11 · METHOD-ADJ 7 · DATASET-PAPER 4. 424 cards on disk
(421 included, `PAP-0002` carried from run 1, `PAP-0232` and `PAP-0327` recorded exclusions).

**The screen went wrong four times in the same way**: a rule excluded papers for the
*absence* of a signal rather than evidence against them. Three were caught on 2026-09-12
(ADR-004); the fourth, and largest, on 2026-09-13 (ADR-005):

1. **No retrievable abstract** (ADR-004 D2) → now `NOABSTRACT`, *not retrieved*, never a rejection.
2. **No dataset named in the abstract** (ADR-004 D3) → threw out EmT, a seed paper; now needs positive evidence of a private corpus.
3. **T1 by keyword score** (ADR-004 D4) → T1 is now built from the question's two arms.
4. **No subject-independent evaluation stated** (ADR-005 D1) → excluded **79 papers on
   silence, 18 of them canon** — EmotionMeter, Zheng & Lu *Identifying Stable Patterns*,
   DREAMER, AMIGOS, BiHDM — and together with the other rules left **98 of 122 canon
   papers excluded while every gate passed**. PROTOCOL now fires only on positive evidence;
   it excludes exactly the 3 papers that state a subject-dependent evaluation (LEL,
   LMSA-net, *One Model for All*). The brief that triggered the correction said 0 such
   papers existed; three do, and they stay out. Silent papers are included, flagged
   `protocol_unverified` (98 of them), and held at T3.

**Canon hand review** (`logs/triage/canon-review.json`, 83 entries, each with a reason).
Dataset papers for the five named benchmarks and the methods the architecture anchors
build on are IN at T3; affective-psychology foundations and generic ML tooling stay OUT.
The brief named DANN and TCA as the method examples; the review extends that to the same
classes (subspace alignment, GFK, DDC, transductive parameter transfer, the Chebyshev
graph filter DGCNN extends, the DE-feature and LDS-smoothing origins). **That extension is
a judgement, and its lineage claims are INFERRED from titles and co-citation only.**

**Two new safeguards, so this cannot recur silently:**

- **Regression set** (`logs/triage/regression-set.json`): the run-1 cards plus all 122
  canon papers. Every screen run prints any member excluded without a hand review. Current
  run: 123 members, 0 violations.
- **Gate 3 predicate "canon accounted for"** in `build_board.py`: each canon paper must be
  included or excluded *with* a hand-review flag. **Negative control:** with the flags
  stripped from a copy of the screen, it reports 73/122 and fails; on the real screen,
  122/122 and passes.

## 8. The T1 fifteen — Read run 1, and the reading map

**Composition changed once, by the pin rule.** BiHDM's full text verifies leave-one-subject-out
(arXiv 1906.01704, outline §4 / paper III-B.2), so it was **promoted to T1**. T1 is capped at
15, so **BiDANN (`PAP-0004`) moved to T2** — same group, same idea, full text not retrievable.
That choice is judgement (ADR-006 D3); BiDANN was *not* demoted for lacking a
subject-independent evaluation. The other three pins (Zheng & Lu 2015, Zheng & Lu 2016,
cross-subject DAN) have no full text anywhere reachable and are **not promoted**; BiHDM cites
Zheng & Lu 2016 as the source of its LOSO strategy, which is secondary evidence only.

| Card | Arm | Paper | Read via | State | Quotes |
|---|---|---|---|---|---|
| PAP-0011 | protocol | *Evaluation Protocols and Cross-Subject Generalization* (2026) | arXiv 2607.27655 | **verified** | 6 |
| PAP-0017 | protocol | *The role of data partitioning…* (2025) | arXiv 2505.13021 | **verified** | 5 |
| PAP-0010 | protocol | *Evaluation in EEG ER: SOTA Review and Unified Framework* (2025) | arXiv 2505.18175 | **verified** | 5 |
| PAP-0015 | protocol | Vabalas et al., *ML algorithm validation with a limited sample size* (2019) | S2 full text (PLOS ONE) | **verified** | 4 |
| PAP-0006 | protocol | Brookshire et al., *Data leakage in DL studies of translational EEG* (2024) | S2 full text (Frontiers) | **verified** | 4 |
| PAP-0001 | architecture | RGNN (2019) | arXiv 1907.07835 (run 1) | **verified** | 4 |
| PAP-0310 | architecture | BiHDM (2020) — *promoted* | arXiv 1906.01704 | **verified** | 5 |
| PAP-0005 | architecture | CLISA (2021) | S2 full text of arXiv 2109.09559 | **verified** | 5 |
| PAP-0014 | protocol | Kapoor & Narayanan (2023) | — | blocked | 0 |
| PAP-0007 | protocol | Rosenblatt et al., connectome leakage (2024) | — | blocked | 0 |
| PAP-0013 | protocol | Shim et al., feature-selection leakage (2021) | — | blocked | 0 |
| PAP-0012 | protocol | *Generalization or mirage?* neonatal seizure review (2026) | — | blocked | 0 |
| PAP-0009 | architecture | DGCNN (2020) | — | blocked | 0 |
| PAP-0016 | architecture | Multisource transfer learning (2020) | — | blocked | 0 |
| PAP-0008 | architecture | Latent-representation domain adaptation (2020) | — | blocked | 0 |

### 8.1 What the eight readable T1 papers establish — VERIFIED, each with a section id

1. **Validation protocol can change which architecture wins.** On clinical EEG, LOSO favours
   DeepConvNet; nested LOSO favours ShallowConvNet, and every model loses accuracy (PAP-0017,
   outline 7 = paper §3.3, Table 4). Not affect data.
2. **On SEED, one model-selection error is worth about ten points for one architecture.**
   Test-set checkpoint selection 0.8892 vs terminal epoch 0.7855 on the same 30 DGCNN
   trajectories (PAP-0011, outline 4 = paper §5.1). The authors say plainly that a
   multi-architecture study would be needed (outline 6, Limitations) — **so the RQ-001 kill
   criterion is not met; RQ-001 is narrowed to the architecture comparison.**
3. **Validation-selected epochs sit very early under strict subject-disjoint SEED training**:
   validation accuracy peaks at epoch 2 while training accuracy reaches 0.99 (PAP-0011,
   outline 4 = §5.2). Directly relevant to this repo's fixed 100-epoch schedule.
4. **None of the three architecture anchors read ties its LOSO table to a model-selection
   split independent of the test subject.** RGNN: 0 hits for "hyperparameter" and "model
   selection". BiHDM: 0 hits for "hyperparameter" and "epoch"; "validation" appears only in
   "LOSO cross-validation strategy"; its discriminator also uses the test subject's unlabelled
   EEG (§4). CLISA: early stopping on "validation accuracy" (§4.4) with no validation set
   defined apart from the held-out fold. (CTR-006)
5. **The field's own protocol review does not code model selection.** PAP-0010 reviews 216
   papers and codes split type (19.1% indeterminate, outline 4.3) but returns 0 hits for
   "model selection".
6. **Mechanism and scale from outside the domain.** Non-nested development inflates accuracy
   most at small n (PAP-0015, *Comparison of different validation methods*); segment-level
   holdout turns chance into >99% for an Alzheimer's CNN (PAP-0006, §3.1).

### 8.2 The reading map (every row: paper + located section)

**A — to understand the topic**

| Paper | Section | Why |
|---|---|---|
| PAP-0011 | outline 2 — §1 *Introduction* | separates target quantity, development procedure, reporting rule |
| PAP-0017 | outline 2 — §1 *Introduction* | the CV families and the nested-vs-non-nested leak |
| PAP-0010 | outline 3.3 — §II-C *Data Splitting* | subject-dependent vs independent split families in EEG-ER |
| PAP-0006 | *1 Introduction* (S2 md L621) | why segmenting recordings leaks subject identity |
| PAP-0015 | *Validation strategies* (S2 md L128) | the validation schemes compared |

**B — to understand the conclusion**

| Paper | Section | Why |
|---|---|---|
| PAP-0017 | outline 7 — §3.3 *LOSO vs Nested-LOSO*, Table 4 | the ranking reversal |
| PAP-0011 | outline 4 — §5.1–5.2 | controlled checkpoint contrast; subject-disjoint collapse |
| PAP-0010 | outline 4.3 — §III-C *Data Splitting* | 35.7 / 45.2 / 19.1 split practice |
| PAP-0310 | outline 4 — §III-B.2 *Subject-independent experiment* | a SOTA LOSO table with transductive rows and no selection rule |
| PAP-0380 (T3) | outline 6.1 — §V-B.4 *Stability over time* | 91 / 79 / 61 in one paper |
| PAP-0001 | §6.2 *Classification Settings* | how LOSO is specified in this lineage |

**C — to implement something from it**

| Paper | Section | Why |
|---|---|---|
| PAP-0017 | outline 7 — §2.3, Fig. 1 | N-LOSO construction for this repo's inner-split comparison |
| PAP-0010 | outline 6.2 — §V-B *Implementation Details* | a complete six-dataset LOSO recipe, code at github.com/EmotionLab/EEGain |
| PAP-0011 | outline 5 — §6.4 *Reporting recommendations*, Table 6 | reporting checklist; code at github.com/hantingsuo/eeg-generalization-research |
| PAP-0005 | §4.4 *Implementation Details* (S2 md L307) | stratified and adaptive normalization under LOSO |
| PAP-0310 | outline 3 — §III-A *Setting up* | every stated BiHDM training hyperparameter |

Section ids are the arXiv server's outline ids; where its outline mislabels a section
(PAP-0017's whole body sits under outline 7 "reference"; PAP-0380's SEED results under 6.1
"DEAP"), the paper's own heading is given. S2-read papers carry the heading plus the markdown
line of `.semantic_scholar_mcp/artifacts/markdown/…`.

## 9. Gate 3 and Gate 4 — the real result

**Gate 3: PASS**, now including *canon accounted for (122/122; rule-only exclusions or
missing: 0)*.

**Gate 4: PASS** over the real pool — PRISMA covers the harvest (532 ≥ 418); a card exists
for every included paper; PRISMA balances (532 − 111 = 421); every exclusion carries a
code; every included row is tiered; T1 bounded at 15; and *all included have arXiv or DOI
(0 unresolved; 3 under recorded override ADR-005)*.

**The override, stated in full.** Four readmitted canon-lineage papers carry no DOI or arXiv
id. S2 was re-queried by REST (after three HTTP 429s) and the arXiv Title Bridge tried (one
0-hit, two timeouts). The gate's predicate was **not** loosened. A recorded override covers
only papers S2 resolves to a CorpusId *plus* a DBLP or MAG id, because some venues (IJCAI,
CogSci) issue no DOIs: Zheng & Lu 2016 (`PAP-0313`), the 2007 visual/auditory-stimuli paper
(`PAP-0352`), and a CogSci 2025 paper (`PAP-0406`). The fourth, with a CorpusId alone and
no venue, was excluded as UNRESOLVABLE (`PAP-0327`). The renderer accepts an override only
for named ids and only while the ADR exists, and prints it in the predicate label.

Earlier fixes still stand: `batch_get_papers` returns no abstract and `external_ids: {}`,
so both come from REST; and PR-PL's preprint and journal titles (Jaccard 0.737) were
merged by hand as a duplicate.

## 10. What is NOT done — read this before trusting anything above

- **Gate 5 is BLOCKED.** Seven T1 cards have no full text reachable from this machine and are
  marked `blocked-needs-manual-fetch`. **None was filled from its abstract.** Fetch these by
  hand (a PDF placed anywhere readable is enough to finish the card):

  | Card | Paper | DOI | Why blocked |
  |---|---|---|---|
  | PAP-0014 | Kapoor & Narayanan, *Leakage and the reproducibility crisis…* | `10.1016/j.patter.2023.100804` | S2: cell.com HTTP 403 |
  | PAP-0007 | Rosenblatt et al., *Data leakage inflates prediction performance in connectome-based ML models* | `10.1038/s41467-024-46150-w` | S2: JavaScript-wall page |
  | PAP-0013 | Shim et al., *Inflated prediction accuracy of neuropsychiatric biomarkers…* | `10.1038/s41598-021-87157-3` | S2: JavaScript-wall page (retried) |
  | PAP-0012 | Tegenaw et al., *Generalization or mirage?…* | `10.1186/s13040-025-00516-y` | S2: JavaScript-wall page |
  | PAP-0009 | Song et al., DGCNN | `10.1109/TAFFC.2018.2817622` | S2: no open-access PDF |
  | PAP-0016 | *Multisource Transfer Learning for Cross-Subject EEG Emotion Recognition* | `10.1109/TCYB.2019.2904052` | S2: no open-access PDF |
  | PAP-0008 | *Domain Adaptation for EEG Emotion Recognition Based on Latent Representation Similarity* | `10.1109/TCDS.2019.2949306` | S2: no open-access PDF |

  For all seven, the S2 REST record carries no arXiv id, and the arXiv Title Bridge could not
  run (arXiv timed out). Four are open-access journals whose PDFs S2's fetcher could not
  retrieve — a browser can.
- **Also blocked, outside T1:** Zheng & Lu 2015 (`PAP-0312`, `10.1109/TAMD.2015.2431497`),
  Zheng & Lu 2016 (`PAP-0313`, IJCAI 2016 pp. 2732–2738, no DOI), cross-subject DAN
  (`PAP-0311`, `10.1007/978-3-030-04221-9_36`), BiDANN (`PAP-0004`,
  `10.1109/TAFFC.2018.2885474`), EmotionMeter (`PAP-0366`, `10.1109/TCYB.2018.2797176`),
  DREAMER (`PAP-0345`, `10.1109/JBHI.2017.2688239`; an accepted manuscript is listed on the
  UWS repository page). **Zheng & Lu 2016 is the first T1 promotion candidate once read.**
- **25 T2 cards are thin.** 18 have arXiv ids; `get_abstract` could not run because arXiv
  was down. 7 have neither an S2 abstract nor an arXiv id. The 66 covered T2 cards are
  abstract-level only — verbatim sentences, labelled REPORTED — and settle nothing about
  protocol.
- **Architecture-arm evidence is 3 papers.** "No anchor ties LOSO to an independent inner
  split" is VERIFIED for RGNN, BiHDM and CLISA only; DGCNN — the lineage root — is blocked.
- **The strongest verified result (PAP-0017's ranking reversal) is not in the affect domain,**
  and PAP-0011's +10-point checkpoint effect is on one architecture under a
  subject-*dependent* protocol. Transfer to SEED-family LOSO is INFERRED.
- **PAP-0011 is a July 2026 preprint** with no citations yet.
- **Still open from earlier runs:** 98 `protocol_unverified` / 149 `dataset_unverified`
  flags on unread cards; 6 NOABSTRACT rows; the stale Gate 3 seeds predicate; the unscreened
  reference pool and citation backlog; no S2 API key for the C36 novelty check.
- **`check_alerts` timed out** at session start; arXiv returned HTTP 429 twice and timed out
  five more times.
- **Do not re-run `probes/triage_cards.py`** without porting Read state (ADR-006).
- **`research/` and `.semantic_scholar_mcp/` are untracked in git.**

## 11. Next step

1. **Fetch the seven T1 PDFs in §10 by hand**, then finish each card from the text with
   ≥3 quotes and a limitation. DGCNN first: it is the lineage root and the most cited anchor.
2. When arXiv answers again: run `get_abstract` for the 18 thin T2 cards with arXiv ids, and
   retry the Title Bridge for the seven blocked T1 papers.
3. Read Zheng & Lu 2016 and decide its T1 promotion (and who leaves T1 if it is promoted).
4. Only when Gate 5 passes: Synthesise (phase 6) — reconcile LOSO rows into
   `benchmarks.json` with the model-selection regime as a comparability column (CTR-006),
   which is the column this inquiry exists to add.
