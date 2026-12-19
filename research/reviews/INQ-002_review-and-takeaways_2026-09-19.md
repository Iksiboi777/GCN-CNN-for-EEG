# INQ-002 — review and takeaways: functional-connectivity graphs against the geometric prior

**Status of this file:** opinionated companion to `reports/fc-graphs-vs-geometric-prior_2026-09-19.md`. Where it
disagrees with `research/board.json`, `board.json` wins. Claim ids (`RD-xxxx-nn`) are verified quotes on the T1
cards; tiers are VERIFIED / REPORTED / INFERRED.

## 1. The answer in three sentences

**No, not as far as the read literature shows.** The one clean leave-one-subject-out contrast in the pool, RGNN's Table
III on SEED, has distance initialisation 0.9 to 1.7 points *ahead* of correlation and coherence initialisation, inside
one across-subject SD; the large gains reported elsewhere come from protocols where test windows share recordings with
training, or from comparators that are not a geometric prior. **Objective O-4's premise also needs correcting:** RGNN
is a distance graph, Progressive GCN's "functional" graph is a learned map of DE features, and the claim that FC
"directly targets" the neutral↔negative confusion is a hypothesis with no measurement behind it in the pool.

## 2. Reading map

Section ids for arXiv papers come from `get_paper_outline`; for open-access papers read through `get_paper_fulltext`
the id is the paper's own section number or heading title (no outline tool exists there). Unread papers are named as
unread.

**A. To understand the topic**

| # | Paper (id) | Section | Why this section | Tier |
|---|---|---|---|---|
| 1 | Graph-based emotion-recognition survey (PAP-0437, 2408.06027) | 6 "Edge Computation"; 6.1 | the taxonomy of prior, signal-correlation and learned edges | T1 read |
| 2 | RGNN (PAP-0001, 1907.07835) | 5.1 | what a distance-prior adjacency with hemispheric pairs is | T1 read |
| 3 | Progressive GCN (PAP-0433, 2112.09069) | 4.1 | why its "functional" graph is a learned map | T1 read |
| 4 | Wu/Zheng/Lu 2020 (PAP-0430, 2004.01973) | 5.2 | how signal-level FC is built for emotion | T1 read |
| 5 | Srinivasan 2007 (PAP-0425) | "Abstract"; "Discussion/Summary" | volume conduction inflates coherence between close electrodes | T1 read |
| 6 | Vinck 2011 (PAP-0797) | "The weighted phase-lag index" | what wPLI adds, and the small-sample bias | T1 read |

**B. To understand the conclusion**

| # | Paper (id) | Section | The load it bears | Quote anchor |
|---|---|---|---|---|
| 1 | RGNN (PAP-0001) | 8.1, Table III | the only clean LOSO FC-init against distance-init contrast; if wrong, "no advantage" becomes "no evidence" | RD-0001-04, -05 |
| 2 | Progressive GCN (PAP-0433) | outline id 8 (Table III) | static-only against dynamic-only: less accuracy, much less spread | RD-0433-09, -10, -12 |
| 3 | Neuro-HGLN (PAP-0385, 2601.10525) | 10.1, 6.2 | its geometry ablation removes a loss, not the prior graph | RD-2601-10, -11 |
| 4 | Moon 2020, Jang 2019 (PAP-0427, PAP-0426) | Moon outline ids 4 and 6; Jang id 7 | the large margins the answer discounts | RD-0427-04, RD-0426-12 |
| 5 | Wu 2020 (PAP-0430) | 6.4 | the only mechanism for the neutral↔negative hypothesis | RD-0430-15 |
| 6 | `logs/contradictions.md` | CTR-010 to CTR-015 | every disagreement, with its reconciliation | in the log |

**C. To implement something from it**

| # | Paper (id) | Section | What you get | Already in this repo? |
|---|---|---|---|---|
| 1 | RGNN (PAP-0001) | 5.1, Eq. 9-10 | weighted inverse-square distance plus nine left-right pairs | no; `graph/construction.py:14-55` is binary k-NN |
| 2 | Neuro-HGLN (PAP-0385) | 6.2, Eq. 1-3 | Gaussian prior refined by learned `P, Q, b` | no |
| 3 | Progressive GCN (PAP-0433) | 4.1 | per-sample learned graph from DE | partly: `models/adaptive_dgcnn.py:95-98` |
| 4 | SOGNN (PAP-0035) | 2.2 | per-sample adjacency, top-k | no |
| 5 | Wu 2020 (PAP-0430) | 5.2, 5.3 | signal Pearson and coherence networks, critical subnetwork | no; needs the signal |
| 6 | Vinck 2011 (PAP-0797) | "Definition of debiased estimator of the squared WPLI" | wPLI with a small-sample correction | no; needs the signal |
| 7 | P-GCNN (PAP-0432), Li 2019 (PAP-0348), Khazaei 2021 (PAP-0434) | **unread**, no section id | the FC-based emotion-recognition recipes the question most needs | no; abstract-only |

## 3. The revelations

**R1 — RGNN is not an FC graph. [VERIFIED; surprising to this project, not to the field.]** RGNN's paper states an
inverse-square distance initialisation and a hand-picked list of nine hemispheric pairs (RD-0001-01, -02); the survey
independently lists it as a distance-prior edge (RD-2408-02). The O-4 row cites it (with Progressive GCN) as the SEED cross-subject precedent for an FC-graph objective. *Surprising to me:*
that the objective ladder carried this unverified; the brief was right to ask.

**R2 — the evidence for "FC beats geometry" mostly compares FC with something else. [VERIFIED quotes, INFERRED reading; surprising to the field.]**
Jang's baseline for a learned graph is a complete graph (RD-0426-10); Multilayer-GTCN's "physical proximity" layer is
a complete graph "without relying on electrode geometry" (RD-0428-02); Moon compares three FC estimators with one
another; Neuro-HGLN's "w/o Geo" removes a distance loss (RD-2601-10). Each is a real result. None is FC against a geometric
prior.

**R3 — the one contrast that is, favours geometry slightly. [VERIFIED values; INFERRED reading; the size is not
surprising, the scarcity is.]** RGNN Table III, LOSO on SEED (RD-0001-05): distance 85.30, correlation 84.41,
coherence 84.02. The gap is smaller than the SD (6.7 to 7.1). In the same table, on SEED removing NodeDAT (target access) costs 3.38 points, more than
any graph-structure change (largest: removing the global connection, 2.88); on SEED-IV it costs 2.19, less than removing the global
connection (2.71) (RD-0001-06, -17; INQ-001's CTR-009 update states the SEED result as general, which SEED-IV does not bear out).

**R4 — the FC term is one word for five objects. [VERIFIED quotes; INFERRED grouping.]** CTR-012. A reader who sees
"functional connectivity graph" cannot tell whether coupling was estimated from a signal, correlated across features,
learned, hard-coded, or reshaped from a distance matrix.

**R5 — a claimed subject-independent 98.24% is not a LOSO number. [VERIFIED description; INFERRED leak.]** Multilayer-GTCN
says "subject-independent" (RD-0428-05), evaluates by 5-fold stratified cross-validation (RD-0428-06) and reports
accuracy for 12 of 15 subjects above 97% (RD-0428-14). Leave it out of any cross-subject discussion (CTR-014).

**R6 — three papers, three PGCN numbers. [VERIFIED.]** 69.44, 71.3 and 76.96 on SEED-IV LOSO (CTR-011). Later papers'
baseline rows are cited or reproduced with no per-row provenance; none is used here.

**R7 — the volume-conduction literature and the emotion-graph literature do not cite each other. [VERIFIED zero hits.]**
0 body hits for volume conduction, leakage or zero-lag in nine emotion-graph papers; the two methodology papers
(Srinivasan, Vinck) have no emotion data; the survey argues field spread is a reason to prefer correlation edges
(CTR-013).

**R8 — the screen excluded a seed paper, and the rule was the cause. [VERIFIED.]** Vinck 2011 is an INQ-002 seed and
was excluded `NOABSTRACT` (a rule that means "not retrieved"). A Consensus hit gave the abstract and it was
reinstated and read (`ADR-019` D4). *Surprising to me*; the canon predicate counted it as accounted for.

## 4. What the literature did not consider

Full evidence and gap types are in the report (§9). The shape of the hole:

1. FC and geometric adjacency are almost never on one leak-free LOSO pipeline (1 of 13 read papers, and its FC source is unstated).
2. Where the graph was estimated (per sample, per subject-session, group template, with or without the held-out subject) is never ablated (0 of 13).
3. Volume conduction and window length are absent from the emotion-graph papers (0 hits in nine full texts) and the
   methodology papers contain no emotion data.
4. No per-class comparison of graph types on SEED (0 of 13 read; abstract sweep of 428 finds none).
5. One term, five objects.

## 5. The setbacks

- **Seven pinned T1 papers could not be read.** The cost is concrete: **the three A1 papers on FC-based emotion
  recognition (P-GCNN, Li 2019, Khazaei 2021) are abstract-only**, so what the field says about PLV and Pearson graphs
  on SEED is known here from abstracts and from Wu 2020 and Moon 2020, neither of which is cross-subject. Two epoch-length papers
  (Fraschini 2016, Basti 2022) are also unread, so the 1 s against 4 s question has no read evidence. Causes: an IEEE PDF
  blocked with HTTP 418, closed access, a landing page returned in place of the article, IOP PDFs the converter could
  not open (`ADR-016`).
- **No S2 API key.** `search_snippets` returned E3001 every time; `search_papers` hit E3001 again at the end. The
  kill-check on all four RQs is at title and abstract level, and an ablation buried in an abstract-only paper would be
  missed.
- **Consensus is exhausted until 1 October** (3 of 3 monthly searches spent at Interrogate); every one of the 30 hits was
  already in the pool, which supports saturation but leaves no budget to re-check.
- **Gate 4 was passed under an override** for 175 T3 rows without a DOI or arXiv id (`ADR-015` D7): no T3 row may be cited.
- **Only 13 of 141 T1+T2 papers were read in full.** The per-class sweep, the cluster counts and the novelty checks
  lean on abstracts for the rest.
- **A heredoc-escaping bug** twice wrote a backspace character into regexes and silently dropped a T1 pin; caught only
  because the tiering script asserts every pin matches. A **substring bug** (`graph` inside *electroencephalography*)
  inflated the included count by 17 before the word-boundary fix.
- **INQ-001's RGNN card** records `code_url: none-found` although the paper states a repository; INQ-001 is closed and
  is not edited.

## 6. What I take away

### Code (file:line, what changes, what to verify)

All lines are the working tree on 2026-09-19 (uncommitted changes in `config.py`, `train.py`, `engine.py`).

| Target | What changes | Verify after |
|---|---|---|
| `src/eeg_gnn/graph/construction.py:14-55` | Add weighted builders beside the binary k-NN: (a) `A_ij = min(1, delta / d_ij^2)` plus the nine pairs (RGNN Eq. 9-10), returning `edge_index` and `edge_weight`, reusing `dists` (`:42`); keep the current output as the default | the k-NN arm reproduces the current `edge_index` exactly; channel order matches `STANDARD_CH_NAMES` (`:6`); **no channel takes the `[0, 0, 0]` fallback at `:33-34`** (a channel placed at the origin gets meaningless distances; the code only prints a warning) |
| `src/eeg_gnn/models/gcn_de.py:90, :142` | `GCNConv(...)` is built and called as `conv(x, edge_index)` with no `edge_weight`, so any weighted graph is silently binarised; pass `edge_weight` | perturbing one edge weight changes the output; a binary graph gives the old output |
| `src/eeg_gnn/models/registry.py:75-87` | `to_dense_adj(base_edge_index, ...)` builds `static_adj` with no `edge_attr`, so weights are lost for `Adaptive_DGCNN`; pass the weights | `static_adj` entries lie in [0, 1] and the matrix is symmetric |
| `src/eeg_gnn/models/adaptive_dgcnn.py:56, :97-98` | `learnable_alpha` (init 0.5) mixes `static_adj` and the learned adjacency: log `sigmoid(alpha)` per fold as a diagnostic of how much the model relies on the prior (arm (c) of RQ-201) | final alpha against init, aggregated over folds, no per-subject rows leave the machine |
| `src/eeg_gnn/training/engine.py:67, :126` | One shared `base_edge_index` is tiled per batch with offsets; tile `edge_weight` the same way. Per-sample graphs would need per-sample edge tensors, which this design cannot hold; per-sample FC estimates (unlike learned graphs) cannot be built from DE alone in any case | batch output with all-ones weights equals the current output |
| `src/eeg_gnn/train.py:456` and `:280-303` | `base_edge_index` is built once and shared with every LOSO fold (`share_memory_` at `:295`, passed at `:303`); a training-subjects-only template (RQ-201 arm b, RQ-202) must be built per held-out subject inside the fold | an assertion that fold `s`'s template used no data of subject `s`; a null template (random symmetric weights at the same density) as a control |
| `src/eeg_gnn/config.py:74` | `knn_k = 5`: add a k-sweep (3, 5, 8, 10) as the **geometric-density null** for RQ-201: if changing `k` moves accuracy as much as an FC arm, graph type is not the axis | the k-sweep spread against the 3-seed spread |
| `src/eeg_gnn/data/seed.py:152-154` | `groupwise_zscore` fits each `(subject, session)` with its own statistics, including the held-out subject's. RQ-201 and RQ-202 need normalisation fitted on training subjects only, or the arms must be reported as transductive | reproduce Attempt_170 (78.54 ± 6.43) under the old setting first, then rerun with the change |

### Reporting

| Number or sentence | What is wrong with it now | What it must say |
|---|---|---|
| "F1 floor ≈ 0.62", positive ≈ 0.92 (`PROJECT-STATE.md` §3–§4) | pre-fix, stale | Attempt_170 LOSO: negative 0.73, neutral 0.74, positive 0.89; Session-Holdout Attempt_168: 0.78 / 0.81 / 0.90. **Corrected in `PROJECT-STATE.md` in this run** |
| RGNN as an FC-graph precedent | it is a distance prior with hemispheric pairs | say so; **corrected in the O-4 row** |
| "FC directly targets neutral↔negative" | no measurement behind it | "hypothesis, tested by RQ-203" |
| Any FC-graph number this repo produces | would inherit 15 undefined traps | carry all 15, including estimation scope, selection regime, target access, and the label "transductive-normalised, offline" until `seed.py:152-154` changes |
| "Static physical prior transfers best; learning buys stability" (thesis headline) | rests on a comparison across architectures under a shared defect; the closest published evidence (PGCN static branch) is confounded with capacity | keep the sentence as the claim under test; RQ-201 tests it inside one pipeline |

### Research design

| Inquiry | Assumption it can no longer make | What to do instead |
|---|---|---|
| O-4 (this inquiry) | that PLV or coherence graphs are "replace/augment k-NN" swaps that DE features can serve | split it: DE-based graphs (RQ-201 to RQ-203) need no new data; phase-based FC (PLV, coherence, PLI, wPLI, iCOH) needs the preprocessed EEG (RQ-204) |
| O-4 → O-6 | the ladder lists O-4 as a dependency of foundation pre-training | O-6 should not assume an FC adjacency helps; RQ-201 decides |
| O-1 and INQ-001 (RQ-005) | that normalisation can stay as is for graph comparisons | fix or report; RQ-202's scope contrast has the same mechanism as RQ-005's |
| Participant data | that per-class results can be inspected per subject | aggregate confusion counts over the 15 held-out subjects only; no per-subject row or trace enters a transcript (the repository's data-handling rules) |

### Decisions for you (not made here)

1. **Which FC variants, and whether to download the preprocessed EEG.** Buildable from the DE features on disk: distance
   priors (unweighted and weighted, with hemispheric pairs), learned adjacencies, and a **DE-series correlation or
   mutual-information graph** at the scope of a trial, subject-session, subject or group (not per 1 s sample: one window
   gives one DE value per channel and band). *Not* buildable: PLV, coherence, PLI, wPLI and imaginary coherence, which
   need the signal, and any volume-conduction control. Staying on DE tests RQ-201 to RQ-203 with an amplitude-correlation
   graph that is not the objective's PLV or coherence; downloading the SEED preprocessed EEG makes RQ-204 and phase-based
   arms possible. Two cautions: the preprocessed EEG is participant-derived signal, so under the repository's data-handling rules it can only be
   processed by scripts whose outputs are aggregates, never viewed; and whether it is covered by the licence that gave you
   the DE features is UNVERIFIED here.
2. **Hand-fetch five PDFs to `research/sources/manual-fetch/`** (gitignored): P-GCNN, Li 2019, Khazaei 2021, Fraschini 2016,
   Basti 2022. They would turn the A1 and A3 arms from abstract-only into read evidence and could kill or sharpen RQ-201
   and RQ-204.
3. **Whether to fix `seed.py:152-154` before the graph experiments** or to run them as transductive and say so.

## 7. What this means for the project's other inquiries

- **INQ-001.** Its RQ-005 (causal against full-session per-subject normalisation) is a precondition for RQ-201 and
  RQ-202 here, and RQ-202's scope contrast is the same mechanism applied to the graph. RGNN's own ablation
  shows target access (NodeDAT) costing more than any graph-structure change on SEED but less on SEED-IV (R3), which is
  support for INQ-001's RQ-004 on one dataset only and a reason to expect RQ-201's effect to be small. INQ-001's CTR-009 update
  states the SEED result without the SEED-IV caveat; INQ-001 is closed and the log is not edited. INQ-001's card for RGNN has a wrong repro field, noted and uncorrected.
- **Objective O-6 (foundation pre-training).** It lists O-4 as a dependency; this review says the dependency is on the
  outcome of RQ-201, not on FC graphs as such.

## 8. Confidence statement

The central claim (no evidence, in what was read, that an FC adjacency beats a geometric prior under LOSO on SEED) would be
wrong if any of the following is true, and each is currently unchecked: a paper among the seven unread, or among the 128
abstract-only ones, isolates FC against geometry under a clean protocol with a large effect; RGNN's FC initialisation was
estimated from the signal with a better estimator or window than a differently-set correlation would give, so its
0.9 to 1.7 points understates FC; or the gap survives more seeds and reverses. What is in the way: no S2 key
(`search_snippets`, `search_papers`), an exhausted Consensus quota, five PDFs behind publishers, and 13 of 141 papers read
in full. The corrections to O-4's premise (R1, R2, R4) do not depend on any of these; they rest on quotes from the
papers themselves.
