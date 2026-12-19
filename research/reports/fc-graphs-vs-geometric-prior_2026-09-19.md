# Do functional-connectivity graphs beat the geometric prior under subject-disjoint LOSO? — INQ-002 run report

**Status of this file:** provenance report, one per inquiry per run date. Where it disagrees with
`research/board.json`, **`board.json` wins** and this file is stale. Regenerate the gate lines with
`python research/build_board.py`.

## 1. Header

| Field | Value |
|---|---|
| Inquiry | `INQ-002` |
| Project | `gcn-cnn-eeg` (MSc thesis, EEG emotion recognition, SEED family) |
| Objective served | `O-4` in `research/PROJECT-STATE.md` §5 (functional-connectivity graphs) |
| Report date | 2026-09-19 |
| Runs covered | Frame, Harvest, Expand, Triage, Read, Extract, Synthesise, Interrogate — one continuous session (`ADR-013` to `ADR-019`) |
| Phase | 8 (Interrogate → Ship). Literature phase ends here; the RQs are experiments on this repo |
| Gates 1–8 | All pass in `build_board.py`. **Gate 4 passes under a recorded override** (175 T3 rows carry an S2 id and no DOI or arXiv id, `ADR-015` D7). No other gate is overridden |
| INQ-001 | Untouched: closed at phase 8 (`ADR-012`); its 424 cards hash to `edb2e1d35bf65b18` before and after; its `CTR-001`–`CTR-009` are byte-identical |

**Question, as sharpened at Frame (`ADR-013`):** under subject-disjoint leave-one-subject-out (LOSO)
on SEED-family data, does a functional-connectivity (FC) adjacency (PLV, coherence, PLI/wPLI, imaginary
coherence) improve cross-subject accuracy, and neutral-versus-negative separation, over (a) the geometric
k-NN prior and (b) a learned adjacency; and does the answer depend on where the graph was estimated (per
sample, per subject-session, group template)?

**One-line honest status:** the literature as read does **not** show that an FC adjacency beats a
geometric prior under LOSO on SEED. The one clean contrast (RGNN, Table III) has distance initialisation
ahead of FC initialisation by 0.9 to 1.7 points, inside one SD. Only **13 papers were read in full**; 128 are
abstract-only; **seven pinned papers, including the three A1 papers on FC-based emotion recognition (P-GCNN, Li 2019,
Khazaei 2021), could not be read** (§11).

## 2. Where everything is

```
research/
  PROJECT-STATE.md              O-4 row now points at INQ-002 and carries the premise correction (§5, §6)
  NEXT-STEPS.md                 INQ-002 section: decisions waiting, what each RQ needs
  board.json / board.html       INQ-002 entry (per-inquiry `paths`, ADR-013); generated view: build_board.py
  build_board.py                per-inquiry paths + card overlays added; INQ-001 output verified byte-identical
  reports/fc-graphs-vs-geometric-prior_2026-09-19.md          this file
  reviews/INQ-002_review-and-takeaways_2026-09-19.md          what to change in the repo
  bib/inq-002-fc-graphs.bib     141 entries (13 T1, 128 T2), resolved identifiers only
  vocab/inq-002-fc-graphs.json  10 synonyms, method terms, adjacent-excluded terms
  logs/decisions/ADR-013 .. ADR-019      frame, harvest+expand, triage, read, extract, synthesise, interrogate
  logs/contradictions.md        INQ-001's CTR-001..009 untouched; INQ-002 appends CTR-010..015
  logs/harvest/inq-002/         RAW candidate rows per server (837 unique) and Expand rows: NOT paper cards
  logs/triage/inq-002/          population.json, screen ledger (987 rows), hand-review.json (41), tiers.json
  logs/inq-002/                 read/ (one record per T1 paper), benchmarks.json, benchmark-pairs.json,
                                fc-source-feasibility.json, rqs.json, pool-reuse-scan.json
  papers/PAP-0425 .. PAP-0797   373 new INQ-002 cards; papers/inq-002/ holds INQ-002's view (tier, card,
                                quotes) of 55 cards shared with INQ-001, which are never modified
  probes/inq002_*.py            harvest, expand, population, screen, tier, cards, read_apply, swap, extract,
                                synthesise, reinstate, rqs, bib
```

**The harvested candidate rows are not paper cards.** `logs/harvest/inq-002/raw-2026-09-19.json` holds the
837 unique candidates; a row becomes a card only when Triage writes it. 987 rows were screened; 428 became
included cards (373 new, 55 attached from INQ-001).

## 3. What the run established (VERIFIED counts)

| Stage | Result |
|---|---|
| Harvest | 36 queries, **837 unique** candidates after title-normalised dedupe (S2 779 / Consensus 67 / arXiv 57 before overlap); 17 surveys; all 10 synonyms swept on all 3 servers |
| Expand | 4 rounds; new-rate series `0.473 → 0.167 → 0.273 → 0.000`; co-citation canon 32; the last round added nothing |
| Screen | 987 screened (837 harvest + 150 relevance-filtered Expand titles); **428 included**, 559 excluded: SCOPE 427 · NOABSTRACT 112 · MODALITY 8 · DATASET 7 · PROTOCOL 4 · DUPLICATE 1. `987 − 559 = 428`. 1,178 further Expand rows failed the relevance filter and are recorded as identified-not-screened |
| Pool reuse | INQ-001's 424 cards supplied 55 of the 428 included papers (12.9%) before any new card was made |
| Tiers | **T1 13 · T2 128 · T3 287**. T1 by question arm: A1 (FC construction) 3, A2 (graph type within one pipeline) 7, A3 (estimation methodology) 3 |
| Identifiers | All 141 T1 and T2 papers carry a DOI or arXiv id. 175 T3 rows carry an S2 id only (override) |
| Read | 13 T1 papers read from full text; **179 quotes, each machine-matched against the local source text**, with the section id derived from the outline offset, not typed |
| Extract | 33 measurements from 10 papers, 12 within-paper contrasts (10 comparable), **0 of 474 cross-paper pairs comparable (0 of 232 SEED-family pairs)** |
| Synthesise | 6 clusters over 141 T1+T2 papers; 6 contradictions (CTR-010 to CTR-015) |
| Interrogate | 4 RQs; kill-check at title/abstract level; bibliography 141 entries |

Two tool-surface facts changed how this run was done (details in `research/TOOLS.md`):
`batch_get_papers` now returns abstracts (the note there said it did not) but `external_ids` is still `{}`,
and `get_paper_fulltext` returns a publisher landing page, not the article, for some open-access records.

## 4. Findings

Tiers: **VERIFIED** = fetched and quote-matched this session; **REPORTED** = abstract only or a secondary
source; **INFERRED** = arithmetic or reasoning on verified values. Claim ids (`RD-xxxx-nn`) are quotes on the
T1 cards.

**F1 — RGNN's adjacency is distance-based, not FC. [VERIFIED, twice]** The adjacency is initialised as
`A_ij = min(1, delta / d_ij^2)` from 3D electrode coordinates, plus nine left-right global pairs chosen from prior
work on hemispheric asymmetry, then learned (RD-0001-01, -02, -03; RGNN §5.1). The graph-based survey lists RGNN
as a physical-distance prior edge (RD-2408-02, outline id 6.1). The O-4 row offers RGNN and Progressive GCN as the SEED
cross-subject precedent for an FC-graph objective; neither uses an estimated FC graph. Corrected in `PROJECT-STATE.md`.

**F2 — "Progressive GCN 2021" is arXiv 2112.09069, and its "functional connectivity" graph is not FC. [VERIFIED]**
The dynamic graph is `ReLU[(PX + B)Q]`, a learned linear map of the DE features of the sample (RD-0433-02, -03).
It is not PAP-0292 (Pyramidal GCN). Neuro-HGLN applies the same construction to a distance prior; in that form
it has no input-dependent term, so it is a learned static matrix (RD-2601-02).

**F3 — the only clean LOSO contrast on SEED finds distance initialisation at least as good as FC initialisation.
[VERIFIED values, INFERRED reading]** RGNN Table III (RD-0001-04, -05): distance 85.30 (SD 6.72), correlation
84.41, coherence 84.02, random 83.57; SEED-IV 73.84, 72.73, 72.26, 71.78. The gaps are 0.9 to 1.7 (SEED) and 1.1
to 2.1 (SEED-IV) points against SDs of 6.7 to 8.6. Every arm is trained end to end and every LOSO row uses NodeDAT
on unlabelled test-subject data (RD-0001-10, -11); the signal and window of the FC initialisation are UNSTATED;
one run, no significance test.

**F4 — large FC and learned-graph wins sit under protocols that cannot support a cross-subject claim.
[VERIFIED quotes, INFERRED reading]**

| Paper | Contrast | Why it does not transfer |
|---|---|---|
| Jang 2019 (PAP-0426) | learned graph 73.5 vs complete graph 56.6 | 40-way video identity on DEAP; test windows from the same recordings (RD-0426-03, -04, -12) |
| Moon 2020 (PAP-0427) | PLV 80.73, PCC 71.96, TE 65.06; connectivity-derived ordering +6.63 | 40-way video identity; random 80/10/10 split over overlapping segments (RD-0427-04, -06); compares FC estimators, not against a distance graph |
| Multilayer-GTCN (PAP-0428) | removing Pearson-FC −3.50, removing the "physical" layer −5.73 (SEED) | claimed subject-independent, evaluated by 5-fold stratified CV with per-subject accuracies (RD-0428-05, -06, -14); the "physical proximity" layer is a complete graph without electrode geometry (RD-0428-02) |
| Wu 2020 (PAP-0430) | Pearson 74.05 vs coherence 71.89 (SEED-V, strength feature) | subject-dependent (RD-0430-08) |

**F5 — the static branch reproduces the thesis pattern in miniature, confounded with capacity. [VERIFIED]**
Progressive GCN, SEED-IV LOSO: static-only 48.84/2.80, dynamic-only 55.90/12.28 (RD-0433-09, -10, -12). Static is 7
points lower with a 4.4× smaller SD, which is "a static prior transfers with less spread"; each ablation removes a
whole branch, and the dynamic branch is not FC.

**F6 — no read paper reports per-class results for an FC and a non-FC graph on one pipeline. [VERIFIED for 13 read
papers; REPORTED for the pool]** Per-class results exist for one graph type at a time (RGNN, PGCN, SOGNN,
Wu 2020, Multilayer-GTCN). An abstract-level sweep of the 428 included abstracts finds 19 T2 rows that state a
per-class, F1 or confusion result, 5 of which name neutral or negative; none is an FC-versus-non-FC comparison in
its own words. "FC directly targets neutral-versus-negative" is an untested hypothesis. Wu 2020 gives one
mechanism: the FC patterns of sad and neutral are similar, matching their confusion (RD-0430-15), in a
subject-dependent SEED-V setting.

**F7 — volume conduction is a documented confound of coherence-type FC, and the emotion-graph papers do not
discuss it. [VERIFIED]** Srinivasan 2007: coherence is inflated for electrodes closer than about 10 cm at all
frequencies, affecting about 60% of pairs (RD-0425-01, -02, -07). Vinck 2011: coherence and PLV can be spuriously
inflated, the imaginary-part indices are insensitive to volume conduction of independent sources, and the direct
PLI and ImC-magnitude estimators are positively biased in small samples (RD-0797-01, -02, -04, -05). A five-metric
pilot ranks imaginary coherence first (RD-2606-01, five subjects, not emotion). A full-text scan finds 0 body hits
for volume conduction, leakage or zero-lag in RGNN, PGCN, Wu 2020, Jang 2019, Neuro-HGLN, FreqDGT, SOGNN,
Multilayer-GTCN and the survey; Moon 2020 has one, a reference-list title. The survey argues the opposite, that
field spread justifies correlation edges (RD-2408-04, -05; CTR-013).

**F8 — "functional connectivity" names five different objects. [VERIFIED quotes, INFERRED grouping]** Signal-level
coupling (Wu, Moon, the FC benchmark); correlation between feature dimensions (Multilayer-GTCN, SOGNN's comparison
graphs); a learned map of features (PGCN); a fixed list of hemispheric pairs (RGNN); a learned static matrix over a
distance prior (Neuro-HGLN). CTR-012.

**F9 — no read paper ablates where the graph was estimated. [VERIFIED for 13 read papers]** The 15th trap,
GRAPH-CONSTRUCTION SCOPE, is stated for every paper that builds a group template only as "training sets of all
subjects" (Wu, RD-0430-05) or "computed from the training dataset" (RGNN, RD-0001-04); Multilayer-GTCN does not say
(RD-0428-04). None varies it.

**F10 — comparability. [VERIFIED counts]** 0 of 474 cross-paper measurement pairs (0 of 232 on the SEED family) are
comparable on the 15 traps. Across the 10 papers with measurements, normalisation is UNSTATED in 8, sessions in 9,
LDS in 6, selection regime in 3 (RGNN, PGCN, Neuro-HGLN), target access in 3. Three papers print three different
PGCN SEED-IV LOSO numbers (69.44, 71.3, 76.96; CTR-011).

**F11 — what is buildable from the DE features on disk. [VERIFIED source facts, INFERRED for the shape argument]**
Of the 10 read papers that build a graph, 6 can be rebuilt from DE features and 4 need the signal. PLV, PLI, wPLI,
coherence and imaginary coherence need the preprocessed EEG, which is not on disk. A per-sample FC estimate cannot be
built from one 1 s DE window (one value per channel and band); it needs a multi-frame context
(`logs/inq-002/fc-source-feasibility.json`).

**F12 — this repo's baseline, and a correction. [VERIFIED as recorded from this repo's runs on 2026-09-19]**
GCN_DE_1s, LOSO, full-session normalisation (transductive-normalised, offline), loss-selected checkpoint,
Attempt_170: **78.54 ± 6.43 (SD across 15 subjects)**; per-class F1 negative 0.73, neutral 0.74, positive 0.89;
dominant errors neutral→negative (12,567 samples) and negative→neutral (8,985). Session-Holdout Attempt_168: 83%,
F1 0.78 / 0.81 / 0.90. The "F1 ≈ 0.62 floor" in `PROJECT-STATE.md` §3–§4 is pre-fix and stale; corrected there.

**F13 — one included paper has text that should keep it out of evidence use. [VERIFIED text, INFERRED cause]**
CDA-GAF (DOI `10.54392/bsr2513`) carries tortured phrases ("Graff meditation network" for a graph attention
network) and gives SEED figures with no protocol detail. It stays in the pool as T2 abstract-only (`ADR-016` D5).

## 5. Reading map

Section ids for arXiv papers are the ids returned by `get_paper_outline`. For papers read through
`get_paper_fulltext` there is no outline tool, so the id is the paper's own section number or heading title from the
converted text; the card says so (`outline_note`). Where an outline parse merges sections (PGCN, Moon 2020, Jang
2019), the card maps outline ids to paper sections.

**A. To understand the topic** (a path, not a ranking)

| # | Paper (id) | Section | Why this section | Tier |
|---|---|---|---|---|
| 1 | Graph-based emotion-recognition survey (PAP-0437, arXiv 2408.06027) | outline 6 "Edge Computation", 6.1 "Model-Independent Edge" | the taxonomy: prior edge, signal-correlation edge, model-dependent edge | T1 read |
| 2 | RGNN (PAP-0001, arXiv 1907.07835) | 5.1 "Adjacency Matrix in RGNN" | what a distance-prior adjacency with hemispheric pairs actually is | T1 read |
| 3 | Progressive GCN (PAP-0433, arXiv 2112.09069) | 4.1 "Obtaining Dynamic and Static Graph Connections" | the static-versus-"functional" graph, and why the second is a learned map | T1 read |
| 4 | Wu/Zheng/Lu 2020 (PAP-0430, arXiv 2004.01973) | 5.2 "Brain Functional Connectivity Network" | how signal-level FC is built for emotion: metric, window, band | T1 read |
| 5 | Srinivasan 2007 (PAP-0425, PMC copy) | "Abstract" and "Discussion/Summary" (heading titles) | why coherence between close scalp electrodes is inflated | T1 read |
| 6 | Vinck 2011 (PAP-0797, green OA copy) | "The weighted phase-lag index" | what wPLI adds over PLI and imaginary coherence | T1 read |

**B. To understand the conclusion** (the papers the answer rests on)

| # | Paper (id) | Section | The load it bears | Quote anchor |
|---|---|---|---|---|
| 1 | RGNN (PAP-0001) | 8.1 "Ablation Study", Table III | the only clean LOSO contrast of FC-init against distance-init; if wrong, the answer is "no evidence" instead of "no advantage" | RD-0001-04, -05 |
| 2 | Progressive GCN (PAP-0433) | outline id 8 (paper IV-C.2, Table III) | the static-versus-dynamic contrast; if the capacity confound were removed, F5 could change | RD-0433-09, -10, -12 |
| 3 | Neuro-HGLN (PAP-0385, arXiv 2601.10525) | 10.1 "Ablation Study", 6.2 | shows the geometry ablation removes a loss, not the prior | RD-2601-10, -11 |
| 4 | FreqDGT (PAP-0271, arXiv 2506.22807) | outline id 4 (Table 3, "w/o Fixed Adjacency") | a LOSO ablation whose fixed adjacency is undefined | RD-2506-02, -06 |
| 5 | Moon 2020 and Jang 2019 (PAP-0427, PAP-0426) | outline ids 4 and 6 (Moon); 7 (Jang) | the large margins that F4 discounts | RD-0427-04, RD-0426-12 |
| 6 | Wu 2020 (PAP-0430) | 6.4 "Brain Functional Connectivity Patterns" | the only mechanism for the neutral-negative hypothesis | RD-0430-15 |
| 7 | `logs/contradictions.md` | CTR-010 to CTR-015 | every disagreement above, with its reconciliation | pointers in the log |

**C. To implement something from it**

| # | Paper (id) | Section | What you get | Already in this repo? |
|---|---|---|---|---|
| 1 | RGNN (PAP-0001) | 5.1, Eq. 9 and 10 | weighted inverse-square distance prior plus nine left-right pairs | not implemented; `graph/construction.py:14-55` builds a binary k-NN graph |
| 2 | Neuro-HGLN (PAP-0385) | 6.2, Eq. 1 to 3 | Gaussian-kernel prior refined by learned `P, Q, b` | not implemented |
| 3 | Progressive GCN (PAP-0433) | 4.1, dynamic graph `ReLU[(PX+B)Q]` | a per-sample learned graph from DE | partly: `models/adaptive_dgcnn.py:95-98` mixes a static adjacency with a learned one |
| 4 | SOGNN (PAP-0035, Frontiers OA) | 2.2 "Self-Organized Graph Neural Network" | per-sample adjacency from a linear map, tanh, softmax and top-k | not implemented |
| 5 | FreqDGT (PAP-0271) | outline id 4, Eq. 6 to 13 | dynamic adjacency from time-averaged features | not implemented |
| 6 | Wu 2020 (PAP-0430) | 5.2 and 5.3 (Algorithm 1) | signal-level Pearson and coherence networks; critical subnetwork from class averages | not implemented; needs the signal (no code link found) |
| 7 | Vinck 2011 (PAP-0797) | "Definition of debiased estimator of the squared WPLI" | wPLI and the small-sample bias correction | not implemented; needs the signal |
| 8 | P-GCNN (PAP-0432), Li 2019 (PAP-0348), Khazaei 2021 (PAP-0434) | **unread**: IEEE PDF blocked, closed access, landing page only | the FC-graph-for-GNN recipes the question most needs | not implemented; **abstract-only, no section id available** |

## 6. Research questions (`logs/inq-002/rqs.json`)

Each is an experiment on this repo. Novelty checks are at **title/abstract level only**: `search_snippets` is
unavailable (no S2 API key), `search_papers` hit E3001 at the end of the session, and the three monthly Consensus
searches are spent. The Title Bridge for every Consensus hit was an exact normalised-title match against a
screened-pool row that carries an S2 or arXiv id (all 30 hits were already in the pool).

| RQ | Claim (short) | Gap type | Prediction | Disconfirming test | Novelty check |
|---|---|---|---|---|---|
| **RQ-201** | On SEED LOSO, a weighted distance prior, a train-only DE-correlation template and a learned adjacency each move accuracy by less than one SD from the k-NN baseline; only the learned one changes the SD | comparison | all paired differences within ±2 points; learned SD ≤ baseline SD | any arm ≥ +3 with the 3-seed interval excluding 0, or ≤ −3 | 0 answering in 4 searches (1 failed E3001); complete at title/abstract level |
| **RQ-202** | Estimating the DE-correlation template from the held-out subject (or from all 15) beats the train-only template by at least the per-subject-normalisation gain | scope | train-only ≤ all-subjects ≤ per subject-session; gap ≥ 2 points | gap inside seed spread, or template rank correlation across scopes ≥ 0.95 (no-training diagnostic) | 0 answering |
| **RQ-203** | No adjacency arm changes the neutral↔negative error counts (12,567 and 8,985 at baseline) beyond the seed spread | per-class readout | pair's error change inside the 3-seed spread; positive-class F1 (0.89) moves least | an arm cuts the pair's errors beyond the spread with positive F1 unchanged | 0 answering; abstract-level only |
| **RQ-204** | On the preprocessed EEG, PLV and coherence graphs reproduce the distance graph (rank correlation ≥ 0.5), wPLI and iCOH do not (< 0.3) | estimation and data | as claim; 1 s windows correlate more with distance than 4 s | wPLI or iCOH ≥ 0.8 with distance, or PLV/coherence < 0.3 | 0 answering. **Gated on a user decision to obtain the preprocessed EEG** |

**Kill criteria** (each RQ has one; full text in `rqs.json`): RQ-201 dies if two papers read in full report the
within-pipeline effect under a leak-free selection rule, or if the baseline seed spread exceeds 3 points; RQ-202 dies
if three papers ablate the scope, or if the templates barely differ across scopes; RQ-203 dies if a paper reports a
per-class FC-versus-non-FC result, or if RQ-201 finds no adjacency effect at all; RQ-204 dies if the user declines
the preprocessed EEG or three papers report the FC-versus-distance edge relation. RQ-201 to RQ-203 need no new data.

## 7. Contradictions (`logs/contradictions.md`, CTR-010 to CTR-015)

| CTR | Contradiction | Verdict |
|---|---|---|
| CTR-010 | FC or learned graph beats a geometric prior (large margins) against does not (RGNN Table III) | CONFOUND: protocol and comparator differ; reconciliation INFERRED |
| CTR-011 | PGCN SEED-IV LOSO: 69.44 (own paper), 71.3 (FreqDGT), 76.96 (Neuro-HGLN) | UNRESOLVED, likely CONFOUND; row provenance UNSTATED |
| CTR-012 | "functional connectivity" names five objects | CONFOUND of terminology |
| CTR-013 | volume conduction as a confound against a rationale for correlation edges | CONFOUND of definition; reconciliation INFERRED |
| CTR-014 | Multilayer-GTCN "subject-independent" against its own evaluation | CONFOUND (protocol mislabelled), INFERRED on the leak |
| CTR-015 | SEED-V has 16 subjects (Wu 2020) or 20 (Neuro-HGLN) | GENUINE CONFLICT, unresolved (dataset paper not read) |

## 8. Decisions

| ADR | What it decided |
|---|---|
| `ADR-013` Frame | Question sharpened (change recorded); `board.json` made per-inquiry (`paths`, card overlays) with INQ-001 unchanged; criteria and 10-synonym vocabulary written before search; watch topic; pool scan; the O-4 citation check |
| `ADR-014` Harvest and Expand | 36 queries, 837 unique; saturation series; canon 32; C12 unavailable; no `urllib`/REST route (the INQ-001 route calls the network around the MCP servers `settings.json` denies `curl`/`wget` for) |
| `ADR-015` Triage | 987 screened, 428 included; four-pass sample-and-refine of the screen (substring bug found: `graph` matched *electroencephalography*); tiers by question arm, not citations; **Gate 4 override for 175 T3 identifiers** with three conditions (no T3 row is cited, promoted rows are resolved first, ids listed on the board) |
| `ADR-016` Read | 13 T1 read; **seven pinned papers unreadable and demoted, not overridden**; four readable replacements chosen because they address the question; WebFetch rejected as a reading route (summarising model cannot yield verbatim quotes) |
| `ADR-017` Extract | 12 within-paper rows on 15 traps; 0 of 474 cross-paper pairs comparable; per-class count; FC-source feasibility; INQ-001's RGNN card records `code_url: none-found` although the paper states a repository (INQ-001 card not edited, INQ-002 overlay corrects) |
| `ADR-018` Synthesise | 6 clusters (T2 placed by an auditable rule), CTR-010 to CTR-015 |
| `ADR-019` Interrogate | 4 RQs, kill-check at abstract level, one NOABSTRACT seed (Vinck 2011) reinstated and read, bibliography |

## 9. What the literature did not consider

**Omission 1 — a geometric prior and an FC graph are almost never put on one pipeline under a clean LOSO protocol.**
Established by: reading 13 papers (only RGNN Table III is such a contrast, and its FC source is UNSTATED); a scan of the
428 included abstracts for `FC measure AND (distance|physical|geometric|fixed|prior) AND (compar|ablat|versus) AND
(subject-independent|cross-subject|LOSO)` returns 6 rows, none an isolating comparison; three Consensus and two arXiv
searches return nothing new. Strength: title/abstract level for the pool, full text for the 13. Gap type: neglect and
methodological-artifact. Why missed: a new adjacency is the paper's contribution, so it is compared against prior
methods' published rows, not against its own ablated variants. Cost: "FC or learned graphs help" is unsafe as a
statement about graph type.

**Omission 2 — the scope of graph construction is never ablated.** Established by: the 15th trap recorded for all
13; no paper varies which subjects estimate a group template (F9). Weakest form of evidence for the pool
(not found in the abstracts). Gap type: neglect. Why missed: FC estimation is treated as preprocessing. Cost: an FC
benefit could be target access, exactly as per-subject normalisation is in INQ-001.

**Omission 3 — volume conduction and window length are absent from the emotion-graph literature.** Established by
zero-hit full-text scans for `volume conduction|leakage|zero-lag|field spread` in RGNN, PGCN, Wu 2020, Jang 2019,
Neuro-HGLN, FreqDGT, SOGNN, Multilayer-GTCN and the survey (0 hits each; Moon 2020 one reference-list title), and 0
hits for `epoch length|window length|window size|segment length` in the same set. The methodology papers that treat
both (Srinivasan 2007, Vinck 2011) contain no emotion data. Gap type: confusion. Why missed: two communities with no
shared venue. Cost: a PLV or coherence graph on 62 scalp channels may partly re-encode electrode distance
(INFERRED, no read paper tests it).

**Omission 4 — no per-class comparison of graph types on SEED.** Established by: 0 of 13 read papers; a scan of the
abstracts for `FC measure AND (confusion|per-class|neutral|negative) AND (graph|connectivity)` returns 22 rows, none
comparing graph types in its own words. Weakest evidence for the pool. Gap type: neglect. Cost: the O-4 rationale
("directly targets neutral↔negative") rests on no measurement.

**Omission 5 — one term, five objects.** Established by the quotes in CTR-012. Gap type: confusion.

## 10. Implementation consequences for this repo

Detail with file and line targets is in the review (section 6). In one line each:

- **Code:** a weighted-graph path does not exist end to end (`graph/construction.py:14-55` returns a binary
  `edge_index`; `models/registry.py:75-87` and `models/gcn_de.py:90,142` drop weights; `training/engine.py:67,126`
  tiles one shared `edge_index`; `train.py:456` builds it once). RQ-201 to RQ-203 need those changed first.
- **Reporting:** do not describe RGNN as an FC-graph precedent; do not state that FC "targets" neutral↔negative; any
  FC-graph number carries the 15 traps including estimation scope; the F1 floor is 0.73/0.74/0.89, not 0.62.
- **Design:** the LOSO normalisation fits each held-out subject-session with its own statistics
  (`data/seed.py:152-154`); RQ-201 and RQ-202 need it fixed or reported as a confound.

## 11. What is NOT done

- **Seven pinned T1 papers were never read**, which includes all three pinned A1 papers on FC-based emotion recognition:
  P-GCNN (IEEE PDF blocked, HTTP 418), Li 2019 (closed access), Khazaei 2021 (S2 returned the landing page;
  arXiv has no source), plus DCGNN (closed), Instance-Adaptive Graph (landing page), Fraschini 2016 and Basti 2022
  (IOP PDFs unreadable). They are T2 or T3 with abstract-only cards and a `read_blocked` field. **Nothing in this
  report rests on their bodies.** The epoch-length question (1 s against 4 s) has no read evidence at all.
- **128 of 141 T1+T2 papers are abstract-only (REPORTED).** The cluster counts, the per-class sweep and the
  kill-check all rest on abstracts for those.
- **The kill-check is not a body-text search.** `search_snippets` has no key; `search_papers` failed E3001; Consensus
  is exhausted until 1 October. An answer inside an abstract-only paper cannot be excluded.
- **175 T3 rows have no DOI or arXiv id** (Gate 4 override); none may be cited or benchmarked. **112 rows are
  NOABSTRACT**: a not-retrieved backlog, not a judgement; one of them (Vinck 2011) was a seed and was reinstated,
  which shows the rule can exclude a seed. 1,178 Expand rows failed the relevance filter and were never screened.
  The reference and citation lists of DGCNN and Vinck 2011 were not walked.
- **Figure-only results are not recorded**: SOGNN's Fig. 6 graph comparison, every confusion matrix.
- **Unresolved contradictions:** CTR-011 and CTR-015.
- **The RQs have not been run.** Nothing here changes a number in the repo.
- **CDA-GAF (T2) is flagged for exclusion from evidence use** and has not been removed from the pool.
- **INQ-001's RGNN card** records `code_url: none-found` although the paper states a repository; INQ-001 is closed and
  the card is not edited.
- **Not committed.** Working-tree changes in `src/`, `run_config.json` and `research/` are unstaged.
- **`paper-index.csv` was not extended.** It indexes INQ-001's cards; INQ-002's cards are indexed by `board.json` and
  `logs/prisma.md` (a section per inquiry was added).
- **Bibliography:** four entries have `[NEEDS INPUT]` authors and nine carry a truncation note.

## 12. Next step

Run **RQ-202 step 0**: compute the DE-correlation template under three scopes (training subjects only, all
subjects, per subject-session) for each held-out subject and report the aggregate rank correlation of edge weights
across scopes and against electrode distance. It needs no training, no new data and no decision from you, and it is the
cheapest test of whether the estimation scope, and the distance graph, matter at all for a DE-based FC adjacency.
