# PRISMA ledger

One section per inquiry. Counts must balance:
`after_dedupe - sum(excluded) == included` (Gate 4).

## INQ-001 — inner-validation split vs architecture (SEED family)

### Run 1 — 2026-09-10 (arXiv + S2, reduced scale; ADR-001)

| Stage | n |
|---|---|
| identified | 50 |
| after dedupe | 50 |
| screened | 50 |
| excluded | 13 (SCOPE 13) |
| included | 37 |

Counts taken from `board.json` (this file was not updated when run 1 was recorded — a
bookkeeping lapse, corrected here on 2026-09-12). 50 − 13 = 37 balances. Only 3 of the
37 were carried into Read.

### Run 2 — 2026-09-12 (Consensus leg only; arXiv/S2 unreachable — ADR-002)

| Stage | n |
|---|---|
| identified (Consensus, 5 queries) | 50 |
| after dedupe (within run 2) | 45 |
| already on board from run 1 | 1 (PAP-0001) |
| provisionally excluded | 4 (SCOPE 2, PROTOCOL 2) |
| provisionally included | 40 (EMOTION 23, SURVEY 9, METHOD 8) |

**Nothing in run 2 is bridged.** Consensus returns no resolvable identifier, so every
row is UNBRIDGED and no PAP-*.json exists for it yet. The per-row ledger with hashes,
query ids, and exclusion notes is `logs/harvest/consensus-2026-09-12.json`. Cross-run
dedupe against run 1's 50 cannot be completed until identifiers resolve; the "already
on board" count is by exact title only.

### Run 2b — 2026-09-12, after the TLS fix (arXiv + S2 legs; Gate 2 recomputed)

| Stage | n |
|---|---|
| identified — arXiv (11 queries, 7 synonyms + 4 probes) | 234 rows |
| identified — S2 (9 of 10 queries; QS-10 rate-limited) | 292 rows |
| identified — Consensus (run 2, 9 queries) | 90 rows |
| **raw rows, all servers** | **614** |
| unique after title-normalised dedupe | 417 |
| seen on ≥2 servers | 58 |
| surveys / reviews (title or track) | 24 |
| with an arXiv id or S2 id already | 381 |
| Consensus-only, unbridged | 36 |
| screened | 0 — Triage not yet run |

**Gate 2: PASS** (≥40 raw; ≥1 survey; all three servers called in one run). Merged pool:
`logs/harvest/merged-2026-09-12.json`.

### Run 2b — Expand (identification via citation graph and recommendations)

| Source | n |
|---|---|
| Consensus-only rows bridged to an id (Route A 34, Route B 1) | 35 / 36 (1 rejected: Samal 2024) |
| harvest titles with an arXiv or S2 id after bridging | 417 / 418 |
| co-citation canon (cited by ≥3 of 81 seeds) | 122 |
| reference-side snowball titles not in harvest (saturated, final rate 0.014) | 1,554 |
| citation-side backlog (capped ≤500 per seed; not saturated by design) | ~13,600 titles |
| C6 recommendations new to both pools | 78 / 100 |

**Gate 3: PASS** (ADR-003). Triage will screen the harvest (418), the canon (122) and
the reference-side pool (1,554); the citation backlog is screened only by Gate B
(venue / recency / velocity) filters, not title-by-title. Counts here are *identification* counts; the
screened/excluded/included rows will be filled by Triage and must balance
`after_dedupe − Σ excluded = included`. Run 1's 50 titles were never written to a
per-title ledger, so cross-run dedupe against them is by the three PAP-* files only.

Exclusions are recorded with a reason code and **never deleted** — the record of what
was rejected and why is what makes this review resumable.

### Run 2c — 2026-09-12, Triage (phase 4) — SUPERSEDED by run 2d below

Screening population = the run-2b harvest pool unioned with the co-citation canon on
the normalised title used by `harvest_merge.py`.

| Stage | n |
|---|---|
| identified — harvest pool (run 2b) | 418 |
| identified — co-citation canon (cited by >=3 of 81 seeds) | 122 |
| duplicates across the two pools | 8 |
| **after dedupe / screened** | **532** |
| excluded — SCOPE | 81 |
| excluded — PROTOCOL | 79 |
| excluded — NOABSTRACT (reports not retrieved) | 60 |
| excluded — DATASET | 2 |
| excluded — DUPLICATE | 2 |
| excluded — UNRESOLVABLE | 1 |
| **included** | **307** |

Balance: **532 − 225 = 307.** Tiers: T1 15 · T2 86 · T3 206. Tracks: EMOTION 255 ·
METHOD 26 · SURVEY 19 · METHOD-ADJ 7. One card per included paper; 309 `PAP-*.json`
on disk (307 included, PAP-0002 carried from run 1, PAP-0232 excluded as a duplicate).

**Identified but deliberately NOT screened**, carried as a declared backlog:

| Pool | n | Why |
|---|---|---|
| reference-side snowball titles | 1,554 | Title-only screening at this scale repeats the NOABSTRACT error; ADR-004 D6 |
| citation-side backlog (capped <=500/seed) | ~13,600 | Never expected to saturate; ADR-003 D2 |

**Exclusion semantics — read before reusing these counts.** `NOABSTRACT` is PRISMA's
*reports not retrieved*, not a judgement on the merits: S2 held no abstract for 95 of
467 rows and Crossref recovered only 4 of the 45 that carry a DOI, because Elsevier and
IEEE do not deposit abstracts. Those 60 rows skew to closed-access venues — the part of
this literature the project's domain note names as least visible on arXiv. A further 30
*included* rows were screened on title alone. Both biases point the same way.

Run 1's counts above are left untouched; the board's PRISMA block now carries run 2c's
numbers, because that is the pool the gates must compute over. PAP-0002 was included by
run 1, is not in the run-2b population, and is counted in the run-1 block only.

### Run 2d — 2026-09-13, Triage correction (same population, rules corrected; ADR-005)

The run-2c counts above are **superseded**. Same 532 rows; three changes: the PROTOCOL
rule now needs positive evidence of subject-dependent-only evaluation, every canon
exclusion carries a hand review (`logs/triage/canon-review.json`), and the canon is a
regression set checked on every run.

| Stage | run 2c | **run 2d** |
|---|---|---|
| screened | 532 | **532** |
| excluded — SCOPE | 81 | 95 |
| excluded — PROTOCOL | 79 | **3** |
| excluded — NOABSTRACT (reports not retrieved) | 60 | **6** |
| excluded — DATASET | 2 | 3 |
| excluded — DUPLICATE | 2 | 2 |
| excluded — UNRESOLVABLE | 1 | 2 |
| **included** | 307 | **421** |

Balance: **532 − 111 = 421.** Tiers T1 15 · T2 90 · T3 316. Tracks EMOTION 354 ·
METHOD 26 · SURVEY 19 · LINEAGE 11 · METHOD-ADJ 7 · DATASET-PAPER 4.

**Co-citation canon (122):** 73 included, 49 excluded — **every one of the 49 with a
hand-review note**, 0 excluded by a rule alone (was 98). Gate 3's new predicate "canon
accounted for" reads 122/122.

**Flags carried by included rows:** `protocol_unverified` 98 · `dataset_unverified` 149 ·
screened on title alone 67 (30 canon). None of these may yield a benchmark row until the
Read phase settles them.

**Identifier override (ADR-005 D5):** 3 included papers carry an S2 CorpusId plus a DBLP or
MAG id but no DOI or arXiv id; covered by a recorded Gate 4 override. A fourth with a
CorpusId only was excluded as UNRESOLVABLE.

**The closed-access hole, as it now stands.** It has moved from the exclusions into the
included set. 6 rows remain undecidable (NOABSTRACT): 2 canon — *Short-term emotion
assessment in a recall paradigm*; *Toward Emotion Aware Computing: An Integrated Approach
Using Multichannel Neurophysiological Recordings and Affective Visual Stimuli* — and 4
non-canon. The larger exposure is the 67 included rows known only by title, venue and
co-citation.

## INQ-002 — functional-connectivity graphs against the geometric prior (SEED family)

### Run 1 — 2026-09-19 (arXiv + S2 + Consensus; ADR-013 to ADR-019)

| Stage | n |
|---|---|
| identified (harvest uniques 837 + relevance-filtered Expand titles 150) | 987 |
| after dedupe (title-normalised, canon merged) | 987 |
| screened | 987 |
| excluded — SCOPE | 427 |
| excluded — NOABSTRACT (not retrieved, not judged) | 112 |
| excluded — MODALITY | 8 |
| excluded — DATASET | 7 |
| excluded — PROTOCOL | 4 |
| excluded — DUPLICATE | 1 |
| **included** | **428** |

Balance: **987 − 559 = 428.** Tiers T1 13 · T2 128 · T3 287. Tracks EMOTION-GRAPH 210 · EMOTION-FC 174 ·
METHOD 22 · SURVEY 22. Cards: 373 new (`PAP-0425` to `PAP-0797`), 55 attached from INQ-001 through
`papers/inq-002/` overlays (the shared cards are never modified).

**Identified but not screened:** 1,178 Expand rows failed the relevance filter (recorded, not deleted); the reference
and citation lists of DGCNN and Vinck 2011 were not walked.

**Reinstated at Interrogate (`ADR-019`):** 1 `NOABSTRACT` exclusion — Vinck 2011, an INQ-002 seed — after its
abstract and full text became retrievable. 112 `NOABSTRACT` rows remain a not-retrieved backlog.

**Identifier override (`ADR-015` D7):** 175 T3 rows carry an S2 id and no DOI or arXiv id; covered by a recorded Gate 4
override. No T3 row may be cited, benchmarked or enter a bibliography. All 141 T1 and T2 papers carry a DOI or arXiv id.

**Seven pinned T1 papers were unreadable and demoted (`ADR-016`):** six are T2 (abstract-only), one is T3 (no abstract
retrievable). Consensus: 3 of 3 monthly searches used at Interrogate; every hit was already in the screened pool.
