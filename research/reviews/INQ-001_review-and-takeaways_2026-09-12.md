> **SUPERSEDED 2026-09-14** by `reviews/INQ-001_review-and-takeaways_2026-09-14.md` (Extract run 1, `ADR-010`). Kept for provenance; do not update.

# INQ-001 — review and takeaways (INTERIM, phase 4)

| | |
|---|---|
| **Inquiry** | `INQ-001` — does inner-validation split choice account for more cross-subject SEED-family variance than architecture choice does? |
| **Written at** | End of phase 4 (Triage), 2026-09-12; revised 2026-09-13 (ADR-005) and 2026-09-14 after Read run 1 (ADR-006) |
| **Status** | **INTERIM.** The protocol places this document at phase 6. It is written early because 8 of the 15 T1 papers are now read and quoted and they already move the question — but **the question is not answered**, and 7 T1 papers are blocked on full-text access. |
| **Source of truth** | `board.json`. Where this file disagrees with it, this file is stale. |

> **Evidence warning, applying to everything below.** Statements tied to PAP-0001, 0005,
> 0006, 0010, 0011, 0015, 0017, 0310 and 0380 are **VERIFIED** — each rests on a verbatim
> quote with a section id in its card. Everything about DGCNN, Kapoor & Narayanan, the
> connectome, feature-selection and neonatal-seizure leakage papers, and the two remaining
> architecture anchors is still **REPORTED** (abstract-level): those seven T1 papers could not
> be fetched.

---

## 1. The answer so far

**Update after Read run 1 (VERIFIED).** The closest thing to a direct test exists, but not in
this domain: on clinical EEG, switching LOSO to nested LOSO lowers every architecture's
accuracy and **reverses which architecture wins** (PAP-0017, §3.3). On SEED itself the only
controlled measurement is for **one** architecture: test-set checkpoint selection is worth
+10.4 points for DGCNN (PAP-0011, §5.1), and its authors write that "a multi-architecture
study would be needed". So the inquiry's comparison — split effect *against* architecture
effect on SEED-family data — has still not been made. RQ-001 is narrowed, not killed.

**Before Read — not yet answerable, and the shape of the pool says why.** Of 421 included papers, the
screen found **26 METHOD + 7 METHOD-ADJ papers whose object is the evaluation protocol
itself, against 354 EMOTION papers.** That is roughly 1 protocol paper for every 11
emotion-decoding papers, and it is consistent with the inquiry's premise: the field varies
architecture as its independent variable and treats the evaluation protocol as fixed
background. Read the ratio with its caveat: **98 of those 354 carry
`protocol_unverified`** — their abstracts do not say what split they used — which is
itself a small instance of the same pattern, and says nothing yet about what they did.

What would actually answer the question is a paper that holds architecture constant and
varies the inner-split rule, or vice versa, on a SEED-family dataset. Triage found
candidates that appear to do the first on **non-affect** EEG (`PAP-0017`, *The role of
data partitioning…*, Comput. Biol. Medicine 2025) and two 2025–26 papers that appear to
do it **in this exact domain** (`PAP-0011` *Evaluation Protocols and Cross-Subject
Generalization in EEG Emotion Recognition*; `PAP-0010` *Evaluation in EEG Emotion
Recognition: SOTA Review and Unified Framework*). **Whether they do is the Read phase's
first job.** If `PAP-0011` measures it directly on SEED, RQ-001's kill criterion (b) may
already be met and the RQ should be narrowed or retired.

## 2. The reading map

**Superseded by the located reading map in the report, §8.2** (2026-09-14): every row there
names a paper and a section found with `get_paper_outline` + `read_paper_section` or in the
S2 full-text markdown. The tables below are the pre-Read placeholders, kept for the record;
where a row names a blocked paper (DGCNN, LibEER) it is still not located.

**A — to understand the topic**

| Paper | Section | Status |
|---|---|---|
| `PAP-0010` — Evaluation in EEG ER: SOTA Review and Unified Framework | the field's own account of its split practice | not located |
| `PAP-0014` — Kapoor & Narayanan, *Leakage and the reproducibility crisis* | the leakage taxonomy | not located |

**B — to understand the conclusion**

| Paper | Section | Status |
|---|---|---|
| `PAP-0017` — *The role of data partitioning…* | the partitioning comparison and its effect sizes | not located |
| `PAP-0011` — *Evaluation Protocols and Cross-Subject Generalization* | the protocol comparison on SEED-family data | not located |
| `PAP-0015` — Vabalas 2019 | nested vs non-nested CV at small n | not located |
| `PAP-0001` — RGNN | **§6.2 Classification Settings** — how a LOSO protocol is specified in this lineage | **VERIFIED, quoted** |

**C — to implement something from it**

| Paper | Section | Status |
|---|---|---|
| `PAP-0010` / LibEER (`PAP`-tier T2) | the unified re-measurement protocol and its code | not located |
| `PAP-0009` — DGCNN | the architecture this repo's baseline descends from | not located |

## 3. What the literature appears not to have considered

Stated at the strength the evidence supports, which is **weak** — these are pool-shape
observations and one verified in-paper search, not a survey of read papers.

1. **The strongest form of this claim is already on the record for one paper.** For
   `PAP-0001` (RGNN), `arxiv.search_paper_text` returned **zero passages** for both
   `"hyperparameter"` and `"model selection"` — a paper reporting LOSO results that never
   states how the reported checkpoint was chosen. Tool, queries, paper and hit count are
   all recorded. That is *absence of evidence with the failing search named*, which is
   the only form in which absence counts. **n = 1.** Whether it generalises across the
   lineage is exactly what the Read phase must test, by running the same zero-hit search
   over the six architecture anchors.
2. **The protocol/emotion-decoding ratio (33 : 354)** suggests, but does not establish, that
   the field treats the evaluation protocol as settled. INFERRED from the screen.
3. **VERIFIED after Read: the architecture anchors do not state an independent model-selection
   split.** RGNN: 0 hits for "hyperparameter" and "model selection". BiHDM: 0 hits for
   "hyperparameter" and "epoch"; "validation" only inside "LOSO cross-validation strategy";
   and its discriminator uses the held-out subject's unlabelled EEG. CLISA early-stops on
   "validation accuracy" without defining a validation set apart from the held-out fold.
   n = 3 of 6 anchors; DGCNN is blocked. Gap type: **methodological-artifact**.
4. **VERIFIED: the field's own protocol review does not code model selection** — PAP-0010,
   216 papers, 0 hits for "model selection" (`arxiv.search_paper_text`). Gap type: **neglect**
   within a review built to catalogue exactly this.
5. **The gap is an *application* gap, not a neglect gap.** The methodology exists and is
   well-cited — Vabalas 2019 (1,573 citations), Kapoor & Narayanan 2023 (1,009), the
   connectome-leakage paper in *Nature Communications* (190). What has not obviously
   happened is its application to SEED-family affect decoding. This matters for framing:
   a claim of novelty must be "not applied here", never "not known".

## 4. Setbacks and revelations from this run

- **Four of the screen's own rules were wrong in the same way**, all excluding papers for
  the *absence* of a signal rather than evidence against them: no retrievable abstract, no
  dataset named, no protocol vocabulary in the title, and — the largest — **no
  subject-independent evaluation stated**. That last rule excluded 79 papers on silence,
  18 of them canon (EmotionMeter, *Identifying Stable Patterns*, DREAMER, AMIGOS, BiHDM),
  and **left 98 of the 122 co-citation canon papers excluded while every gate passed.**
  The dataset rule had already discarded EmT, a seed paper. The lesson is structural: a
  gate that checks only the bookkeeping of a screen cannot notice that the screen threw
  away the field. **The fix is now on the board**: the canon and the run-1 cards are a
  regression set checked on every screen run, and Gate 3 fails if any canon paper is
  excluded without a hand review (negative control: 73/122 with review flags stripped).
- **Correcting the screen moved the hole rather than closing it.** Silent papers are now
  included and flagged instead of excluded: 67 included rows are known only by title,
  venue and co-citation, 98 carry `protocol_unverified`, 149 `dataset_unverified`. That is
  the right trade — a flagged paper can be verified at Read, a silently excluded one is
  never seen again — but it means the included count overstates what is known.
- **Before the correction, 60 papers could not be screened at all** (6 remain undecidable after it). S2 had no abstract for 95 of 467 rows and
  Crossref supplied 4 of the 45 that carry a DOI, because Elsevier and IEEE do not
  deposit abstracts. Those papers skew to closed-access venues — precisely where this
  project's domain note says the canon of this field lives. The correction readmitted most
  of them on title, venue and co-citation, so the hole is now the flagged part of the
  included set rather than the exclusions; either way, abstracts for them cannot be
  retrieved from this machine.
- **`batch_get_papers` returns no abstract and `external_ids: {}`**, and the skill forbids
  passing `fields` to that server. Without the REST fallback, **0 of 467 rows would have
  carried a DOI** and Gate 4 could not have passed. Recorded in `TOOLS.md`.
- **A duplicate slipped the automatic merge**: PR-PL appears under its preprint and
  journal titles at token Jaccard 0.737, below the 0.85 bridge threshold. The threshold
  behaved correctly; near-duplicates below it need a human, and there may be more.

## 5. What I take away — actions on this repo

These are actions on the user's own code, not a summary of the literature.

1. **Do not re-report the README's headline numbers until the re-measurement lands.**
   They come from pre-`cb6f055` runs, when model selection happened on the held-out
   subject. The fix is in the package — `src/eeg_gnn/train.py` carves LOSO validation
   subjects from the training pool and `src/eeg_gnn/training/engine.py` selects the
   checkpoint on that split — but the published numbers predate it.
2. **The Session-Holdout z-scoring leak is still live and is now the repo's weakest
   protocol claim.** Normalisation is fitted across the whole session-1+2 pool *before*
   the train/validation split inside it (`src/eeg_gnn/data/seed.py:152-154`), so the
   validation split is not independent of training the way the held-out test session is.
   This is exactly the `normalisation scope` comparability trap the project's own domain
   conventions name. Fix it before any SH number is reported.
3. **Early stopping is configured but disabled** — and Read gives it a number to test
   against: under strict subject-disjoint SEED training, validation accuracy peaked at epoch
   2–3 while training accuracy reached 0.99, with median selected epochs 16 (SEED) and 10
   (SEED-IV) (PAP-0011, §5.2). A fixed 100-epoch schedule is therefore likely far past the
   validation optimum for LOSO; this is INFERRED for this repo's models, not measured. — `patience` is set in
   `src/eeg_gnn/config.py` while the break is commented out in
   `src/eeg_gnn/training/engine.py`, so every run is a fixed 100 epochs. Until that is
   resolved, this repo has *no* inner-split model-selection rule to compare against the
   literature, which makes it a poor instrument for its own research question.
4. **`CLAUDE.md`'s "Known defect" paragraph cites line numbers that no longer point at a
   leak.** It was corrected once; re-verify it against the code before the thesis text
   quotes it.
5. **Nothing in `research/` is under version control.** 309 paper cards, four ADRs and
   the full PRISMA ledger exist only as working-tree files. One `git add` would make this
   review reproducible; without it, the provenance chain this whole apparatus exists to
   create is one accident from gone.

## 6. What must happen before this document can drop "INTERIM"

Fetch the seven blocked T1 PDFs by hand (DOIs in the report §10) and complete their cards
with ≥3 verified quotes (Gate 5); run the same zero-hit model-selection check on DGCNN and
the two remaining anchors; read Zheng & Lu 2016 for T1; then reconcile benchmark rows with
the model-selection regime as a comparability column (CTR-006). Only then does §1 get to state an answer, and §3 get
to claim what the field missed.
