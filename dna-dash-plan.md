# Plan: dna-dash — 23andMe + AlphaFold analysis, built on scientific-agent-skills

## Context

User wants to turn their 23andMe raw genotype file into **dna-dash**, a personal genomics dashboard leveraging the 133 Agent Skills in this repo plus AlphaFold for structural interpretation of missense variants. Data-handling model (user-selected): **local genotypes, cloud lookups** — raw genotype data never leaves the user's machine; only derived queries (rsIDs, gene symbols, variant strings) hit public APIs.

The dashboard must (a) be **credibility-gated** — every reported finding carries an evidence tier so the UX doesn't drift into horoscope territory, (b) reuse as many existing skills as possible rather than reinvent annotation, and (c) integrate **AlphaMissense + AlphaFold structures** for missense variants where ClinVar is silent.

Repo-improvement work from the earlier turn is relegated to an appendix — not in scope for this build.

---

## Architecture

**Local-first Python 3.13 app**, `uv`-managed, matching the repo's existing stack.

### Why Python 3.13 (not 3.8–3.10)

- **Repo constraint is hard**: `scientific-agent-skills/pyproject.toml` line 6 pins `requires-python = ">=3.13"`. A dashboard built as a sibling project that consumes these skills as a library must match, or the skills can't import.
- **Upstream EOL status** (as of April 2026):
  - Python 3.8 — EOL October 2024
  - Python 3.9 — EOL October 2025
  - Python 3.10 — security-only, EOL October 2026 (~6 months out)
  - Python 3.11 / 3.12 / 3.13 — supported
- **Scientific stack drift**: NumPy 2.x, SciPy ≥1.13, pandas 2.2+, PyTorch 2.4+ all require ≥3.10 or ≥3.11. Bioinformatics libs we need (`snps`, `pysam`, `cyvcf2`, `biopython`, `scikit-allel`) all support 3.11+. Nothing in the proposed stack needs an older interpreter.
- **No reason to downgrade**: the only legitimate pressure for older Python would be a hard dependency pinned to <=3.10, which doesn't exist in this pipeline. If a Tier-C optional module (e.g., a legacy AlphaFold v2.0 pipeline) ever needs it, carve that out in its own sub-venv rather than downgrading the whole app.

**Decision: track the repo at 3.13**; document the rationale in the dashboard README so contributors don't propose downgrades.

### Storage choices — SQLite, DuckDB, not Postgres

Three distinct stores, each chosen for its job:

| Store | Role | Why |
|---|---|---|
| **SQLite + SQLCipher** | Encrypted vault for raw genotype file + per-user settings | Single-file, in-process, no server. SQLCipher gives transparent AES-256 encryption. Survives zero-ops constraint. |
| **DuckDB** | Analytical queries over annotated VCF, AlphaMissense slices, PGS scoring files, cached API responses | Columnar, vectorized, reads parquet natively, handles 71 M-row AlphaMissense TSV in seconds. |
| **sqlite-vec** *(asg017/sqlite-vec)* or **DuckDB VSS** | Vector search for embeddings (gene descriptions, variant summaries, paper abstracts for RAG) | In-process ANN. No separate vector DB to run. |

**Why not Postgres + pgvector?** Postgres is the wrong tool for a local-first, single-user desktop app:
- Adds a server process, config, and user-managed state — regresses on "works on your laptop, zero ops."
- Encryption at rest is cleaner with SQLCipher (user-owned file, passphrase-derived key) than with Postgres (FS/volume-level).
- pgvector's advantages (shared access, streaming replication, row-level security) are multi-user features that don't apply here.

**When Postgres would win — optional deployment target, not default:** a household/family server sharing an annotations cache across multiple users, or a future self-hosted "bring-your-own-genome" service. The abstraction layer should keep that path open (SQLAlchemy Core for metadata, plain SQL strings for queries) without committing to it now.

### Why Python, not Rust

Temptations for Rust: single static binary, memory safety, raw throughput on bulk VCF / AlphaMissense parsing. All real, none decisive here.

Reasons to stay in Python:
- **This repo is Python.** `scientific-agent-skills/` ships Python skills; a Rust app cannot import any of them.
- **Ecosystem lock-in is massive.** `pysam`, `biopython`, `snps`, `pgsc_calc`, `py3Dmol`, `streamlit`, `pytorch` (for Evo 2 inference), ESM, `transformers`, `cyvcf2` — all Python or Python-first. Re-implementing is a multi-year diversion.
- **Performance isn't the bottleneck.** Wall-clock time is dominated by (a) network I/O for annotation APIs, (b) GPU inference for Evo 2 / ESM, (c) user interaction. A 3× speedup in variant parsing does not move the user-perceived latency.
- **The CPU-hot paths are already Rust/C underneath.** Polars is Rust. DuckDB is C++. pysam wraps htslib. cyvcf2 wraps htslib. pyarrow is C++. You get native-speed data manipulation through Python bindings without paying the ecosystem cost.
- **Iteration velocity matters more than steady-state speed** for a research-grade personal project with evolving data schemas.

**Escape hatch**: if profiling ever shows a concrete Python hotspot (e.g., a custom PRS kernel over WGS-scale input, or a bespoke k-mer walk), write *that one module* in Rust and expose it via PyO3 or maturin. Don't rewrite the app.



```
scientific-agent-skills/           (this repo — skills consumed as docs/libs)
dna-dash/                (new project, sibling directory)
├── pyproject.toml                 (uv, Streamlit, pydantic, duckdb, py3Dmol)
├── app/
│   ├── ingest.py                  23andMe TSV → VCF (snps package)
│   ├── annotate/
│   │   ├── clinvar.py             via database-lookup skill
│   │   ├── pharmgkb.py            via database-lookup (ClinPGx) + CPIC JSON
│   │   ├── alphamissense.py       local TSV lookup (preloaded slice)
│   │   ├── pgs_catalog.py         fetch + score computation
│   │   └── gwas_catalog.py        trait associations
│   ├── enrich/
│   │   ├── primekg_query.py       gene→drug/disease/phenotype graph
│   │   ├── alphafold_struct.py    fetch AlphaFold PDB for missense hits
│   │   └── literature.py          via paper-lookup skill (top 3 refs per finding)
│   ├── score/
│   │   ├── prs.py                 CAD, breast, T2D, AFib, prostate polygenic scores
│   │   └── evidence_tier.py       Tier A/B/C classifier
│   ├── report/
│   │   ├── dashboard.py           Streamlit UI
│   │   ├── structure_view.py      py3Dmol embed of AlphaFold + variant
│   │   └── export_pdf.py          via pdf / clinical-reports skills
│   └── privacy/
│       ├── vault.py               local encrypted SQLite (cryptography package)
│       └── query_proxy.py         rsID-only outbound, no raw genotype
└── data/                          gitignored
    ├── user_genotype.vcf          user file, never uploaded
    ├── alphamissense_slice.tsv    preloaded once from Zenodo 8208688
    └── pgs_scores/                PGS Catalog harmonized scoring files
```

Skills in `scientific-agent-skills/` are treated as **curated documentation modules** — the app's LLM orchestrator (if used) reads the relevant SKILL.md and SKILL-adjacent scripts; the app itself imports Python libs directly (pysam, biopython, etc.) and hits public APIs.

---

## Use-case tiers (evidence-backed, from the research)

### Tier A — ship these first; published clinical guidelines exist

1. **Pharmacogenomics / CPIC Level A gene-drug pairs** — the dashboard's strongest feature. Report CPIC recommendations for any drug the user searches or uploads from a lab PDF. Actionable pairs confirmed by CPIC (cpicpgx.org/genes-drugs):
   - `HLA-B*57:01 / abacavir` — screen before use; carriers high risk of fatal hypersensitivity
   - `CYP2C19 / clopidogrel` — IM/PMs need alt antiplatelet (prasugrel/ticagrelor)
   - `DPYD / fluoropyrimidines (5-FU, capecitabine)` — dose reduce / avoid
   - `TPMT + NUDT15 / thiopurines` — dose reduce to prevent myelosuppression
   - `UGT1A1 / irinotecan, atazanavir` — *28/*28 dose reduction
   - `CYP2C9 + VKORC1 / warfarin` — genotype-guided dosing
   - `HLA-B*15:02 / carbamazepine, phenytoin` — avoid; SJS/TEN risk
   - `CYP2D6 / codeine, tramadol` — avoid in UMs and PMs
   - `CYP2C19 / citalopram, escitalopram, voriconazole` — dose adjust
   - `SLCO1B1 / simvastatin` — decreased function raises myopathy risk
   Cross-check against the **FDA Table of Pharmacogenomic Biomarkers** (fda.gov/drugs/science-and-research-drugs/table-pharmacogenomic-biomarkers-drug-labeling). CYP2D6 copy-number is unreliable from 23andMe arrays — label that caveat in the UI.

2. **ClinVar pathogenic/likely-pathogenic variants** — hereditary cancer (BRCA1/2 founder variants, though 23andMe only reports the 3 Ashkenazi founders), cardiovascular (FH — LDLR, APOB, PCSK9), metabolic (HFE C282Y for hemochromatosis). Report with ACMG classification + citation.

3. **Carrier status** — CFTR ΔF508, HEXA (Tay-Sachs), GBA, SMN1 (limited coverage on arrays). Useful for family planning conversations, not medical advice.

4. **Validated polygenic risk scores** (PGS Catalog harmonized scoring files):
   - CAD (Khera 2018 / metaGRS)
   - Breast cancer (Mavaddat 313-SNP PRS — used in CanRisk, BOADICEA)
   - T2D
   - Atrial fibrillation (Khera/Weng)
   - Prostate cancer (Conti/Chen multi-ancestry)
   Always show percentile + ancestry caveat. Martin 2019 (Nat Genet) shows PRS accuracy drops sharply outside European cohorts; use the PGS Catalog's harmonized ancestry-aware scoring where available.

### Tier B — interesting, lower evidence, caveats up-front

5. **HLA-typing implied associations** — celiac (DQ2/DQ8), ankylosing spondylitis (B27), narcolepsy (DQB1*06:02). Array-based HLA imputation is imperfect; show confidence.
6. **APOE ε4 genotype** — Alzheimer's risk modifier. Report only on explicit user opt-in with genetic counseling warning.
7. **Alcohol metabolism** — ALDH2 rs671 (East Asian flushing), ADH1B rs1229984. Real but narrow.
8. **Lactase persistence / caffeine metabolism** — LCT rs4988235, CYP1A2 rs762551. Small real effects.
9. **Mitochondrial + Y haplogroup** — ancestry, some neuromuscular implications. Informational.

### Tier C — display as "for fun" only, do NOT drive recommendations

10. **"Fitness genes"** (ACTN3 R577X, ACE I/D) — ACTN3 explains <1% of elite sprint-time variance (precisionnutrition.com/genetic-testing-ebook/found-exercise). No training implication for general users.
11. **"MTHFR methylation"** — CDC states C677T/A1298C do not warrant special methylated-folate supplements (cdc.gov/folic-acid/data-research/mthfr/index.html). Display the genotype; do NOT recommend supplements.
12. **Nutrigenetic diet plans** — systematic review (PMC8728558) shows no reliable outcome improvement. Disclose explicitly.

---

## AlphaFold + AlphaMissense integration strategy

Only ~1–2% of 23andMe SNPs are missense coding variants, but this is exactly where ClinVar is often silent and structural context adds signal.

**Data sources**
- **AlphaMissense** (Cheng et al., *Science* 2023, DOI 10.1126/science.adg7492). Predictions for all ~71M human missense substitutions downloadable from Zenodo 8208688 (https://zenodo.org/records/8208688) and integrated in Ensembl VEP via the AlphaMissense plugin (ensembl.info/2024/05/24/integration-of-alphamissense-scores-into-ensembl/).
- **AlphaFold DB** — structures via UniProt accession. Accessible through the repo's `database-lookup` skill.

**What we do with it**
1. **VEP pass** on the user's VCF → annotate each missense variant with AlphaMissense score (likely benign / ambiguous / likely pathogenic) and pLDDT at the mutated residue.
2. **Tiering rule** — only surface an AlphaMissense "likely pathogenic" finding if pLDDT at that residue is ≥70 (confident region). Otherwise tag as "low-confidence structural context."
3. **Structural visualization** — for any missense hit, render the AlphaFold structure with `py3Dmol` embedded in the Streamlit dashboard:
   - Colored by pLDDT
   - Mutated residue highlighted (sticks + sphere)
   - Surface distance to known functional sites (pull from UniProt features)
4. **Do NOT use AlphaMissense for**: indels, splice variants, synonymous changes, non-coding or regulatory variants, CNVs — label these categories as "not covered" rather than hiding them.

**Complementary**: the repo's `esm` skill wraps ESM protein language models. For variants where AlphaMissense is ambiguous, a zero-shot ESM likelihood-ratio gives a second opinion. Report both when they disagree.

---

## Evo 2 (Arc Institute) — genomic foundation model layer

**"The Stripe guys" model**: Arc Institute was co-founded by Patrick Collison (Stripe CEO), Silvana Konermann, and Patrick Hsu. Their flagship biological model is **Evo 2** — a 40 B-parameter DNA foundation model with a 1 Mb context window trained on 9.3 T nucleotides spanning all domains of life. Published in *Nature* (2025–2026) after a February 2025 bioRxiv preprint (arcinstitute.org/tools/evo, nature.com/articles/s41586-026-10176-5).

### Why it's relevant to this dashboard

AlphaMissense covers **missense only** (~1–2 % of 23andMe SNPs). Evo 2 operates at single-nucleotide resolution over the whole genome, so it fills the gap where AlphaMissense and ClinVar are silent:

1. **Non-coding variants** — the majority of GWAS hits sit in regulatory regions. Evo 2 zero-shot likelihood scores correlate with functional impact without task-specific fine-tuning (arcinstitute.org/news/evo2).
2. **BRCA1 + APOE** — explicitly benchmarked. Evo 2's variant scores at the APOE locus track Alzheimer's-risk contribution; cross-species validation on domesticated-animal variants hit AUROC 0.921.
3. **EVEE classifier** (bioRxiv 2026) on top of Evo 2 embeddings achieves 0.997 AUROC on 833 k ClinVar SNVs and generalizes zero-shot to indels at 0.991 AUROC — exactly the categories AlphaMissense doesn't cover (biorxiv.org/content/10.64898/2026.04.10.717844v1).

### How we use it — Tier B, research-grade

- **Scope**: non-coding SNPs, indels, and missense variants flagged as AlphaMissense "ambiguous." Never the sole basis for a Tier A clinical recommendation.
- **Execution path** (user picks at setup):
  - **API** — Arc / NVIDIA NIM-hosted inference; send rsID + ±1 kb flanking sequence fetched from a local GRCh38 reference, receive a likelihood score. Still only sequence windows go out, never the user's full genotype.
  - **Local GPU** — Evo 2 7 B checkpoint runnable on a single 24 GB consumer GPU; 40 B requires H100-class. Weights on HuggingFace (`arcinstitute/evo2_7b` and similar).
  - **Precomputed** — use EVEE's public ClinVar predictions where the variant is already covered (zero cost, zero inference).
- **UI**: a single "genomic-model likelihood" column on the variant table, color-graded, with a "research-tier" badge. Click-through shows the paper + the exact Evo 2 score vs. the reference allele.
- **What NOT to do**: do not generate prescriptive recommendations from Evo 2 scores alone; do not retrain or fine-tune Evo 2 on user data; do not send more than local-reference flanking sequence context to any hosted endpoint.

### Decision

**Include Evo 2 as a Phase 2 add-on** alongside AlphaMissense, gated to non-coding + indel + VUS variants. Ship with EVEE's precomputed ClinVar scores first (no infra), then add API / local inference in Phase 3. This is strictly additive — the Tier A pharmacogenomics and validated PRS pipeline ship without Evo 2.

---

## Skills from this repo mapped to dashboard stages

| Stage | Skill used | How |
|---|---|---|
| Ingest / parse | `pysam`, `biopython` | VCF parsing, genomic coords |
| Variant annotation | `database-lookup` | ClinVar, ClinPGx, GWAS Catalog, UniProt, AlphaFold DB via one skill |
| Genomics lookups | `gget` | Ensembl/VEP/BLAT REST fallback |
| REST API utils | `bioservices` | backup for ~40 bio REST APIs |
| Knowledge graph | `primekg` | gene → drug / disease / phenotype routing |
| Protein structure | `esm` | complementary variant effect prediction |
| Literature evidence | `paper-lookup`, `literature-review` | top 3 papers per finding, cached |
| Evidence evaluation | `scientific-critical-thinking` | GRADE-framed tier assignment logic |
| Visualization | `scientific-visualization`, `matplotlib`, `seaborn` | PRS percentile charts, karyotype plots |
| Dashboard composition | `infographics` | one-page summary cards |
| Clinical-style report | `clinical-reports`, `treatment-plans`, `pdf` | printable PDF export |
| Data manipulation | `polars`, `polars-bio` | fast local joins across annotation tables |
| Optional compute | `modal` | if AlphaFold inference is ever needed (usually just fetch from DB) |

**Gaps — no existing skill covers these; build lightweight in-app**
- 23andMe → VCF conversion (use the `snps` pypi package directly, 1 file)
- AlphaMissense bulk TSV slicing (1 file + local parquet)
- PGS Catalog scoring file loader + genotype scoring math (1 file, use `pgsc_calc` or custom)
- py3Dmol Streamlit embed (20 lines)
- Local encrypted vault for genotype file (use `cryptography.fernet`, 1 file)

---

## Privacy / compliance

- **Raw genotype file** is encrypted at rest with a key derived from a user-chosen passphrase (Argon2 KDF + Fernet). Never leaves disk.
- **Outbound queries** send only rsIDs, gene symbols, or variant strings (e.g., `rs429358`, `APOE`, `NM_000041.3:c.388T>C`) — never the full genotype array or haplotypes.
- **No third-party LLM calls with raw data**. If the app uses an LLM for narrative generation, it receives only already-annotated, de-identified summaries (tier + finding + citation), never the genotype.
- **GINA** (US Genetic Information Nondiscrimination Act, 2008) protects against employment/insurance discrimination but does NOT cover life, disability, or long-term-care insurance — display this warning on first run.
- **23andMe 2023 breach** (credential-stuffing, ~6.9M users exposed via DNA-Relatives; ICO £2.31M fine — ico.org.uk/about-the-ico/media-centre/news-and-blogs/2025/06/23andme-fined-for-failing-to-protect-uk-users-genetic-data/) informs the local-first design: do not build a cloud account system.
- **Medical disclaimer** on every Tier A card: "Informational, not medical advice. Share with a clinician before any action."

---

## Deliverables — 3-day sprint

Prereq (hour 0, parallel downloads while scaffolding): fetch ClinVar VCF, AlphaMissense Zenodo 8208688 slice for the user's variant set, PGS Catalog harmonized scoring files for the 5 conditions, EVEE precomputed ClinVar scores, GRCh38 reference. Cache everything to local parquet/duckdb once.

### Day 1 — end-to-end thin slice + Tier A backbone

- `pyproject.toml`, `uv` env, Streamlit + DuckDB + SQLCipher + py3Dmol wired
- `app/privacy/vault.py` — Argon2 KDF + SQLCipher, genotype-file encrypt/decrypt round-trip with test
- `app/ingest.py` — 23andMe TSV → VCF via `snps`, load into DuckDB variants table
- `app/annotate/clinvar.py` — join ClinVar P/LP variants against user VCF
- `app/annotate/pharmgkb.py` — all 10 CPIC Level A pairs (rules-based lookup, no ML)
- `app/score/evidence_tier.py` — Tier A/B/C classifier with citation attachment
- `app/report/dashboard.py` — Streamlit minimal: upload flow, variant table, one Tier A card
- **Exit criterion**: upload synthetic 23andMe file with `rs429358` + `rs1799853` + `rs1057910` + `rs9923231`, see APOE ε4 (opt-in gated) and warfarin CYP2C9/VKORC1 cards with CPIC citations.

### Day 2 — PRS + AlphaMissense + AlphaFold + Evo 2 precomputed

- `app/score/prs.py` — PGS Catalog harmonized scoring for CAD (Khera), breast (Mavaddat 313), T2D, AFib, prostate; percentile + ancestry caveat banner
- `app/annotate/alphamissense.py` — local Zenodo-slice lookup, pLDDT gating at variant residue
- `app/annotate/evee_evo2.py` — join EVEE precomputed ClinVar scores for non-coding + VUS + indels
- `app/enrich/alphafold_struct.py` — fetch PDB by UniProt accession, cache locally
- `app/report/structure_view.py` — py3Dmol Streamlit embed, residue highlighted, colored by pLDDT
- `app/enrich/esm_crosscheck.py` — ESM zero-shot LLR for ambiguous AlphaMissense calls (via repo's `esm` skill, CPU inference fine for single-variant queries)
- **Exit criterion**: render BRCA1 p.Arg1699Trp on its AlphaFold structure in the browser; variant table shows AlphaMissense class, EVEE score, ESM delta side by side.

### Day 3 — Tier B/C + export + hardening

- `app/annotate/tier_b.py` — HLA disease associations (B27, DQ2/DQ8, DQB1*06:02, B57:01), APOE ε4 opt-in gate, ALDH2 rs671, LCT rs4988235, CYP1A2 rs762551
- `app/annotate/tier_c.py` — ACTN3, MTHFR, DNA-diet cards with CDC / meta-analysis rebuttal URLs prewired
- `app/report/export_pdf.py` — clinical-style PDF via repo's `clinical-reports` + `pdf` skills
- `app/privacy/query_proxy.py` — outbound allowlist (rsIDs / gene symbols / UniProt accessions only); mitmproxy regression test asserts no full genotype leaves
- `tests/` — pytest on ingest, tiering, PRS scoring, vault round-trip, debunked-claim regression (MTHFR/ACTN3 must land Tier C), golden-variant e2e
- `README.md` — privacy model, disclaimer, GINA notice, 23andMe-breach lessons
- **Exit criterion**: full report renders for a real 23andMe upload, PDF exports, mitmproxy run shows no raw genotype in traffic, all tests green.

### Deferred past the 3-day sprint (intentionally out of scope)

- Live Evo 2 inference (API or local 7 B checkpoint) — EVEE precomputed covers MVP; add when a variant outside EVEE's coverage surfaces
- Lab-PDF upload + statin-cross-reference
- Wearable import (Apple Health / Oura)
- Ancestry-aware PRS recalibration pipeline
- Offline snapshot + restore

---

## Critical files to create (Day 1–3)

- `dna-dash/pyproject.toml`
- `dna-dash/app/ingest.py`
- `dna-dash/app/annotate/{clinvar,pharmgkb,alphamissense,evee_evo2,tier_b,tier_c}.py`
- `dna-dash/app/enrich/{alphafold_struct,esm_crosscheck}.py`
- `dna-dash/app/score/{prs,evidence_tier}.py`
- `dna-dash/app/report/{dashboard,structure_view,export_pdf}.py`
- `dna-dash/app/privacy/{vault,query_proxy}.py`
- `dna-dash/tests/test_{ingest,evidence_tier,prs,vault,privacy_egress,golden_variant}.py`
- `dna-dash/tests/fixtures/mock_23andme.txt`
- `dna-dash/README.md`

---

## Verification

1. **Unit tests**: `pytest` green for ingest, evidence tiering, PRS scoring, vault encrypt/decrypt round-trip
2. **Golden-variant end-to-end**: feed a synthetic 23andMe file containing `rs429358` (APOE ε4) + `rs1799853` (CYP2C9*2) + `rs1057910` (CYP2C9*3) + `rs9923231` (VKORC1); assert dashboard produces:
   - APOE ε4 heterozygote card (Tier B, opt-in gated)
   - CYP2C9/VKORC1 warfarin dosing recommendation (Tier A, CPIC citation present)
3. **AlphaFold rendering**: load a known pathogenic missense (`BRCA1 p.Arg1699Trp`), confirm py3Dmol shows the residue highlighted on the AlphaFold structure with pLDDT >70 in view
4. **Privacy check**: run with mitmproxy; confirm no outbound request contains more than an rsID list or gene symbol — no full genotype array ever appears in traffic
5. **Evidence-tier sanity**: seed the annotation pipeline with known debunked claims (MTHFR C677T, ACTN3 R577X); confirm both land in Tier C with the CDC / precision-nutrition rebuttal URLs attached to the card
6. **Offline mode**: disconnect network; confirm the preloaded AlphaMissense slice + cached ClinVar + PGS scoring files still produce a full report

---

## Appendix — repo improvements (deferred from earlier turn)

The earlier turn's repo-improvement work (scanner refactor, CI lint/test, frontmatter validator, 15-file boilerplate cleanup) is still valid and independent of this dashboard. Recommend it ship as a separate PR **after** Phase 1 of the dashboard, since Phase 1 will exercise the skills and surface any gaps worth addressing in the repo.
