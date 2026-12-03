# MovieSum-independent literary source expansion

This directory adds **source research, real metadata discovery, and a runnable
rights-reviewed local preparation pipeline** for screenplays, stage plays, and
novels. It does not claim that discovered books are licensed worldwide, or that
prepared text blocks are a completed benchmark. MovieSum is explicitly excluded.

- [Source registry](registry.json): 31 channels, including excluded/metadata-only
  routes, with primary-source evidence reviewed through 2026-11-06.
- [Research and dataset roadmap (中文)](ROADMAP.zh.md): priorities, scope, proposed
  scale, acquisition, annotation, split design, and acceptance criteria.
- [Rights and intake specification](RIGHTS.md): per-asset review and license layers.
- [Survey reports](reports/): observed metadata counts and response checksums;
  candidates must not be described as cleared works or released examples.
- [CML Literary Atlas](explorer/README.md): local full-catalog dashboard and
  bounded private-site snapshot with source, language, category, identity and
  excerpt provenance.
- [Continuous worker guide (中文)](WORKER.zh.md): audited queue, exact-deduplicated
  research spans, checkpoints, quotas and the 10M segment target.

No paid model calls, credential lookup, automatic publishing, or correspondence
with rightsholders is performed by these commands. Full-text acquisition is an
explicit, local-only command and never makes an asset release-ready by itself.

## 0. Browse and continue the audited local corpus

Build the 219,479-record searchable catalog and bounded reading sample:

```sh
python3 -m dataset_sources.explorer_data.build_catalog --with-preview-excerpts
cd dataset_sources/explorer
npm ci
npm run sync-data
npm run build
python3 server.py
```

The local server at `http://127.0.0.1:8787` pages through the full SQLite catalog.
The hosted snapshot ships only aggregate statistics plus a stratified 480-record
sample; it never uploads the local 307 MB catalog or 55 GB corpus.

The current-user macOS LaunchAgent can be inspected and managed from the
repository root:

```sh
python3 -m dataset_sources.worker_service status
python3 -m dataset_sources.worker status
python3 -m dataset_sources.worker_service stop
```

The 10M target means quality-passed, globally exact-deduplicated source spans,
not ten million books. `benchmark_ready_segments` remains a separate counter;
the worker never upgrades rights or admits Bronze OCR automatically.

## 1. Discover candidates (Python 3.10+, standard library only)

From the repository root:

```sh
python -m dataset_sources.discover --out dataset_sources/work/survey
```

Implemented connectors:

| Connector | What it actually reads | What it does not establish |
|---|---|---|
| Gutenberg | Official weekly CSV; subjects select fiction/drama/screenplay candidates | Literary form, original year, edition identity, global rights |
| DraCor | API v1 corpus inventory and each corpus's play catalog | Per-work rights; all corpora do **not** share a license |
| ELTeC | Official English/French/German metadata TSVs by default | Rights for every digitization/translation; global PD |
| Wikidata (optional) | Bounded 500-relation sample of films and their source works | Screenplay access or text licenses; not an exhaustive/random film census |

Use `--sources gutenberg dracor eltec wikidata` to include the film/adaptation
sample; it is reported separately as `film_metadata`, never as screenplays.
Other registered sources are documented acquisition routes, **not implemented
crawlers**. Full-text ingestion is deliberately separate from discovery.
Gutenberg is queried through its sanctioned catalog endpoint, not scraped via
ebook pages. `--eltec-languages eng fra deu` selects TSV catalogs;
`--dracor-corpora ger rus fre` limits DraCor. Unknown/missing catalogs are errors,
not empty successful corpora. `--sources gutenberg eltec` avoids the drama API.

Responses are cached in `dataset_sources/work/cache` with URL, timestamp,
SHA-256 and ETag. Re-runs reuse verified bytes. `--refresh` explicitly refreshes
the snapshot. Output directories must be new, so old reports cannot silently
masquerade as current runs. Network failures produce `status: partial`, error
details and exit code 2; successful runs exit 0. Retry to a new output directory
to reuse completed responses. HTTP operations use 30-second timeouts, bounded
response sizes, a project User-Agent, and a minimum interval between requests.

Output: `candidates.jsonl`, small `sample.jsonl`, and `report.json`. Candidate
IDs identify provider records, **not deduplicated intellectual works**.
`release_eligible` remains false and `work_id` stays unset until review. A PG
`Issued` date is a catalog release date; it is never treated as an original
publication date. DraCor's normalized date is kept separate from its print date.

## 2. Acquire official bulk assets locally (opt-in)

`acquire.py` downloads only documented provider archives or the official
Gutenberg rsync mirror. It uses resumable `.part` files, writes URL/header/hash
receipts, validates ZIP paths and CRCs, and can emit member-level inventories.
Raw assets and reports stay under the gitignored `dataset_sources/work/corpus/`.

Inspect a plan before transferring data:

```sh
python -m dataset_sources.acquire --out dataset_sources/work/corpus plan \
  --source soranoha --source soranoha-plaintext \
  --source tcp-eebo --source tcp-ecco --source tcp-evans \
  --source common_pile_pre1929_filtered
```

Fetch keyed/proofread sources and the Gutenberg literary candidates discovered
in section 1:

```sh
python -m dataset_sources.acquire --out dataset_sources/work/corpus fetch \
  --source soranoha --source soranoha-plaintext \
  --source tcp-eebo --source tcp-ecco --source tcp-evans

python -m dataset_sources.acquire --out dataset_sources/work/corpus fetch \
  --source gutenberg \
  --candidates dataset_sources/work/survey-final/candidates.jsonl
```

The optional Bronze OCR pool is deliberately separate:

```sh
python -m dataset_sources.acquire --out dataset_sources/work/corpus fetch \
  --source common_pile_pre1929_filtered --timeout 3600
```

The recommended filtered Common Pile snapshot is pinned to 26 gzip shards
(about 16.6 GB compressed); its provider card reports 124,898 documents after
filtering and deduplication. The unfiltered `common_pile_pre1929` variant remains
available as 77 shards (about 25.3 GB compressed) and the provider reports about
137,127 records. Both variants contain all-subject OCR **volumes**, not 124,898
or 137,127 novels, and neither is automatically a quality-passed release. TCP
likewise contributes roughly 73,000 manually keyed
historical monographs across many genres, not 73,000 literary works. The locally
audited Soranoha snapshot contains 17,308 paired TEI/plaintext records (one empty
TEI body and one two-record content-hash duplicate cluster). Every scale
claim must therefore keep these counters separate:

1. downloaded provider records or archive members;
2. complete parsed editions;
3. deduplicated intellectual works;
4. rights-cleared, literary, quality-passed works.

Check local transfer state, then validate receipts/archives and write JSONL
member inventories:

```sh
python -m dataset_sources.acquire --out dataset_sources/work/corpus status
python -m dataset_sources.acquire --out dataset_sources/work/corpus verify
python -m dataset_sources.acquire --out dataset_sources/work/corpus inventory
```

`status` is intentionally lightweight: `present_unverified` means the planned
files and receipts are present, not that their bytes were rehashed. Use `verify`
for integrity. A plan SHA-256 detects accidental plan changes; it is not a remote
signature. For the two pinned Common Pile snapshots, the tracked acquisition
code additionally binds the official commit, shard count, byte total and full
shard-list fingerprint. Unknown future snapshots are labelled
`provider_enumeration_claim_unattested` until that evidence is reviewed.

Plan for more than 40 GB of compressed downloads before derived text, and much
more if all OCR is unpacked. Interrupted HTTP transfers retain their `.part`
files. Acquisition receipts prove which bytes were fetched; they do not replace
the item-level rights, identity, completeness, genre, OCR-quality, and duplicate
review below. Commercial TCP page images, Internet Archive borrowing/CDL files,
Books3/LibGen-style collections, and unlicensed script mirrors are outside this
pipeline.

## 3. Review identities, rights and exact assets

Follow [RIGHTS.md](RIGHTS.md). Store the reviewed UTF-8 assets and manifest under
`dataset_sources/work/intake/` (gitignored). An intake record binds the exact file
SHA-256 to the original/edition/translation rights, identity, creator IDs,
story family, evidence and reviewer. No source-wide `CC0` flag clears all texts.

Required identity fields:

| Field | Meaning |
|---|---|
| `record_id`, `edition_id` | Stable source-record and edition IDs |
| `work_id` | Canonical original work; translations/editions share it |
| `story_family_id`, `related_family_ids` | Cross-medium adaptations, remakes, series and links to old GT |
| `source_id`, `source_url` | Registered provider and canonical provenance |
| `kind` | `screenplay`, `stage_play`, `novel`, or `prose_fiction` |
| `language`, `creator_ids`, `genres`, `title` | Explicit bibliographic metadata |
| `identity_reviewed`, `is_translation` | Required booleans; no implicit defaults |
| `format`, `text_path` | `tei`, `cml`, or prose-only `text`; local path relative to manifest |
| `rights` | Hash-bound layered evidence, described in RIGHTS.md |

Use a versioned exclusion ledger even if empty. It has `schema_version: "1.0"`
and string arrays `record_ids`, `work_ids`, `story_family_ids`, `asset_sha256`.
Missing ledgers fail rather than silently disabling exclusions. Before real
evaluation, add the legacy GT-100 identities and all reviewed related families;
the example empty ledger is not decontamination.

## 4. Prepare local texts

```sh
python -m dataset_sources.prepare \
  --manifest dataset_sources/work/intake/manifest.jsonl \
  --exclusions dataset_sources/work/intake/exclusions.json \
  --out dataset_sources/work/prepared-v1
```

The command checks all rights layers, source policy, identity, asset hash and
path confinement before parsing. Missing/NC/ND/territorial/metadata-only rights
fail closed. A rights record is a curator assertion with evidence: the validator
does **not** determine whether its underlying legal assessment is true.

Parsers preserve typed blocks and source locators. TEI preserves explicit
speakers, narration, headings and stage directions. CML is accepted only for
actual screenplays. Plain text is prose-only; prose is never converted into fake
human-authored screenplay. Ambiguous mixed inline stage/speech, unsupported TEI
structures, malformed XML, DTDs and entities are rejected for review. Front/back
matter, cast lists and page/line-layout markers are not narrative body targets.
Whitespace normalization is recorded as parser version `literary-blocks-v1`;
keep the exact original asset privately for fidelity review.

Windows contain whole blocks without overlap. The default 2,000–24,000 bounds
are **Unicode characters, not model tokens**. Oversized blocks and short tails
are logged, never silently truncated. These provisional windows require later
scene/chapter/narrative-boundary review; they are not claimed equivalent to the
legacy 15–20-scene protocol.

Canonical work IDs, transitive story-family links, and exact normalized-text
duplicates create shared split components. Deterministic hashing gives an
approximate 80/10/10 work-family split; small corpora need not populate all three
splits. Exact duplicate editions are logged and emit only one copy. Related
family exclusions propagate transitively, including through excluded editions.
Adding newly discovered family links can change a component: freeze/reversion
the whole split manifest after identity review, never append blindly to a released
test set. Author overlap is reported; author holdout and fuzzy/cross-language
deduplication are **not yet implemented**.

Output files:

- `works.jsonl`: prepared edition metadata and original rights evidence.
- `segments.jsonl`: typed blocks, locators, hashes, split, license partition.
- `attribution.jsonl`: exact rights layers and credits, including ShareAlike.
- `rejections.jsonl`, `duplicate_editions.jsonl`, `window_rejections.jsonl`.
- `report.json`: separate work/family/edition/segment counts, source/kind/language
  coverage, dominant-work share, creator overlap and output/input checksums.

Rejected records or a zero-segment build return exit 2 **after** writing the
report. `release_ready` and `benchmark_ready` remain false. Summaries remain
null with `annotation_status: pending`. The module has no upload command.
The repository's MIT code license does not relicense any source text.

## 5. Reproducible, invented-text demonstration

```sh
python -m unittest discover -s dataset_sources/tests -v
python -m dataset_sources.prepare \
  --manifest dataset_sources/examples/manifest.jsonl \
  --exclusions dataset_sources/examples/exclusions.json \
  --allow-fixtures --min-chars 1 \
  --out dataset_sources/work/demo
```

The example manifest and short play are invented tests, not harvested data or
real rights clearance. They are rejected without `--allow-fixtures`; every
output retains `synthetic_fixture: true` and the report identifies fixture mode.
These examples must never enter corpus size claims.

## Relationship to the existing PRs and benchmark

This change is independent of PRs #1–#4 and targets `main`; it can be reviewed
without merging their MovieSum-dependent pipeline. Reuse their cleaning/audit
ideas only after reconciling schemas and rights. Their IMSDb/DailyScript/
SimplyScripts release claims do not grant the worldwide reuse requested here.

Existing model inference and metrics remain a **legacy screenplay-only** runner.
They are not wired to this heterogeneous corpus. The follow-on benchmark work
includes track-specific tasks, annotated test instances, nine-metric/code
reconciliation, modern-model baselines, human validation and confidence intervals.
See the roadmap for the ordered work and measurable completion gates.
