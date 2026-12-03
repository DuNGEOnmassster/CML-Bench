# Explorer catalog

Build with `python3 -m dataset_sources.explorer_data.build_catalog`. Generated files live under the ignored `dataset_sources/work/corpus/explorer/` directory.

`catalog.sqlite` stores provider editions/marked work units, normalized metadata, source paths and evidence links. `summary.json` contains counts by source, language and category. `preview.json` provides a stratified sample of up to 40 real records per indexed source and additionally retains every indexed Chinese (`zh`) provider record, with ID deduplication. Add `--with-preview-excerpts` to export the matching `preview-details.json` for an online sample reader.

The Python interface is `read_summary(db)`, `query_catalog(db, q='', source='', language='', category='', limit=40, offset=0)` and `record_detail(db, record_id, repo_root)`. These merge worker counts from a neighboring `segment-stats.json` when present. The worker snapshot may contain `validated_research_segments`, `benchmark_ready_segments`, `per_source`, and a `records` mapping keyed by stable record ID or local path. Detail loading reads the original local body and returns up to six contiguous excerpts with language-aware lexicon suggestions. Excerpts include exact offsets into a whitespace-normalized source body, and are explicitly heuristic reading suggestions rather than benchmark emotion labels. English, German, Japanese and Chinese have lightweight reading-navigation lexicons; other languages retain readable excerpts with an `unscored` label.

Counts keep three different concepts separate:

- `independent_source_count`: distinct providers sharing an exactly normalized body, with this record's own provider always counted. No bibliographic match is promoted into this figure.
- `candidate_source_count`: title/author/language fingerprint matches requiring work and edition review.
- `valid_segment_count`: finalized worker output, initially `null` because acquisition does not establish segmentation quality.

OCR records remain visible in source totals but are not searchable until the worker indexes individual items. Source totals are acquisition units, and their sum does not establish canonical-work uniqueness. Soranoha's provider source-content hash is not used for cross-source comparison because its normalization contract differs from the audited normalized TEI-body hashes.
