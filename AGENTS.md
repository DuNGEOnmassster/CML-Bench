# CML-Bench Agent & Cloud Operations Guide

These instructions apply to both local agents and cloud Codex runs (ChatGPT Codex Cloud mobile/web and the personal Sweety cloud VM).

## Project Goal & Accounting Rules

- Target: expand globally redistributable, legally compliant literary originals (novels, prose fiction, stage plays, screenplays) until `validated_research_segments` reaches **10,000,000** (exact deduplicated 500–2,400 character source spans).
- Always keep `benchmark_ready_segments = 0` and `release_ready = false` until formal rights/identity/leakage release approval.
- Never lower the 500–2,400 character threshold, create overlapping windows, or convert Traditional Chinese to Simplified Chinese to fabricate extra segments.
- Never admit pirated web novels, commercial copyrighted screenplays, NC/ND-restricted corpora (e.g., Xikao NC, Folger NC), or Common Pile Bronze OCR into the research pool.
- Always run isolated temporary SQLite E2E validation plus the full unit test suite before any production enqueue or PR/branch commit.
- Never replace, truncate, or rebuild the active local production SQLite (`dataset_sources/work/pipeline/segments.sqlite3`).

## Quick Cloud / Mobile Commands

Run from the repository root (`CML-Bench` / `repository/`):

1. Check live progress and gap to 10M (no local 30 GB DB required):
   ```bash
   python3 -m dataset_sources.cloud_ops status
   ```
2. Run all unit & catalog tests:
   ```bash
   python3 -m dataset_sources.cloud_ops verify
   ```
3. Expand native Simplified Chinese original fiction (SCP-CN, CC BY-SA 3.0, zero script conversion):
   ```bash
   python3 -m dataset_sources.cloud_ops expand-zh-simplified --min-rating 20 --limit 300
   ```
4. Expand revision-pinned zh.wikisource globally PD stage plays & novels (CC BY-SA 4.0):
   ```bash
   python3 -m dataset_sources.cloud_ops expand-zh-wikisource --slugs <slug1> <slug2>
   ```

See `dataset_sources/CLOUD_CONTROL.zh.md` for full mobile workflow instructions (ChatGPT Codex Cloud & WeChat Sweety Cloud Workshop) and `dataset_sources/ROADMAP.zh.md` for the latest production checkpoint.
