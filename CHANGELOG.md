# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.1] - 2026-12-02

### Added
- `FactScope`: forget facts and cut only the stating sentence out of the message they came from, keeping the message's other facts. A fact that
  is not worded the same way in its message cannot be cut out, so that message is removed whole. The request (ids only) is kept between the plan and the confirmation.

### Changed
- MCP `plan_forget` uses `FactScope` for facts by default, and lists any other memories the plan would remove in `also_removed`, with a short preview, so the person can approve it knowingly.
  `include_sources=false` still forgets the facts alone.

### Fixed
- Forgetting one fact through the MCP server also deleted unrelated facts that were extracted from the same message.

## [0.2.0] - 2026-12-02

### Added
- MCP server (`forgetsafe-mcp`, `forgetsafe mcp`, extra `mcp`): `remember`, `end_session`, `recall`, `plan_forget`, `confirm_forget` and
  `get_certificate` over stdio, for Claude Code, Codex and other MCP clients. Deleting takes a plan and then a confirmation, and plans and
  certificates carry no memory text. `plan_forget` adds the source message of any fact it is given, so the information does not stay in the store.

## [0.1.0] - 2026-12-02

### Added
- Lineage graph (SQLite or PostgreSQL) of items, derivations and **context lineage**, with recursive-CTE closure
  (100k items in about 0.3 s on SQLite), per-item classification (fully tainted, mixed, context only) and salted,
  per-tenant hashing.
- Text and vector stores with honest deletion reporting: SQLite, numpy, FAISS (flat and HNSW), Chroma, Qdrant and
  pgvector, each with `compact()` and `residual_risk()` where deletion is not immediate.
- A small agent memory pipeline (fact extraction with subject tags, summaries, incremental profile, embeddings,
  retrieval with cache lineage, a minimal answering agent) that records lineage on every step, plus deterministic
  fakes for offline use.
- Forget engine: eight scope types (item, session, time, subject, origin, user, natural language, supersede),
  dry-run plans with cost estimates, write-ahead execution with crash-safe `resume()`, rederivation of mixed items
  from clean inputs, a per-user writer lock and commit-time guards, and a content-free audit record per request.
- Verification: structural, content (exact, fuzzy and embedding) and behavioural checks, and Ed25519-signed deletion
  certificates with HTML rendering, conservative status (`VERIFIED`, `VERIFIED_WITH_PENDING`, `FAILED`, `INCOMPLETE`)
  and escalation of failed requests.
- Integrations for Mem0, Letta (Python 3.11+, PostgreSQL) and LangGraph, each documented with the stores it uses and the
  gaps in the library's own delete.
- REST API (FastAPI) with per-tenant API keys, rate limiting and an allow-list log filter; Typer CLI; Dockerfile and
  compose setup with PostgreSQL and Qdrant.
- ForgetBench: a seeded synthetic benchmark with baselines, held-out calibration, bootstrap confidence intervals and an
  integration comparison.
- Documentation site, examples and a threat model.
- Backup registry (`register_backup`, `list_backups`, `retire_backup`), with REST and CLI commands. A certificate stays
  `VERIFIED_WITH_PENDING` while a backup taken before the deletion can still hold the data, and `recheck` /
  `recheck_pending` issue a new signed certificate (`previous_certificate_id`) once backups expire or are retired.
- `supersede_restatements` policy (default on): superseding a fact also removes other facts that share a named entity with it.
- ForgetBench: natural-language requests with accepted candidates (`FSC`), `benchmarks.real` for a real model and embedder,
  `benchmarks.judge_check` for measuring the behavioural judge on labelled answers.
- Documentation: introduction, architecture, installation and backups pages.

### Changed
- An embedding hit on a live, known item counts as a trace only when its text shares wording with the forgotten material or is a
  near copy (similarity 0.97). The benchmark calibrates the threshold on near-copies only.
- The behavioural judge prompt carries worked examples of denial and correction answers, and a leak needs 2 of 3 verdicts.
- Role references such as "my brother" no longer count as identifying spans.

### Fixed
- Entity-extraction prompts for natural-language requests and probes now state the JSON shape; a hosted model crashed on them.
- The fake judge no longer flags a different person's templated sentence as a leak.

### Known limitations
See `benchmarks/KNOWN_LIMITATIONS.md` and the documentation's Limitations page.
