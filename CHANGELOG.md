# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-01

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

### Known limitations
See `benchmarks/KNOWN_LIMITATIONS.md` and the documentation's Limitations page.
