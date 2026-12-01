# Contributing

1. Create a virtualenv and run `pip install -e ".[dev]"`.
2. Install hooks with `pre-commit install`.
3. Before every commit run `ruff check .`, `ruff format --check .`, `mypy` and `pytest`; all must pass.
4. Use Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`, `perf:`), imperative mood, subject under 72 characters.
5. Every public function needs type hints, a docstring and a test. Tests must never call a real LLM or embedding API; use the fakes in `forgetsafe.testing`.
6. Comments explain why, not what.

## Privacy invariants

- Forgotten content is never written to logs, audit records, certificates, error messages or exceptions; only salted hashes and ids.
- Every deletion is idempotent and crash-safe.
- When removal from a store cannot be guaranteed, the certificate must say so.
