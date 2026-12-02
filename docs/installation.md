# Installation

ForgetSafe needs **Python 3.10 or newer**. It is published on [PyPI](https://pypi.org/project/forgetsafe/).

## Install

```bash
pip install forgetsafe              # core library
pip install "forgetsafe[server]"    # + REST API and the forgetsafe command
pip install "forgetsafe==0.2.1"     # pin a release
```

To try an unreleased change, install from GitHub: `pip install "forgetsafe[server] @ git+https://github.com/neuroxyz/forgetsafe"`.

From a local clone:

```bash
git clone https://github.com/neuroxyz/forgetsafe && cd forgetsafe
python -m venv .venv && source .venv/bin/activate
pip install -e ".[server]"
```

Check it:

```bash
python -c "import forgetsafe; print(forgetsafe.__version__)"
forgetsafe --help          # needs the server extra
python examples/standalone_demo.py
```

The demo uses the offline fakes and needs no model, network or API key.

## Extras

The core install is enough for the library with the built-in SQLite and numpy stores. Add extras only for what you use.

| Extra | Adds | Use it for |
|---|---|---|
| `server` | FastAPI, uvicorn, Typer | REST API and the `forgetsafe` command |
| `mcp` | the MCP SDK | the [MCP server](mcp.md) for Claude Code, Codex and other clients |
| `st` | sentence-transformers | a real local embedder |
| `faiss`, `chroma`, `qdrant`, `pgvector` | the vector store client | that backend |
| `mem0`, `letta`, `langgraph` | the framework | its [integration](integrations/index.md) (`letta` needs Python 3.11+) |
| `bench` | matplotlib | benchmark plots |
| `docs` | mkdocs-material | building this site |
| `dev` | pytest, ruff, mypy | development |
| `all` | every extra except `bench`, `docs`, `dev` | trying everything |

Combine them: `pip install "forgetsafe[server,st,qdrant]"`.

## Docker

```bash
git clone https://github.com/neuroxyz/forgetsafe && cd forgetsafe
docker compose up --build -d      # API on :8080, PostgreSQL with pgvector, Qdrant
curl localhost:8080/healthz
python examples/quickstart_demo.py
```

The compose file ships a demo API key (`demo:demo-key`) and offline fake models. **Change the key before exposing the port.**

### The published image

A prebuilt image of the REST API is on GitHub's container registry. It needs no clone and no login:

```bash
docker run -d -p 8080:8080 \
  -e FORGETSAFE_API_KEYS="acme:change-me" \
  -v forgetsafe-data:/data \
  ghcr.io/neuroxyz/forgetsafe:0.2.1
curl localhost:8080/healthz
```

Tags are the release numbers and `latest`. Data lives in the `/data` volume, and the process runs as a non-root user. The image uses the offline test models until you set
`FORGETSAFE_LLM_BASE_URL` and `FORGETSAFE_LLM_MODEL`, and it does not include the MCP server (use the PyPI package for that). Change the API key before exposing the port.

## Configuration

The library needs none. The service and CLI read `FORGETSAFE_*` variables.

| Variable | Purpose | Default |
|---|---|---|
| `FORGETSAFE_API_KEYS` | `tenant:key,tenant2:key2` | required: the API will not start without it |
| `FORGETSAFE_DB_URL` | lineage database (SQLite or `postgresql+psycopg://...`) | SQLite in `FORGETSAFE_HOME` |
| `FORGETSAFE_HOME` | data directory | `~/.forgetsafe` |
| `FORGETSAFE_VECTOR` | `numpy`, `faiss`, `chroma`, `qdrant` or `pgvector` | `numpy` |
| `FORGETSAFE_QDRANT_URL`, `FORGETSAFE_PG_URL` | vector store location | none |
| `FORGETSAFE_LLM_BASE_URL`, `FORGETSAFE_LLM_MODEL` | OpenAI-compatible endpoint and model | offline fake |
| `FORGETSAFE_EMBEDDER` | `fake` or `st` | `fake` |
| `FORGETSAFE_RATE_LIMIT` | requests per minute per key | 120 |

The fakes are for tests and demos. A real deployment sets the LLM and embedder; use a capable model (7B or larger, or a hosted one).

### Secrets to set before production

```bash
export FORGETSAFE_SIGNING_KEY="$(python -c 'import base64,os;print(base64.b64encode(os.urandom(32)).decode())')"
export FORGETSAFE_MASTER_SALT="$(python -c 'import secrets;print(secrets.token_hex(32))')"
```

* `FORGETSAFE_SIGNING_KEY` is the Ed25519 seed that signs certificates. Without it a key is generated into the database
  next to the data it vouches for, which is only acceptable for development. Keep the value and publish the public key
  (`/v1/signing-key`) so certificates stay verifiable.
* `FORGETSAFE_MASTER_SALT` derives the per-tenant hashing salts (or set `FORGETSAFE_SALT_<tenant>` for each). Losing a
  salt means old subject hashes can no longer be matched, so back it up in a secret store.

## Next

[Quickstart](quickstart.md) to run your first deletion, [Architecture](architecture.md) for how it fits together, and
[Stores](stores.md) for the physical-deletion behaviour of each backend.
