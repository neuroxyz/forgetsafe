# Quickstart

## In Python, offline

```python
from forgetsafe import ForgetRequest, forget
from forgetsafe.forget.resolve import ItemScope
from forgetsafe.testing.fixtures import (
    make_memory_graph,
)  # deterministic fakes: no model, no network

memory = make_memory_graph()
turn = memory.add_turn("u1", "s1", "user", "I adore Zebramark the pet. I like green tea.")
memory.end_session("u1", "s1")  # facts, profile, summaries, embeddings

result = forget(
    memory,
    ForgetRequest(
        tenant_id="tenant-a", user_id="u1", dry_run=False, scope=ItemScope(ids=[turn.id])
    ),
)
print(result.status, result.certificate.status)  # completed VERIFIED
```

`dry_run` defaults to `True`: without it you get the plan (ids and kinds only) and nothing changes.

## With a real model

```python
from forgetsafe.pipeline.llm import OpenAICompatibleLLM  # OpenAI, vLLM, Ollama, LM Studio
from forgetsafe.pipeline.embedder import SentenceTransformerEmbedder  # pip install "forgetsafe[st]"
from forgetsafe import MemoryGraph
from forgetsafe.stores.sqlite import SqliteTextStore
from forgetsafe.stores.vector.numpy import NumpyVectorStore

memory = MemoryGraph(
    SqliteTextStore("sqlite:///text.db"),
    NumpyVectorStore("vectors.npz"),
    OpenAICompatibleLLM("llama3.1", base_url="http://localhost:11434/v1"),
    SentenceTransformerEmbedder(),
    "sqlite:///lineage.db",
    tenant_id="tenant-a",
)
```

## As a service

```bash
docker compose up --build -d        # API + PostgreSQL (lineage) + Qdrant (vectors)
python examples/quickstart_demo.py  # plants a secret, forgets it, checks the signed certificate
```

The demo takes a few seconds once the images are built (about 25 s to build the API image the first time).
Change `FORGETSAFE_API_KEYS` in `docker-compose.yml` before exposing the API; the format is `tenant:key,tenant2:key2`.

```bash
curl -H "X-API-Key: demo-key" -X POST localhost:8080/v1/forget -H 'content-type: application/json' \
  -d '{"user_id":"u1","scope":{"kind":"subject","type":"person","value":"my ex"}}'     # dry run
curl -H "X-API-Key: demo-key" -X POST localhost:8080/v1/forget/<request_id>/confirm
curl -H "X-API-Key: demo-key" "localhost:8080/v1/certificates/<certificate_id>?format=html" > cert.html
```

## From the command line

```bash
export FORGETSAFE_HOME=~/.forgetsafe FORGETSAFE_TENANT=acme
forgetsafe forget --user u1 --subject "person:my ex"           # dry run (default)
forgetsafe confirm <request_id>
forgetsafe cert <request_id> --html cert.html --out cert.json
forgetsafe lineage <item_id>
forgetsafe compact
```

Without `FORGETSAFE_LLM_BASE_URL` the CLI and server use the offline fake model, which is only suitable for demos.
