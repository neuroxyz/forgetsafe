"""Forget one memory from a LangGraph store, including what was written from it (offline)."""

from langgraph.store.memory import InMemoryStore

from forgetsafe.forget.execute import forget
from forgetsafe.forget.resolve import ForgetRequest, ItemScope
from forgetsafe.integrations.langgraph import ForgetSafeStore
from forgetsafe.testing.fake_embedder import FakeEmbedder

fake = FakeEmbedder()
inner = InMemoryStore(
    index={"embed": lambda ts: [v.tolist() for v in fake.embed(ts)], "dims": 64, "fields": ["text"]}
)
store = ForgetSafeStore(inner, tenant_id="demo")

ns = ("memories", "alice", "notes")
store.put(ns, "pet", {"text": "I adore Zebramark the pet."})
store.put(ns, "tea", {"text": "I like green tea."})

# LangGraph does not tell the store what the agent read, so declare it.
with store.track_context():
    notes = store.search(ns, query="what does Alice like?", limit=5)
    store.put(
        ("memories", "alice", "summary"), "s1", {"text": " | ".join(n.value["text"] for n in notes)}
    )

pet = store.get(ns, "pet")
assert pet is not None
request = ForgetRequest(
    tenant_id="demo",
    user_id="alice",
    scope=ItemScope(ids=[store.lineage_id(pet) or ""]),
    requested_by="alice",
    dry_run=False,
)
result = forget(store.memory, request)
print(result.certificate.status.value if result.certificate else "no certificate")
print("summary left:", store.get(("memories", "alice", "summary"), "s1"))  # derived, so deleted
print("tea left:", store.get(ns, "tea") is not None)
