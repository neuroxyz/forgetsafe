"""Forget one message from a real Mem0 instance and print the certificate (offline)."""

import tempfile

from forgetsafe.forget.resolve import ItemScope
from forgetsafe.integrations.mem0 import ForgetSafeMem0, build_offline_memory, close_memory
from forgetsafe.testing.fake_llm import FakeLLM

with tempfile.TemporaryDirectory() as tmp:
    memory = build_offline_memory(tmp)  # local Qdrant + SQLite history, fake model, no network
    fs = ForgetSafeMem0(memory, tenant_id="demo", llm=FakeLLM())
    secret = fs.add("I adore Zebramark the pet.", user_id="ann", run_id="s1")["forgetsafe"]
    fs.add("I like green tea.", user_id="ann", run_id="s1")

    result = fs.forget(ItemScope(ids=secret["raw_item_ids"]), user_id="ann")
    cert = result.certificate
    print("certificate:", cert.status.value, cert.status_reasons)
    print("stores:", [(n.store, n.deleted, n.removed) for n in cert.store_notes])
    print("left:", [m["memory"] for m in fs.get_all(filters={"user_id": "ann"})["results"]])
    close_memory(memory)
