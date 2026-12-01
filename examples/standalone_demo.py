"""ForgetSafe on its own: store a conversation, plan a deletion, run it, read the certificate.

Offline by default (deterministic fake model). Set FORGETSAFE_LLM_BASE_URL (and optionally
FORGETSAFE_LLM_MODEL, FORGETSAFE_EMBEDDER=st) to use a real OpenAI-compatible endpoint.
"""

import tempfile
from pathlib import Path

from forgetsafe import ForgetRequest, confirm, forget
from forgetsafe.forget.resolve import ItemScope
from forgetsafe.server.config import Settings, build_memory_graph
from forgetsafe.verify.certificate import render_html

settings = Settings.from_env()
settings.home, settings.db_url = Path(tempfile.mkdtemp()), None  # a throw-away workspace
memory = build_memory_graph(settings, "demo")

secret = memory.add_turn("ana", "s1", "user", "I adore Zebramark the pet. I live in Dhaka.")
memory.add_turn("ana", "s1", "user", "I like green tea.")
memory.end_session("ana", "s1")  # facts, profile, summaries, embeddings

request = ForgetRequest(tenant_id="demo", user_id="ana", scope=ItemScope(ids=[secret.id]))
plan = forget(memory, request)  # dry run by default: ids and kinds only, nothing changes
print(plan.plan.summary().splitlines()[:6])

result = confirm(memory, plan.request_id)
cert = result.certificate
print(result.status, cert.status.value, cert.counts_by_kind)
Path("certificate.html").write_text(render_html(cert))
print("answer after forgetting:", memory.answer("ana", "What do I adore?", record=False).text)
