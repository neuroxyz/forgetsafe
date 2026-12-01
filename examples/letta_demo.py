"""Forget one message from a Letta agent: needs `letta`, `pgserver` and Python >= 3.11.

Runs offline: a local PostgreSQL, Letta's real managers, scripted tool choices.
"""

import tempfile
from pathlib import Path

from forgetsafe.integrations.letta import LettaForgetSafe, LocalLetta
from forgetsafe.testing.fake_embedder import FakeEmbedder
from forgetsafe.testing.fake_llm import FakeLLM

local = LocalLetta(Path(tempfile.mkdtemp()))  # sets LETTA_PG_URI before Letta is imported
local.use_embedder(FakeEmbedder())
fs = LettaForgetSafe(local.bridge, local.actor, embedder=FakeEmbedder(), llm=FakeLLM()).install()
agent = local.create_agent("demo", {"human": "Name: unknown", "persona": "helper"})
fs.reconcile()
msg = local.add_message(agent.id, "user", "I adore Zebramark the pet.")
local.run_tool(agent.id, "archival_memory_insert", content="user adores Zebramark the pet")
local.run_tool(agent.id, "core_memory_append", label="human", content="adores Zebramark")
out = fs.forget_letta_ids(agent.id, [msg.id])
print(out.result.certificate.status.value, out.purged_prompt_rows)
print("leftovers:", list(fs.facade.scan_text(lambda t: "Zebramark" in t)))
fs.uninstall()
local.stop()
