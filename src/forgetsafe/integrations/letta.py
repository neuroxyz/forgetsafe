"""ForgetSafe integration for Letta (PyPI ``letta``, formerly MemGPT).

Tested against ``letta==0.16.8`` (the Python server package; releases after 0.16.x on
PyPI are the unrelated ``Letta Code`` binary). That version stores everything in
PostgreSQL (``pgvector`` for embeddings) and is fully async. The integration works at
the manager layer (``MessageManager``, ``BlockManager``, ``PassageManager`` and the
``LettaCoreToolExecutor`` that runs ``core_memory_append``/``core_memory_replace``/
``archival_memory_insert``/``memory_*``) plus plain SQL on the same database.

* Writes are intercepted by patching those manager methods (:meth:`LettaForgetSafe.install`),
  so every message, block version and archival passage becomes a lineage item.
* The Letta tables are exposed as ForgetSafe stores: one facade registered as the
  graph's text store (:class:`LettaTextFacade`), the passage table as vector store
  (:class:`LettaPassageStore`) and a whole-database scanner (:class:`LettaSweepStore`).
* :meth:`LettaForgetSafe.forget` deletes through Letta's own API and then through SQL
  where Letta's delete is soft, partial or leaves dangling pointers; whatever remains
  is reported in the certificate.

Nothing here imports ``letta`` at module level, so the package works without it.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import importlib
import json
import logging
import os
import re
import socket
import subprocess
import threading
from collections.abc import Awaitable, Callable, Coroutine, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
from numpy.typing import NDArray

from forgetsafe.forget.execute import (
    ForgetResult,
)
from forgetsafe.forget.execute import (
    forget as _engine_forget,
)
from forgetsafe.forget.execute import (
    resume as _engine_resume,
)
from forgetsafe.forget.plan import Action, ForgetPolicy
from forgetsafe.forget.resolve import ForgetReason, ForgetRequest, ItemScope, Scope
from forgetsafe.lineage.capture import make_item
from forgetsafe.lineage.model import ItemKind, MemoryItem, Operator, Origin
from forgetsafe.pipeline.embedder import Embedder
from forgetsafe.pipeline.llm import LLM
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.stores.base import DeleteResult, SearchHit, StoreCapabilities, Vector, unit
from forgetsafe.stores.sqlite import SqliteTextStore

log = logging.getLogger(__name__)

T = TypeVar("T")

LETTA_STORE = "letta"
PASSAGE_STORE = "letta_passages"
SWEEP_STORE = "letta_sweep"
ORG_USER = "letta-org"  # owner of items that belong to no agent (shared blocks)
EMBEDDING_DIM = 4096  # letta.constants.MAX_EMBEDDING_DIM: vectors are zero padded to it

MEMORY_TOOLS = frozenset(
    {
        "core_memory_append",
        "core_memory_replace",
        "archival_memory_insert",
        "memory",
        "memory_replace",
        "memory_insert",
        "memory_rethink",
        "memory_apply_patch",
        "memory_str_replace",
        "memory_str_insert",
    }
)

# Rows holding copies of prompts and responses; they are derived from everything an
# agent saw, so they are purged per agent instead of per item.
PROMPT_COPY_TABLES = ("provider_traces", "provider_trace_metadata")

# Tables the sweep never reads: configuration with no memory content.
_SWEEP_SKIP = frozenset({"users", "organizations", "providers", "provider_models", "tools"})
# Tables the dedicated adapters already cover.
_SWEEP_COVERED = frozenset({"messages", "block", "block_history", "archival_passages"})
_SAFE_NAME = re.compile(r"^[a-z_][a-z0-9_]*$")

LETTA_POLICY = ForgetPolicy(actions={k: Action.DELETE for k in ItemKind})
"""Everything Letta stores is deleted: its prompts are built internally, so a block or
summary cannot be rebuilt from clean inputs."""


class LettaIntegrationError(RuntimeError):
    """Raised for misuse or when a Letta operation cannot be captured or completed."""


# ----------------------------------------------------------------------------------------
# bridge to Letta's event loop
# ----------------------------------------------------------------------------------------


class LettaBridge:
    """Runs Letta coroutines from synchronous ForgetSafe code on one event loop.

    Letta's SQLAlchemy engine is created at import time and its pooled connections
    belong to whichever loop first used them, so all Letta calls must share a loop.
    Pass the loop your Letta server runs on (it must be running in another thread);
    without one, a private daemon loop is started and every Letta call should go
    through :meth:`run`.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Use ``loop`` or start a private loop thread."""
        self._thread: threading.Thread | None = None
        if loop is None:
            loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=loop.run_forever, name="forgetsafe-letta", daemon=True
            )
            self._thread.start()
        self._loop = loop

    def run(self, coro: Coroutine[Any, Any, T], timeout: float = 300.0) -> T:
        """Run ``coro`` on the Letta loop and return its result."""
        if self._thread is not None and threading.current_thread() is self._thread:
            raise LettaIntegrationError("run() called from the Letta loop; await instead")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def close(self) -> None:
        """Stop a private loop (a borrowed loop is left alone)."""
        if self._thread is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)


def _letta(module: str) -> Any:
    return importlib.import_module(f"letta.{module}")


class _Db:
    """Plain SQL against Letta's own engine, so reads and deletes see what Letta sees."""

    def __init__(self, bridge: LettaBridge) -> None:
        self.bridge = bridge

    async def arows(self, sql: str, **params: Any) -> list[dict[str, Any]]:
        """Run a query and return rows as dicts."""
        from sqlalchemy import text

        async with _letta("server.db").db_registry.async_session() as session:
            res = await session.execute(text(sql), params)
            return [dict(r) for r in res.mappings()]

    async def aexec(self, sql: str, **params: Any) -> int:
        """Run a statement and return the affected row count."""
        from sqlalchemy import text

        async with _letta("server.db").db_registry.async_session() as session:
            res = await session.execute(text(sql), params)
            return int(res.rowcount or 0)

    async def avacuum(self, table: str) -> None:
        """``VACUUM FULL`` one table: rewrites it so dead row versions are gone."""
        from sqlalchemy import text

        if not _SAFE_NAME.match(table):
            raise LettaIntegrationError("unsafe table name")
        async with _letta("server.db").engine.connect() as conn:
            conn = await conn.execution_options(isolation_level="AUTOCOMMIT")
            await conn.execute(text(f'VACUUM FULL "{table}"'))

    def rows(self, sql: str, **params: Any) -> list[dict[str, Any]]:
        """Synchronous :meth:`arows`."""
        return self.bridge.run(self.arows(sql, **params))

    def exec(self, sql: str, **params: Any) -> int:
        """Synchronous :meth:`aexec`."""
        return self.bridge.run(self.aexec(sql, **params))


def _strings(value: Any) -> Iterator[str]:
    """Yield every string leaf of a JSON-like value (decoding JSON text once)."""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in ("[", "{"):
            with contextlib.suppress(ValueError):
                yield from _strings(json.loads(stripped))
                return
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            if k in ("type", "signature"):
                continue
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def _flatten(*values: Any) -> str:
    return "\n".join(s for v in values if v is not None for s in _strings(v) if s)


def _rev(ts: Any) -> str:
    return str(int(ts.timestamp() * 1_000_000)) if ts is not None else "0"


def split_key(key: str) -> tuple[str, str | None]:
    """Split ``"<letta id>@<revision>"``; a key without ``@`` has no revision."""
    base, sep, rev = key.partition("@")
    return base, (rev if sep else None)


@dataclass
class _Row:
    """One Letta row as ForgetSafe sees it."""

    id: str
    rev: str
    text: str
    agent_id: str | None = None
    role: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """The versioned store key."""
        return f"{self.id}@{self.rev}"


# ----------------------------------------------------------------------------------------
# store adapters
# ----------------------------------------------------------------------------------------


class _LettaTable:
    """Shared plumbing: dirty-table tracking and pending keys for VACUUM FULL."""

    def __init__(self, ctx: _Ctx) -> None:
        self.ctx = ctx
        self._pending: set[str] = set()
        self._dirty: set[str] = set()

    def _mark(self, key: str, *tables: str) -> None:
        self._pending.add(key)
        self._dirty.update(tables)

    def pending_physical_delete(self) -> frozenset[str]:
        """Keys deleted logically whose old row versions await ``VACUUM FULL``."""
        return frozenset(self._pending)

    def compact(self) -> int:
        """``VACUUM FULL`` every table touched by a delete; returns finalized keys."""
        for table in sorted(self._dirty):
            self.ctx.db.bridge.run(self.ctx.db.avacuum(table))
        done = len(self._pending)
        self._dirty.clear()
        self._pending.clear()
        return done


@dataclass
class _Ctx:
    """What every adapter needs."""

    db: _Db
    actor: Any
    block_delete: Literal["reset", "delete"] = "reset"


class LettaMessageStore(_LettaTable):
    """The ``messages`` table: user, assistant, tool and compiled system messages.

    Text is every string in ``content``, ``tool_calls`` and ``tool_returns``: an
    assistant message that called ``core_memory_append`` carries the memory text in
    its arguments, and the tool message carries the new block value.
    """

    name = "letta_messages"

    @property
    def capabilities(self) -> StoreCapabilities:
        """PostgreSQL keeps old row versions until vacuumed."""
        return StoreCapabilities(
            supports_hard_delete=True, requires_compaction=True, has_backups=False
        )

    async def afetch(self, mid: str) -> _Row | None:
        """Load one message."""
        rows = await self.ctx.db.arows(
            "select id, agent_id, role, updated_at, text, content, tool_calls, tool_returns,"
            " approvals from messages where id = :i",
            i=mid,
        )
        if not rows:
            return None
        r = rows[0]
        text = _flatten(r["text"], r["content"], r["tool_calls"], r["tool_returns"], r["approvals"])
        return _Row(mid, _rev(r["updated_at"]), text, r["agent_id"], str(r["role"]))

    def get(self, key: str) -> str | None:
        """Text of the message if ``key`` names its current revision."""
        mid, rev = split_key(key)
        row = self.ctx.db.bridge.run(self.afetch(mid))
        return None if row is None or (rev is not None and rev != row.rev) else row.text

    def exists(self, key: str) -> bool:
        """Whether that revision of the message is still stored."""
        return self.get(key) is not None

    def put(self, key: str, text: str) -> None:
        """Not supported: messages are append-only; remove them with :meth:`delete`."""
        raise LettaIntegrationError("Letta messages cannot be rewritten through ForgetSafe")

    async def adelete(self, key: str) -> DeleteResult:
        """Delete through ``MessageManager`` and clear the in-context pointer.

        A compiled system message is never deleted (the agent needs it): Letta
        rebuilds it from the current blocks instead.
        """
        mid, rev = split_key(key)
        row = await self.afetch(mid)
        if row is None:
            return DeleteResult(True, "message already absent")
        self._mark(key, "messages")
        if rev is not None and rev != row.rev:
            return DeleteResult(False, "superseded revision; old row version awaits vacuum")
        ctx = self.ctx
        if row.role == "system" and row.agent_id:
            mgr = _letta("services.agent_manager").AgentManager()
            await mgr.rebuild_system_prompt_async(
                agent_id=row.agent_id, actor=ctx.actor, force=True, update_timestamp=False
            )
            return DeleteResult(False, "system prompt rebuilt in place; old version awaits vacuum")
        mm = _letta("services.message_manager").MessageManager()
        await mm.delete_messages_by_ids_async([mid], ctx.actor, strict_mode=True)
        # Letta leaves the id in agents.message_ids and in nothing else we can see; remove
        # it, and delete the row ourselves if the API did not.
        await ctx.db.aexec("delete from messages where id = :i", i=mid)
        await ctx.db.aexec(
            "update agents set message_ids = (select coalesce(json_agg(e), '[]'::json) from"
            " json_array_elements(message_ids) e where (e #>> '{}') <> :i)"
            " where message_ids::text like :p",
            i=mid,
            p=f"%{mid}%",
        )
        self._dirty.add("agents")
        return DeleteResult(False, "deleted via MessageManager; old row version awaits vacuum")

    def delete(self, key: str) -> DeleteResult:
        """Synchronous :meth:`adelete`."""
        return self.ctx.db.bridge.run(self.adelete(key))

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys of messages whose text satisfies ``predicate``."""
        rows = self.ctx.db.rows(
            "select id, updated_at, text, content, tool_calls, tool_returns, approvals"
            " from messages"
        )
        for r in rows:
            text = _flatten(
                r["text"], r["content"], r["tool_calls"], r["tool_returns"], r["approvals"]
            )
            if predicate(text):
                yield f"{r['id']}@{_rev(r['updated_at'])}"

    def residual_risk(self) -> str:
        """Messages mirrored to Turbopuffer cannot be checked from here."""
        tpuf = _letta("helpers.tpuf_client")
        if tpuf.should_use_tpuf_for_messages():
            return "messages are mirrored to Turbopuffer; remote copy is not verified (UNVERIFIED)"
        return ""


class LettaBlockStore(_LettaTable):
    """Core memory blocks (``block``) and their checkpoint history (``block_history``).

    Letta updates a block in place and only writes ``block_history`` on an explicit
    ``checkpoint_block_async``; deleting a block cascades to its history, but updating
    one leaves every checkpoint behind. Both are covered here.
    """

    name = "letta_blocks"

    @property
    def capabilities(self) -> StoreCapabilities:
        """In-place updates leave dead row versions until vacuumed."""
        return StoreCapabilities(
            supports_hard_delete=True, requires_compaction=True, has_backups=False
        )

    async def afetch(self, bid: str) -> _Row | None:
        """Load a block (or a checkpoint when ``bid`` is a history id)."""
        if bid.startswith("block_hist-"):
            h = await self.ctx.db.arows(
                "select id, block_id, value from block_history where id = :i", i=bid
            )
            return (
                _Row(bid, "0", h[0]["value"], extra={"block_id": h[0]["block_id"]}) if h else None
            )
        rows = await self.ctx.db.arows(
            "select id, value, description, metadata_, version from block where id = :i", i=bid
        )
        if not rows:
            return None
        r = rows[0]
        return _Row(bid, str(r["version"]), r["value"] or "", extra=r)

    async def aagents(self, bid: str) -> list[str]:
        """Agents the block is attached to."""
        rows = await self.ctx.db.arows(
            "select agent_id from blocks_agents where block_id = :b", b=bid
        )
        return [r["agent_id"] for r in rows]

    def get(self, key: str) -> str | None:
        """Value of the block if ``key`` names its current version."""
        bid, rev = split_key(key)
        row = self.ctx.db.bridge.run(self.afetch(bid))
        return None if row is None or (rev is not None and rev != row.rev) else row.text

    def exists(self, key: str) -> bool:
        """Whether that version is still stored."""
        return self.get(key) is not None

    def put(self, key: str, text: str) -> None:
        """Not supported: edit blocks through Letta so the change is captured."""
        raise LettaIntegrationError("blocks are edited through Letta, not ForgetSafe")

    async def adelete(self, key: str) -> DeleteResult:
        """Scrub or delete a block through ``BlockManager`` and purge its checkpoints."""
        bid, rev = split_key(key)
        ctx = self.ctx
        row = await self.afetch(bid)
        if row is None:
            return DeleteResult(True, "block already absent")
        self._mark(key, "block", "block_history", "messages")
        if bid.startswith("block_hist-"):
            await ctx.db.aexec(
                "update block set current_history_entry_id = null where current_history_entry_id = :i",
                i=bid,
            )
            await ctx.db.aexec("delete from block_history where id = :i", i=bid)
            return DeleteResult(False, "checkpoint deleted; old row version awaits vacuum")
        if rev is not None and rev != row.rev:
            return DeleteResult(False, "superseded version; old row version awaits vacuum")
        agents = await self.aagents(bid)
        mgr = _letta("services.block_manager").BlockManager()
        if ctx.block_delete == "delete":
            await mgr.delete_block_async(bid, ctx.actor)
        else:
            update = _letta("schemas.block").BlockUpdate(value="")
            await mgr.update_block_async(bid, update, ctx.actor)
            await ctx.db.aexec(
                "update block set description = null, metadata_ = '{}'::json,"
                " current_history_entry_id = null where id = :i",
                i=bid,
            )
        await ctx.db.aexec("delete from block_history where block_id = :b", b=bid)
        # delete_block_async does not refresh the compiled prompt, and update_block_async
        # only does when the value changed; do it explicitly.
        amgr = _letta("services.agent_manager").AgentManager()
        for agent_id in agents:
            await amgr.rebuild_system_prompt_async(
                agent_id=agent_id, actor=ctx.actor, force=True, update_timestamp=False
            )
        return DeleteResult(False, "block scrubbed via BlockManager; old row version awaits vacuum")

    def delete(self, key: str) -> DeleteResult:
        """Synchronous :meth:`adelete`."""
        return self.ctx.db.bridge.run(self.adelete(key))

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys of blocks and checkpoints whose text satisfies ``predicate``."""
        for r in self.ctx.db.rows("select id, value, description, metadata_, version from block"):
            if any(
                predicate(t)
                for t in (r["value"] or "", _flatten(r["description"], r["metadata_"]))
                if t
            ):
                yield f"{r['id']}@{r['version']}"
        for r in self.ctx.db.rows("select id, value, description, metadata_ from block_history"):
            if any(
                predicate(t)
                for t in (r["value"] or "", _flatten(r["description"], r["metadata_"]))
                if t
            ):
                yield str(r["id"])

    def residual_risk(self) -> str:
        """No known residue beyond vacuum."""
        return ""


class LettaPassageStore(_LettaTable):
    """Archival passages: text, tags and the pgvector embedding live in one row.

    ``archival_passages`` (agent memory) and ``source_passages`` (uploaded files) are
    both handled. Letta mirrors archives configured with Turbopuffer; that copy cannot
    be inspected here and is reported as unverified.
    """

    name = PASSAGE_STORE

    def __init__(self, ctx: _Ctx) -> None:
        super().__init__(ctx)
        self._unverified: set[str] = set()

    @property
    def capabilities(self) -> StoreCapabilities:
        """Hard delete of the row, but dead tuples and index entries need vacuum."""
        return StoreCapabilities(
            supports_hard_delete=True, requires_compaction=True, has_backups=False
        )

    async def afetch(self, pid: str) -> _Row | None:
        """Load a passage from either passage table."""
        for table in ("archival_passages", "source_passages"):
            rows = await self.ctx.db.arows(
                f"select id, text, tags, metadata_, updated_at, (embedding is not null) as emb"  # noqa: S608
                f" from {table} where id = :i",
                i=pid,
            )
            if rows:
                r = rows[0]
                extra = {"table": table, "tags": r["tags"], "emb": r["emb"], "meta": r["metadata_"]}
                return _Row(pid, _rev(r["updated_at"]), r["text"] or "", extra=extra)
        return None

    def get_text(self, key: str) -> str | None:
        """Text of the passage; a plain id (embedding key) matches any revision."""
        pid, rev = split_key(key)
        row = self.ctx.db.bridge.run(self.afetch(pid))
        return None if row is None or (rev is not None and rev != row.rev) else row.text

    def exists(self, key: str) -> bool:
        """Whether the passage (and with it its vector) is still stored, soft-deleted or not."""
        return self.get_text(key) is not None

    def put(self, key: str, vector: Vector, text: str | None = None) -> None:
        """Replace the stored embedding of an existing passage."""
        pid, _ = split_key(key)
        self.ctx.db.exec(
            "update archival_passages set embedding = cast(:v as vector) where id = :i",
            v=_vec_literal(vector),
            i=pid,
        )

    def get(self, key: str) -> NDArray[np.float32] | None:
        """Return the stored vector (zero padded), or ``None``."""
        rows = self.ctx.db.rows(
            "select embedding::text as e from archival_passages where id = :i", i=split_key(key)[0]
        )
        if not rows or rows[0]["e"] is None:
            return None
        return np.asarray(json.loads(rows[0]["e"]), dtype=np.float32)

    def search(self, vector: Vector, k: int = 5) -> list[SearchHit]:
        """Nearest passages by cosine similarity using pgvector (soft-deleted rows included)."""
        rows = self.ctx.db.rows(
            "select id, 1 - (embedding <=> cast(:v as vector)) as s from archival_passages"
            " where embedding is not null order by embedding <=> cast(:v as vector) limit :k",
            v=_vec_literal(vector),
            k=k,
        )
        return [SearchHit(str(r["id"]), float(r["s"])) for r in rows if r["s"] is not None]

    async def adelete(self, key: str) -> DeleteResult:
        """Delete through ``PassageManager`` and then by SQL; flag a remote mirror."""
        pid, rev = split_key(key)
        row = await self.afetch(pid)
        if row is None:
            return DeleteResult(True, "passage already absent")
        self._mark(pid, "archival_passages", "source_passages", "passage_tags")
        if rev is not None and rev != row.rev:
            return DeleteResult(False, "superseded revision; old row version awaits vacuum")
        ctx = self.ctx
        mgr = _letta("services.passage_manager").PassageManager()
        remote = False
        if row.extra["table"] == "archival_passages":
            archive = await ctx.db.arows(
                "select a.vector_db_provider as p from archival_passages x"
                " join archives a on a.id = x.archive_id where x.id = :i",
                i=pid,
            )
            remote = bool(archive) and str(archive[0]["p"]).lower() not in ("native", "none")
            try:
                await mgr.delete_agent_passage_by_id_async(pid, ctx.actor, strict_mode=True)
            except Exception as exc:  # remote mirror or API failure: fall through to SQL
                log.warning("passage delete via Letta API failed (%s)", type(exc).__name__)
        else:
            with contextlib.suppress(Exception):
                await mgr.delete_source_passage_by_id_async(pid, ctx.actor)
        await ctx.db.aexec(f"delete from {row.extra['table']} where id = :i", i=pid)  # noqa: S608
        await ctx.db.aexec("delete from passage_tags where passage_id = :i", i=pid)
        if remote:
            self._unverified.add(pid)
            return DeleteResult(
                False, "SQL row deleted; the archive's remote vector copy is UNVERIFIED"
            )
        return DeleteResult(False, "deleted via PassageManager; row version and index await vacuum")

    def delete(self, key: str) -> DeleteResult:
        """Synchronous :meth:`adelete`."""
        return self.ctx.db.bridge.run(self.adelete(key))

    def pending_physical_delete(self) -> frozenset[str]:
        """Pending keys plus passages whose remote copy cannot be checked."""
        return frozenset(self._pending | self._unverified)

    def scan_rows(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield versioned keys of passages whose text, tags or metadata satisfy ``predicate``."""
        for table in ("archival_passages", "source_passages"):
            for r in self.ctx.db.rows(f"select id, updated_at, text, tags, metadata_ from {table}"):  # noqa: S608
                texts = (r["text"] or "", _flatten(r["tags"], r["metadata_"]))
                if any(predicate(t) for t in texts if t):
                    yield f"{r['id']}@{_rev(r['updated_at'])}"

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield plain ids of passages that hold a vector and whose text satisfies ``predicate``.

        The vector rows are what this store adds to the facade, which scans every passage
        row by versioned key; plain ids are the keys the graph knows for embeddings.
        """
        for r in self.ctx.db.rows(
            "select id, text, tags, metadata_ from archival_passages where embedding is not null"
        ):
            if any(
                predicate(t) for t in (r["text"] or "", _flatten(r["tags"], r["metadata_"])) if t
            ):
                yield str(r["id"])

    def residual_risk(self) -> str:
        """Archives with a remote vector database hold copies this adapter cannot read."""
        rows = self.ctx.db.rows(
            "select count(*) as n from archives where lower(vector_db_provider::text)"
            " not in ('native', 'none')"
        )
        if rows and rows[0]["n"]:
            return "archives mirrored to a remote vector database; remote copies UNVERIFIED"
        return ""


def _vec_literal(vector: Vector) -> str:
    arr = unit(np.asarray(vector, dtype=np.float32))
    if arr.shape[0] > EMBEDDING_DIM:
        raise LettaIntegrationError("vector longer than Letta's embedding column")
    padded = np.pad(arr, (0, EMBEDDING_DIM - arr.shape[0]))
    return "[" + ",".join(f"{x:.7g}" for x in padded) + "]"


class LettaSweepStore:
    """Scans every other Letta table for leftovers and purges prompt copies.

    Letta writes request/response bodies to ``provider_traces``, run configuration to
    ``runs``, summaries to ``conversations`` and so on. Those rows are not graph items,
    so deleting a message never reaches them. This store makes them visible to content
    verification (``scan_text``); only the prompt-copy tables can be deleted (per agent,
    see :meth:`LettaForgetSafe.purge_prompt_copies`). Anything else found stays in the
    certificate as a trace.
    """

    name = SWEEP_STORE

    def __init__(self, ctx: _Ctx, tables: Sequence[str] | None = None) -> None:
        """Scan ``tables`` or, by default, every public table not covered elsewhere."""
        self.ctx = ctx
        self._tables = list(tables) if tables is not None else None
        self._dirty: set[str] = set()

    @property
    def capabilities(self) -> StoreCapabilities:
        """Only the prompt-copy tables can be purged."""
        return StoreCapabilities(
            supports_hard_delete=False, requires_compaction=True, has_backups=False
        )

    def _table_names(self) -> list[str]:
        if self._tables is not None:
            names = self._tables
        else:
            rows = self.ctx.db.rows(
                "select table_name as t from information_schema.tables"
                " where table_schema = 'public' and table_type = 'BASE TABLE' order by 1"
            )
            names = [r["t"] for r in rows]
        return [t for t in names if _SAFE_NAME.match(t) and t not in _SWEEP_SKIP | _SWEEP_COVERED]

    def _has_id(self, table: str) -> bool:
        rows = self.ctx.db.rows(
            "select 1 as x from information_schema.columns where table_schema = 'public'"
            " and table_name = :t and column_name = 'id'",
            t=table,
        )
        return bool(rows)

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield ``"<table>:<id>"`` for rows whose whole-row text satisfies ``predicate``."""
        for table in self._table_names():
            pk = "id" if self._has_id(table) else "ctid::text"
            for r in self.ctx.db.rows(f'select {pk} as k, t::text as body from "{table}" t'):  # noqa: S608
                if predicate(r["body"] or ""):
                    yield f"{table}:{r['k']}"

    def exists(self, key: str) -> bool:
        """Whether the row is still present."""
        table, _, rid = key.partition(":")
        if table not in self._table_names() or not self._has_id(table):
            return False
        return bool(self.ctx.db.rows(f'select 1 as x from "{table}" where id = :i', i=rid))  # noqa: S608

    def delete(self, key: str) -> DeleteResult:
        """Delete a prompt-copy row; every other table is refused, not silently skipped."""
        table, _, rid = key.partition(":")
        if table not in PROMPT_COPY_TABLES:
            return DeleteResult(False, f"table {table} is not purged by the integration")
        self.ctx.db.exec(f'delete from "{table}" where id = :i', i=rid)  # noqa: S608
        self._dirty.add(table)
        return DeleteResult(False, "prompt copy deleted; row version awaits vacuum")

    def mark_dirty(self, table: str) -> None:
        """Remember that ``table`` needs vacuuming."""
        self._dirty.add(table)

    def pending_physical_delete(self) -> frozenset[str]:
        """Keys are not tracked; see :meth:`compact`."""
        return frozenset({f"table:{t}" for t in self._dirty})

    def compact(self) -> int:
        """Vacuum the purged tables."""
        for table in sorted(self._dirty):
            self.ctx.db.bridge.run(self.ctx.db.avacuum(table))
        done = len(self._dirty)
        self._dirty.clear()
        return done

    def residual_risk(self) -> str:
        """Rows in tables that are only scanned, never purged, are reported as traces."""
        return ""


class LettaTextFacade:
    """The graph's text store: routes Letta ids to the adapter that owns the table.

    ForgetSafe builds content probes only from items in ``MemoryGraph.text_store``, so
    all Letta text is presented through this one store. Keys that are not Letta ids
    (the engine's own request payloads) go to a private SQLite store.
    """

    name = LETTA_STORE

    def __init__(
        self,
        messages: LettaMessageStore,
        blocks: LettaBlockStore,
        passages: LettaPassageStore,
        private: SqliteTextStore | None = None,
    ) -> None:
        """Wire the adapters; ``private`` defaults to an in-memory SQLite store."""
        self.messages, self.blocks, self.passages = messages, blocks, passages
        self.private = private or SqliteTextStore()

    def _route(self, key: str) -> Any:
        if key.startswith("message-"):
            return self.messages
        if key.startswith(("block_hist-", "block-")):
            return self.blocks
        if key.startswith("passage-"):
            return self.passages
        return None

    def _subs(self) -> list[Any]:
        return [self.messages, self.blocks, self.passages]

    @property
    def capabilities(self) -> StoreCapabilities:
        """Compaction is required; backups of the Postgres cluster are not known."""
        return StoreCapabilities(
            supports_hard_delete=True, requires_compaction=True, has_backups=False
        )

    def put(self, key: str, text: str) -> None:
        """Store engine-internal text; Letta rows are never written through here."""
        if self._route(key) is not None:
            raise LettaIntegrationError("Letta rows are written by Letta")
        self.private.put(key, text)

    def get(self, key: str) -> str | None:
        """Return the text behind ``key``."""
        sub = self._route(key)
        if sub is None:
            return self.private.get(key)
        return sub.get_text(key) if sub is self.passages else sub.get(key)

    def exists(self, key: str) -> bool:
        """Whether ``key`` is still stored."""
        sub = self._route(key)
        return self.private.exists(key) if sub is None else sub.exists(key)

    def delete(self, key: str) -> DeleteResult:
        """Delete ``key`` in the store that owns it."""
        sub = self._route(key)
        return self.private.delete(key) if sub is None else sub.delete(key)

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys in every Letta table and the private store."""
        yield from self.messages.scan_text(predicate)
        yield from self.blocks.scan_text(predicate)
        yield from self.passages.scan_rows(predicate)
        yield from self.private.scan_text(predicate)

    def pending_physical_delete(self) -> frozenset[str]:
        """Union of the adapters' pending keys."""
        out: set[str] = set()
        for sub in self._subs():
            out |= sub.pending_physical_delete()
        return frozenset(out)

    def compact(self) -> int:
        """Vacuum every table a delete touched."""
        return sum(sub.compact() for sub in self._subs())

    def residual_risk(self) -> str:
        """Join the adapters' residual risks, plus the PostgreSQL write-ahead log.

        Letta runs on PostgreSQL, where a deleted row stays in the WAL until its segment is
        recycled or archived. A byte scan of a real cluster found the secret there even after
        VACUUM FULL, so it must never read as a clean success.
        """
        parts = [r for sub in self._subs() if (r := sub.residual_risk())]
        parts.append(
            "PostgreSQL WAL may retain deleted rows until segments are recycled or archived"
        )
        return "; ".join(parts)


# ----------------------------------------------------------------------------------------
# lineage capture and forget
# ----------------------------------------------------------------------------------------


@dataclass
class _Trigger:
    agent_id: str
    tool: str
    inputs: list[str]
    context: list[str]


@dataclass
class LettaForgetOutcome:
    """Result of :meth:`LettaForgetSafe.forget`."""

    result: ForgetResult
    purged_prompt_rows: dict[str, int] = field(default_factory=dict)
    resynced: int = 0


class LettaForgetSafe:
    """Lineage capture and forgetting for a Letta server database.

    ``context_mode`` decides what is recorded as the *context* of a memory edit:
    ``"trigger"`` (default) the message that triggered the tool call, ``"window"`` also
    every message in the agent's in-context window, ``"none"`` inputs only. Letta builds
    the real prompt internally (system prompt, summaries, compiled memory), so even
    ``"window"`` is an approximation; see the integration doc.
    """

    def __init__(
        self,
        bridge: LettaBridge,
        actor: Any,
        *,
        embedder: Embedder,
        llm: LLM,
        tenant_id: str = "letta",
        graph_db_url: str = "sqlite://",
        context_mode: Literal["trigger", "window", "none"] = "trigger",
        block_delete: Literal["reset", "delete"] = "reset",
        user_of: Callable[[str | None], str] | None = None,
        strict_capture: bool = True,
        sweep_tables: Sequence[str] | None = None,
    ) -> None:
        """Build the adapters and the :class:`MemoryGraph`; nothing is patched until :meth:`install`.

        ``embedder`` must be the model Letta embeds with (or equivalent) so vector probes
        are comparable; ``user_of`` maps an agent id to the ForgetSafe user id
        (default: the agent id itself).
        """
        self.bridge = bridge
        self.actor = actor
        self.context_mode = context_mode
        self.strict_capture = strict_capture
        self.user_of = user_of or (lambda agent_id: agent_id or ORG_USER)
        ctx = _Ctx(_Db(bridge), actor, block_delete)
        self.db = ctx.db
        self.messages = LettaMessageStore(ctx)
        self.blocks = LettaBlockStore(ctx)
        self.passages = LettaPassageStore(ctx)
        self.sweep = LettaSweepStore(ctx, sweep_tables)
        self.facade = LettaTextFacade(self.messages, self.blocks, self.passages)
        self.mg = MemoryGraph(
            self.facade, self.passages, llm, embedder, graph_db_url, tenant_id=tenant_id
        )
        self.mg.register_store(self.sweep)
        self.capture_errors = 0
        self._suspended = 0
        self._lock = threading.RLock()
        self._undo: list[tuple[Any, str, Any]] = []
        self._trigger: contextvars.ContextVar[_Trigger | None] = contextvars.ContextVar(
            f"forgetsafe_letta_trigger_{id(self)}", default=None
        )
        self._explicit: dict[str, list[str]] = {}
        self._edits: dict[str, list[str]] = {}

    # ----- installation ------------------------------------------------------------

    def install(self) -> LettaForgetSafe:
        """Patch Letta's managers so writes are recorded; call :meth:`uninstall` to undo."""
        if self._undo:
            return self
        msg = _letta("services.message_manager").MessageManager
        blk = _letta("services.block_manager").BlockManager
        pas = _letta("services.passage_manager").PassageManager
        core = _letta("services.tool_executor.core_tool_executor").LettaCoreToolExecutor
        if getattr(core.execute, "_forgetsafe", False):
            raise LettaIntegrationError("another LettaForgetSafe is already installed")
        self._wrap(core, "execute", self._wrap_execute)
        self._after(msg, "create_many_messages_async", self._on_messages)
        self._after(msg, "update_message_by_id_async", self._on_message_update)
        self._after(blk, "update_block_async", self._on_block)
        self._after(blk, "create_or_update_block_async", self._on_block)
        self._after(blk, "batch_create_blocks_async", self._on_block)
        self._after(blk, "checkpoint_block_async", self._on_checkpoint)
        self._after(pas, "create_agent_passage_async", self._on_passage)
        self._after(pas, "create_agent_passages_async", self._on_passage)
        self._after(pas, "create_many_archival_passages_async", self._on_passage)
        self._after(pas, "update_agent_passage_by_id_async", self._on_passage)
        return self

    def uninstall(self) -> None:
        """Restore Letta's original methods."""
        for owner, name, orig in reversed(self._undo):
            setattr(owner, name, orig)
        self._undo.clear()

    def _wrap(self, owner: Any, name: str, make: Callable[[Callable[..., Any]], Any]) -> None:
        orig = getattr(owner, name)
        wrapper = make(orig)
        wrapper._forgetsafe = True
        setattr(owner, name, wrapper)
        self._undo.append((owner, name, orig))

    def _after(
        self,
        owner: Any,
        name: str,
        hook: Callable[[Any, tuple[Any, ...], dict[str, Any]], Awaitable[None]],
    ) -> None:
        def make(orig: Callable[..., Any]) -> Any:
            @functools.wraps(orig)
            async def wrapper(*args: Any, **kwargs: Any) -> Any:
                result = await orig(*args, **kwargs)
                if self._suspended:
                    return result
                try:
                    await hook(result, args, kwargs)
                except Exception as exc:
                    self.capture_errors += 1
                    log.error("lineage capture failed in %s: %s", name, type(exc).__name__)
                    if self.strict_capture:
                        raise
                return result

            return wrapper

        self._wrap(owner, name, make)

    def _wrap_execute(self, orig: Callable[..., Any]) -> Any:
        @functools.wraps(orig)
        async def wrapper(
            executor: Any,
            function_name: str,
            function_args: dict[str, Any],
            tool: Any,
            actor: Any,
            agent_state: Any = None,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            token = None
            if agent_state is not None and function_name in MEMORY_TOOLS and not self._suspended:
                trig = self._make_trigger(agent_state.id, function_name, agent_state.message_ids)
                token = self._trigger.set(trig)
            try:
                return await orig(
                    executor,
                    function_name,
                    function_args,
                    tool,
                    actor,
                    agent_state,
                    *args,
                    **kwargs,
                )
            finally:
                if token is not None:
                    self._trigger.reset(token)

        return wrapper

    # ----- trigger bookkeeping -----------------------------------------------------

    def triggered_by(
        self, agent_id: str, message_ids: Sequence[str]
    ) -> contextlib.AbstractContextManager[None]:
        """Declare which Letta messages caused the edits made inside the ``with`` block.

        Use it when the default (the agent's latest user message) is not the cause.
        """

        @contextlib.contextmanager
        def cm() -> Iterator[None]:
            self._explicit[agent_id] = list(message_ids)
            try:
                yield
            finally:
                self._explicit.pop(agent_id, None)

        return cm()

    def _live(self, ids: Sequence[str]) -> list[str]:
        g = self.mg.graph
        return [i for i in dict.fromkeys(ids) if i and not g.is_tombstoned(i)]

    def _latest(self, letta_id: str, user: str | None = None) -> MemoryItem | None:
        found = self.mg.graph.find_items(self.mg.tenant_id, user, origin_ref=letta_id)
        return found[-1] if found else None

    def _latest_user_message(self, agent_id: str) -> str | None:
        found = self.mg.graph.find_items(
            self.mg.tenant_id,
            self.user_of(agent_id),
            kinds=[ItemKind.RAW_TURN],
            origin=Origin.USER,
        )
        return found[-1].id if found else None

    def _make_trigger(self, agent_id: str, tool: str, window: Sequence[str] | None) -> _Trigger:
        explicit = self._explicit.get(agent_id)
        if explicit is not None:
            inputs = [i.id for m in explicit if (i := self._latest(m)) is not None]
        else:
            latest = self._latest_user_message(agent_id)
            inputs = [latest] if latest else []
        context: list[str] = []
        if self.context_mode != "none":
            context = list(inputs)
        if self.context_mode == "window":
            for mid in window or []:
                if (it := self._latest(mid)) is not None:
                    context.append(it.id)
        return _Trigger(agent_id, tool, self._live(inputs), self._live(context))

    def _current(self, agent_id: str | None) -> _Trigger | None:
        trig = self._trigger.get()
        if trig is not None and (agent_id is None or trig.agent_id == agent_id):
            return trig
        return None

    # ----- recording ---------------------------------------------------------------

    def _emit(
        self,
        *,
        kind: ItemKind,
        store: str,
        key: str,
        text: str,
        owner: str,
        origin: Origin,
        origin_ref: str,
        inputs: Sequence[str] = (),
        context: Sequence[str] = (),
        op: str = "letta",
    ) -> MemoryItem | None:
        g = self.mg.graph
        existing = g.item_for_key(store, key)
        if existing is not None:
            return g.get_item(existing)
        inputs, context = self._live(inputs), self._live(context)
        with self.mg.guard(owner):
            item = make_item(
                g,
                kind=kind,
                tenant_id=self.mg.tenant_id,
                user_id=owner,
                session_id=owner,
                content=text,
                store=store,
                store_key=key,
                origin=origin,
                origin_ref=origin_ref,
            )
            if not inputs and not context:
                g.add_item(item)
                return item
            with g.derive(
                Operator.CUSTOM, inputs=inputs, context=context, params={"letta_op": op}
            ) as d:
                d.output(item)
        return item

    def _item_ids(self, letta_ids: Sequence[str]) -> list[str]:
        return [it.id for m in letta_ids if (it := self._latest(m)) is not None]

    async def _agent_blocks(self, agent_id: str) -> list[str]:
        rows = await self.db.arows(
            "select block_id from blocks_agents where agent_id = :a", a=agent_id
        )
        return [r["block_id"] for r in rows]

    async def _record_message(self, row: _Row) -> MemoryItem | None:
        role = row.role or "user"
        agent = row.agent_id
        owner = self.user_of(agent)
        trig = self._current(agent)
        inputs: list[str] = []
        context: list[str] = []
        if role == "system":
            kind, origin = ItemKind.CACHE_ENTRY, Origin.ASSISTANT
            if agent:
                inputs = self._item_ids(await self._agent_blocks(agent))
            prev = self._latest(row.id)
            if prev is not None:
                inputs.append(prev.id)
        elif role == "user":
            kind, origin = ItemKind.RAW_TURN, Origin.USER
            if agent:
                self._edits.pop(agent, None)
        else:
            kind = ItemKind.TOOL_OUTPUT if role == "tool" else ItemKind.RAW_TURN
            origin = Origin.TOOL if role == "tool" else Origin.ASSISTANT
            latest = self._latest_user_message(agent) if agent else None
            inputs = [latest] if latest else []
            if role == "tool" and agent:
                inputs += self._edits.get(agent, [])
            if self.context_mode != "none":
                context = list(inputs)
            if trig is not None:
                context += trig.context
        return self._emit(
            kind=kind,
            store=LETTA_STORE,
            key=row.key,
            text=row.text,
            owner=owner,
            origin=origin,
            origin_ref=row.id,
            inputs=inputs,
            context=context,
            op=f"message_{role}",
        )

    async def _on_messages(
        self, result: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        for m in result or []:
            row = await self.messages.afetch(m.id)
            if row is not None:
                await self._record_message(row)

    async def _on_message_update(
        self, result: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        row = await self.messages.afetch(result.id)
        if row is not None:
            await self._record_message(row)

    async def _record_block(self, bid: str) -> None:
        row = await self.blocks.afetch(bid)
        if row is None:
            return
        agents = await self.blocks.aagents(bid)
        trig = self._current(None)
        owner = self.user_of(trig.agent_id if trig else (agents[0] if agents else None))
        prev = self._latest(bid)
        inputs = [prev.id] if prev is not None else []
        context: list[str] = []
        op = "block_update"
        if trig is not None:
            inputs += trig.inputs
            context = trig.context
            op = trig.tool
            self._edits.setdefault(trig.agent_id, [])
        item = self._emit(
            kind=ItemKind.PROFILE,
            store=LETTA_STORE,
            key=row.key,
            text=row.text,
            owner=owner,
            origin=Origin.ASSISTANT if trig else Origin.IMPORT,
            origin_ref=bid,
            inputs=inputs,
            context=context,
            op=op,
        )
        if item is not None and trig is not None:
            self._edits[trig.agent_id].append(item.id)

    async def _on_block(self, result: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        for blk in result if isinstance(result, list) else [result]:
            await self._record_block(blk.id)

    async def _on_checkpoint(
        self, result: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        bid = result.id
        rows = await self.db.arows(
            "select id, value from block_history where block_id = :b order by sequence_number desc"
            " limit 1",
            b=bid,
        )
        cur = self._latest(bid)
        if not rows or cur is None:
            return
        self._emit(
            kind=ItemKind.CACHE_ENTRY,
            store=LETTA_STORE,
            key=rows[0]["id"],
            text=rows[0]["value"],
            owner=cur.user_id,
            origin=Origin.ASSISTANT,
            origin_ref=rows[0]["id"],
            inputs=[cur.id],
            op="block_checkpoint",
        )

    async def _record_passage(self, pid: str) -> None:
        row = await self.passages.afetch(pid)
        if row is None:
            return
        trig = self._current(None)
        archive = await self.db.arows(
            "select ag.agent_id as a from archival_passages p join archives_agents ag"
            " on ag.archive_id = p.archive_id where p.id = :i",
            i=pid,
        )
        agent = trig.agent_id if trig else (archive[0]["a"] if archive else None)
        owner = self.user_of(agent)
        prev = self._latest(pid)
        inputs = ([prev.id] if prev else []) + (trig.inputs if trig else [])
        item = self._emit(
            kind=ItemKind.FACT,
            store=LETTA_STORE,
            key=row.key,
            text=row.text,
            owner=owner,
            origin=Origin.ASSISTANT if trig else Origin.IMPORT,
            origin_ref=pid,
            inputs=inputs,
            context=trig.context if trig else (),
            op=trig.tool if trig else "passage_insert",
        )
        if item is None:
            return
        if trig is not None:
            self._edits.setdefault(trig.agent_id, []).append(item.id)
        if row.extra["emb"] and self.mg.graph.item_for_key(PASSAGE_STORE, pid) is None:
            emb = make_item(
                self.mg.graph,
                kind=ItemKind.EMBEDDING,
                tenant_id=self.mg.tenant_id,
                user_id=owner,
                session_id=owner,
                content=f"embedding:{pid}",
                store=PASSAGE_STORE,
                store_key=pid,
                origin=Origin.ASSISTANT,
                origin_ref=pid,
            )
            with (
                self.mg.guard(owner),
                self.mg.graph.derive(
                    Operator.EMBED,
                    inputs=[item.id],
                    context=[item.id],
                    params={"store": PASSAGE_STORE},
                ) as d,
            ):
                d.output(emb)

    async def _on_passage(self, result: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        for p in result if isinstance(result, list) else [result]:
            await self._record_passage(p.id)

    # ----- reconcile ---------------------------------------------------------------

    def reconcile(self) -> int:
        """Record rows that exist in Letta but have no graph item (unhooked write paths).

        These items get *no lineage* (nothing is known to derive from them or to them),
        so forgetting a message will not reach them; the count is returned so callers
        can alert on it.
        """
        return self.bridge.run(self._areconcile())

    async def _areconcile(self) -> int:
        g, made = self.mg.graph, 0
        for r in await self.db.arows("select id from messages"):
            row = await self.messages.afetch(r["id"])
            if row and g.item_for_key(LETTA_STORE, row.key) is None:
                await self._record_message(row)
                made += 1
        for r in await self.db.arows("select id from block"):
            row = await self.blocks.afetch(r["id"])
            if row and g.item_for_key(LETTA_STORE, row.key) is None:
                await self._record_block(r["id"])
                made += 1
        for r in await self.db.arows("select id from archival_passages"):
            row = await self.passages.afetch(r["id"])
            if row and g.item_for_key(LETTA_STORE, row.key) is None:
                await self._record_passage(r["id"])
                made += 1
        return made

    # ----- forgetting --------------------------------------------------------------

    def purge_prompt_copies(self, agent_ids: Sequence[str]) -> dict[str, int]:
        """Delete stored prompt/response copies of the given agents.

        ``provider_traces`` keeps the full request (system prompt, compiled memory,
        message window) of every model call; which of those rows saw a forgotten item
        cannot be told, so all of the agent's rows go.
        """
        out: dict[str, int] = {}
        for table in PROMPT_COPY_TABLES:
            n = 0
            for agent_id in agent_ids:
                n += self.db.exec(f'delete from "{table}" where agent_id = :a', a=agent_id)  # noqa: S608
            if n:
                self.sweep.mark_dirty(table)
            out[table] = n
        return out

    def forget(
        self,
        scope: Scope,
        *,
        user_id: str,
        reason: ForgetReason = ForgetReason.USER_REQUEST,
        requested_by: str = "letta-integration",
        dry_run: bool = False,
        purge_prompt_copies: bool = True,
        **engine_kwargs: Any,
    ) -> LettaForgetOutcome:
        """Forget ``scope`` for ``user_id`` through ForgetSafe's engine.

        Order: plan (dry run), purge prompt copies of the affected agents, run the engine
        (which deletes through the Letta APIs, then SQL, vacuums and verifies), then
        re-record what Letta rebuilt (compiled prompts, scrubbed blocks). Capture is
        paused while this runs.
        """
        request = ForgetRequest(
            tenant_id=self.mg.tenant_id,
            user_id=user_id,
            scope=scope,
            requested_by=requested_by,
            reason=reason,
            dry_run=dry_run,
        )
        policy = engine_kwargs.pop("policy", LETTA_POLICY)
        if dry_run:
            return LettaForgetOutcome(
                _engine_forget(self.mg, request, policy=policy, **engine_kwargs)
            )
        self._suspended += 1
        try:
            purged: dict[str, int] = {}
            if purge_prompt_copies:
                purged = self.purge_prompt_copies(self._agents_of(request, policy))
            result = _engine_forget(self.mg, request, policy=policy, **engine_kwargs)
        finally:
            self._suspended -= 1
        return LettaForgetOutcome(result, purged, self.reconcile())

    def resume(self, request_id: str) -> LettaForgetOutcome:
        """Finish a forget request that was interrupted; capture stays paused meanwhile."""
        self._suspended += 1
        try:
            result = _engine_resume(self.mg, request_id)
        finally:
            self._suspended -= 1
        return LettaForgetOutcome(result, {}, self.reconcile())

    def _agents_of(self, request: ForgetRequest, policy: ForgetPolicy) -> list[str]:
        plan = _engine_forget(
            self.mg, request.model_copy(update={"dry_run": True}), policy=policy
        ).plan
        items = self.mg.graph.get_items(i.item_id for i in plan.items)
        return sorted({it.user_id for it in items.values() if it.user_id != ORG_USER})

    def forget_letta_ids(
        self, user_id: str, letta_ids: Sequence[str], **kwargs: Any
    ) -> LettaForgetOutcome:
        """Forget messages, blocks or passages by their Letta ids (all recorded revisions)."""
        ids = self._item_ids(letta_ids)
        return self.forget(ItemScope(ids=ids), user_id=user_id, **kwargs)

    def item_for(self, letta_id: str) -> MemoryItem | None:
        """Latest graph item recorded for a Letta message, block or passage id."""
        return self._latest(letta_id)


# ----------------------------------------------------------------------------------------
# local Postgres and offline harness (tests and demos)
# ----------------------------------------------------------------------------------------


class LocalPostgres:
    """A throw-away PostgreSQL with pgvector from the ``pgserver`` wheel (no network)."""

    def __init__(self, directory: Path) -> None:
        """Initialise and start a cluster in ``directory`` on a free local port."""
        pgserver = importlib.import_module("pgserver")
        self._bin = Path(str(pgserver.__file__)).parent / "pginstall" / "bin"
        self._dir = Path(directory)
        self._data = self._dir / "data"
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = int(s.getsockname()[1])
        self._run("initdb", "-D", str(self._data), "-U", "letta", "--auth=trust")
        self._run(
            "pg_ctl",
            "-D",
            str(self._data),
            "-o",
            f"-p {self.port} -h 127.0.0.1 -k {self._dir}",
            "-l",
            str(self._dir / "pg.log"),
            "-w",
            "start",
        )
        self._run("createdb", "-h", "127.0.0.1", "-p", str(self.port), "-U", "letta", "letta")
        self._run(
            "psql",
            "-h",
            "127.0.0.1",
            "-p",
            str(self.port),
            "-U",
            "letta",
            "letta",
            "-c",
            "create extension vector",
        )

    def _run(self, exe: str, *args: str) -> None:
        subprocess.run([str(self._bin / exe), *args], check=True, capture_output=True)

    @property
    def uri(self) -> str:
        """Connection URI in the form Letta's ``LETTA_PG_URI`` expects."""
        return f"postgresql://letta@127.0.0.1:{self.port}/letta?ssl=disable"

    def stop(self) -> None:
        """Stop the cluster."""
        self._run("pg_ctl", "-D", str(self._data), "-m", "immediate", "stop")

    def data_dir(self) -> Path:
        """Directory holding the cluster's files."""
        return self._data


def have_local_postgres() -> bool:
    """Whether the ``pgserver`` wheel (bundled PostgreSQL and pgvector) is installed."""
    try:
        importlib.import_module("pgserver")
    except ImportError:
        return False
    return True


class LocalLetta:
    """Letta's real ORM and managers on a local PostgreSQL, with no model and no network.

    ``LETTA_PG_URI`` is read when ``letta`` is first imported, so create this before any
    other code imports Letta in the process. Agents are created with
    ``AgentManager.create_agent_async`` and memory tools run through the real
    ``LettaCoreToolExecutor``; only the LLM call that would normally choose the tool is
    replaced by the caller.
    """

    def __init__(self, directory: Path, *, embedding_dim: int = 64) -> None:
        """Start PostgreSQL, point Letta at it and create the schema."""
        self.embedding_dim = embedding_dim
        existing = os.environ.get("LETTA_PG_URI")
        self.pg: LocalPostgres | None = None
        if existing is None:
            self.pg = LocalPostgres(directory)
            os.environ["LETTA_PG_URI"] = self.pg.uri
        os.environ.setdefault("LETTA_DIR", str(directory))
        self.bridge = LettaBridge()
        self._create_schema()
        self.actor = self.bridge.run(self._actor())

    def _create_schema(self) -> None:
        from sqlalchemy import create_engine, text

        base = _letta("orm.base").Base
        importlib.import_module("letta.orm")
        uri = os.environ["LETTA_PG_URI"].replace("postgresql://", "postgresql+pg8000://", 1)
        uri = uri.split("?")[0]
        engine = create_engine(uri)
        base.metadata.create_all(engine)
        with engine.begin() as conn:
            # Letta's migrations create this default; create_all does not.
            conn.execute(text("create sequence if not exists message_seq_id"))
            conn.execute(
                text(
                    "alter table messages alter column sequence_id"
                    " set default nextval('message_seq_id')"
                )
            )
        engine.dispose()

    async def _actor(self) -> Any:
        await (
            _letta("services.organization_manager")
            .OrganizationManager()
            .create_default_organization_async()
        )
        return await _letta("services.user_manager").UserManager().get_actor_or_default_async()

    def create_agent(self, name: str, blocks: dict[str, str]) -> Any:
        """Create an agent with core memory ``blocks`` (label to value); returns its state."""
        agent_mod, llm_mod, emb_mod, blk_mod = (
            _letta("schemas.agent"),
            _letta("schemas.llm_config"),
            _letta("schemas.embedding_config"),
            _letta("schemas.block"),
        )
        llm = llm_mod.LLMConfig(
            model="offline",
            model_endpoint_type="openai",
            model_endpoint="http://127.0.0.1:9/v1",
            context_window=8192,
        )
        emb = emb_mod.EmbeddingConfig(
            embedding_endpoint_type="openai",
            embedding_endpoint="http://127.0.0.1:9/v1",
            embedding_model="offline",
            embedding_dim=self.embedding_dim,
            embedding_chunk_size=300,
        )
        create = agent_mod.CreateAgent(
            name=name,
            llm_config=llm,
            embedding_config=emb,
            include_base_tools=False,
            memory_blocks=[blk_mod.CreateBlock(label=k, value=v) for k, v in blocks.items()],
        )
        manager = _letta("services.agent_manager").AgentManager()
        return self.bridge.run(manager.create_agent_async(create, actor=self.actor))

    def add_message(self, agent_id: str, role: str, text: str | None = None, **fields: Any) -> Any:
        """Persist one message through ``MessageManager.create_many_messages_async``."""
        msg_mod, enums, content = (
            _letta("schemas.message"),
            _letta("schemas.enums"),
            _letta("schemas.letta_message_content"),
        )
        parts = [content.TextContent(text=text)] if text is not None else None
        message = msg_mod.Message(
            agent_id=agent_id, role=enums.MessageRole(role), content=parts, **fields
        )
        manager = _letta("services.message_manager").MessageManager()
        return self.bridge.run(manager.create_many_messages_async([message], actor=self.actor))[0]

    def run_tool(self, agent_id: str, name: str, **args: Any) -> Any:
        """Run a core memory tool exactly as the agent loop does, via ``LettaCoreToolExecutor``."""
        return self.bridge.run(self._run_tool(agent_id, name, args))

    async def _run_tool(self, agent_id: str, name: str, args: dict[str, Any]) -> Any:
        mods = {
            m: _letta(f"services.{m}_manager")
            for m in ("agent", "message", "block", "passage", "run")
        }
        agents = mods["agent"].AgentManager()
        state = await agents.get_agent_by_id_async(
            agent_id=agent_id, actor=self.actor, include_relationships=["memory", "sources"]
        )
        core = _letta("services.tool_executor.core_tool_executor").LettaCoreToolExecutor(
            message_manager=mods["message"].MessageManager(),
            agent_manager=agents,
            block_manager=mods["block"].BlockManager(),
            run_manager=mods["run"].RunManager(),
            passage_manager=mods["passage"].PassageManager(),
            actor=self.actor,
        )
        result = await core.execute(name, args, None, self.actor, agent_state=state)
        if result.status != "success":
            raise LettaIntegrationError(f"{name} failed: {type(result.func_return).__name__}")
        return result.func_return

    def use_embedder(self, embedder: Embedder) -> Callable[[], None]:
        """Make Letta's passage embedding call ``embedder`` instead of a remote API.

        Returns a function that restores the original client factory.
        """
        module = _letta("services.passage_manager")
        original = module.LLMClient.create
        dim = self.embedding_dim

        class _Client:
            async def request_embeddings(self, texts: list[str], config: Any) -> list[list[float]]:
                return [list(map(float, v[:dim])) for v in embedder.embed(texts)]

        module.LLMClient.create = staticmethod(lambda *a, **k: _Client())

        def restore() -> None:
            module.LLMClient.create = original

        return restore

    def stop(self) -> None:
        """Stop the loop and the database."""
        with contextlib.suppress(Exception):
            self.bridge.run(_letta("server.db").engine.dispose())
        self.bridge.close()
        if self.pg is not None:
            self.pg.stop()


__all__ = [
    "LETTA_POLICY",
    "LETTA_STORE",
    "MEMORY_TOOLS",
    "PASSAGE_STORE",
    "SWEEP_STORE",
    "LettaBlockStore",
    "LettaBridge",
    "LettaForgetOutcome",
    "LettaForgetSafe",
    "LettaIntegrationError",
    "LettaMessageStore",
    "LettaPassageStore",
    "LettaSweepStore",
    "LettaTextFacade",
    "LocalLetta",
    "LocalPostgres",
    "have_local_postgres",
    "split_key",
]
