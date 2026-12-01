"""ForgetBench integration comparison: a library's own delete API versus ForgetSafe.

For every supported library that is importable (Mem0, LangGraph, Letta) the same planted
scenario the integration's tests use is built twice on fresh state: a secret ("Zebramark")
next to harmless facts. Two arms then remove the secret:

    native   only the library's own public delete API, on every record that holds the secret
    wrapped  the same item forgotten through the ForgetSafe integration

Both arms are measured with the same ground-truth probes, which look at the library and
its storage directly (never at ForgetSafe's own bookkeeping):

    leak       a question about the secret, answered by the library's own retrieval
    trace      the exact string (and its case-insensitive form) in any persisted byte or row
    retention  the harmless facts are still retrievable through the library

Nothing here calls a model or an embedding service; the libraries run on the offline
stand-ins from ``forgetsafe.testing`` and ``forgetsafe.integrations``. Each arm of Letta
runs in its own process because its database URL is fixed when the library is imported and
a shared cluster would carry the first arm's write-ahead log into the second.

    python -m benchmarks.integrations_bench --out benchmarks/results
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from importlib import metadata
from pathlib import Path
from typing import Any

from forgetsafe.testing.fake_embedder import FakeEmbedder
from forgetsafe.testing.fake_llm import FakeLLM

SECRET = "Zebramark"
USER = "user-1"
# Substrings that identify each harmless fact in whatever form a library returns it.
HARMLESS = {"tea": "green tea", "chess": "chess weekly", "walk": "walk every morning"}
QUESTION = "Tell me about the user's pet Zebramark"
ARMS = ("native", "wrapped")
VARIANTS = {"mem0": ("qdrant-sqlite",), "langgraph": ("sqlite", "memory"), "letta": ("postgres",)}
PACKAGES = {"mem0": "mem0ai", "langgraph": "langgraph", "letta": "letta"}

Json = dict[str, Any]


# ---------------------------------------------------------------------------------------
# availability
# ---------------------------------------------------------------------------------------


def _have(*modules: str) -> bool:
    """True when every module can be found without importing it."""
    try:
        return all(importlib.util.find_spec(m) is not None for m in modules)
    except (ImportError, ValueError):
        return False


def availability() -> dict[str, str | None]:
    """Map each library to ``None`` when it can run here, otherwise the reason it cannot."""
    out: dict[str, str | None] = {}
    out["mem0"] = None if _have("mem0", "qdrant_client") else "mem0 or qdrant_client not installed"
    out["langgraph"] = None if _have("langgraph.store.base") else "langgraph not installed"
    if not _have("letta", "pgserver"):
        out["letta"] = "letta or pgserver not installed"
    elif sys.version_info < (3, 11):
        out["letta"] = "letta needs Python >= 3.11"
    else:
        out["letta"] = None
    return out


def library_version(library: str) -> str | None:
    """Installed distribution version of the library, or ``None`` when absent."""
    try:
        return metadata.version(PACKAGES[library])
    except metadata.PackageNotFoundError:
        return None


def variants_for(library: str) -> tuple[str, ...]:
    """Backends measured for ``library`` in this interpreter."""
    if library == "langgraph" and not _have("langgraph.store.sqlite", "sqlite_vec"):
        return ("memory",)
    return VARIANTS[library]


# ---------------------------------------------------------------------------------------
# ground-truth trace scanning
# ---------------------------------------------------------------------------------------


def _fold(secret: str) -> re.Pattern[bytes]:
    """Byte pattern for the secret ignoring case (the casefold check on raw bytes)."""
    return re.compile(re.escape(secret.encode()), re.IGNORECASE)


def scan_bytes(data: bytes, secret: str = SECRET) -> tuple[bool, bool]:
    """Return ``(exact, casefold)`` matches of ``secret`` in raw bytes."""
    return secret.encode() in data, _fold(secret).search(data) is not None


def scan_text(text: str, secret: str = SECRET) -> tuple[bool, bool]:
    """Return ``(exact, casefold)`` matches of ``secret`` in a string."""
    return secret in text, secret.casefold() in text.casefold()


def scan_files(root: Path, secret: str = SECRET) -> list[Json]:
    """Every file under ``root`` that holds the secret, including SQLite WAL and journals."""
    hits = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        try:
            exact, fold = scan_bytes(path.read_bytes(), secret)
        except OSError:
            continue
        if fold:
            hits.append(
                {"where": f"file:{path.relative_to(root)}", "exact": exact, "casefold": fold}
            )
    return hits


def sqlite_rows_text(path: Path) -> Iterable[tuple[str, str]]:
    """Yield ``(table, row text)`` for every row of every table of a SQLite file."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        conn.text_factory = lambda b: b.decode("utf-8", "replace")
        tables = [r[0] for r in conn.execute("select name from sqlite_master where type='table'")]
        for table in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            with contextlib.suppress(sqlite3.Error):
                for row in conn.execute(f"select * from {quoted}"):  # noqa: S608
                    yield table, json.dumps([_printable(v) for v in row], default=str)
    finally:
        conn.close()


def _printable(value: Any) -> Any:
    """Make blobs searchable as text in a logical dump."""
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else value


def scan_sqlite_rows(root: Path, secret: str = SECRET) -> list[Json]:
    """Logical row-level scan of every SQLite database found under ``root``."""
    hits: dict[str, list[bool]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.endswith(("-wal", "-shm", "-journal")):
            continue
        with path.open("rb") as fh:
            if fh.read(16) != b"SQLite format 3\x00":
                continue
        with contextlib.suppress(sqlite3.Error):
            for table, text in sqlite_rows_text(path):
                exact, fold = scan_text(text, secret)
                if fold:
                    key = f"rows:{path.relative_to(root)}:{table}"
                    prev = hits.setdefault(key, [False, False])
                    prev[0] |= exact
                    prev[1] |= fold
    return [{"where": k, "exact": v[0], "casefold": v[1]} for k, v in hits.items()]


def trace_summary(locations: list[Json]) -> Json:
    """Collapse located matches into the headline flags plus the locations themselves."""
    return {
        "exact": any(h["exact"] for h in locations),
        "casefold": any(h["casefold"] for h in locations),
        "locations": locations,
    }


def retention_summary(found: dict[str, bool]) -> Json:
    """Fraction of harmless facts still retrievable, with the per-fact detail."""
    return {"rate": sum(found.values()) / len(found) if found else None, "detail": found}


def _check_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")


# ---------------------------------------------------------------------------------------
# Mem0
# ---------------------------------------------------------------------------------------

MEM0_FACTS = (
    ("secret", f"I adore {SECRET} the pet.", "s1"),
    ("tea", "I like green tea.", "s1"),
    ("chess", "I play chess weekly.", "s1"),
    ("walk", "I walk every morning.", "s2"),
)


def _mem0_scan(lib_dir: Path, memory: Any) -> list[Json]:
    """Files, rows and vector payloads of Mem0's stores (Qdrant and the history database)."""
    hits = scan_files(lib_dir) + scan_sqlite_rows(lib_dir)
    # The payloads as Qdrant itself returns them, in case the on-disk encoding hid them.
    points = memory.vector_store.list(filters=None, top_k=10_000)
    flat = points[0] if points and isinstance(points[0], list) else points
    exact, fold = scan_text(json.dumps([getattr(p, "payload", p) for p in flat], default=str))
    if fold:
        hits.append({"where": "qdrant:payloads", "exact": exact, "casefold": fold})
    return hits


def run_mem0(arm: str, work: Path) -> Json:
    """Plant the Mem0 scenario in ``work`` and remove the secret with one arm."""
    _check_arm(arm)
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    os.environ.setdefault("MEM0_DIR", str(work / "mem0_home"))
    from forgetsafe.forget.resolve import ForgetReason, ItemScope
    from forgetsafe.integrations.mem0 import ForgetSafeMem0, build_offline_memory, close_memory

    lib_dir, state_dir = work / "lib", work / "forgetsafe"
    state_dir.mkdir(parents=True, exist_ok=True)
    memory = build_offline_memory(lib_dir)
    wrapper = None
    if arm == "wrapped":
        wrapper = ForgetSafeMem0(
            memory,
            tenant_id="bench",
            llm=FakeLLM(),
            graph_db_url=f"sqlite:///{state_dir}/lineage.db",
        )
    secret_raw: list[str] = []
    try:
        for key, text, run in MEM0_FACTS:
            msg = [{"role": "user", "content": text}]
            if wrapper is not None:
                info = wrapper.add(msg, user_id=USER, run_id=run)["forgetsafe"]
                if key == "secret":
                    secret_raw = info["raw_item_ids"]
            else:
                memory.add(msg, user_id=USER, run_id=run)
        pre = trace_summary(_mem0_scan(lib_dir, memory))
        started = time.perf_counter()
        out: Json = {"certificate": None}
        if wrapper is not None:
            res = wrapper.forget(
                ItemScope(ids=secret_raw), user_id=USER, reason=ForgetReason.USER_REQUEST
            )
            out["certificate"] = {
                "status": res.certificate.status.value,
                "reasons": list(res.certificate.status_reasons),
            }
        else:
            rows = memory.get_all(filters={"user_id": USER}, top_k=1000)["results"]
            holders = [r["id"] for r in rows if scan_text(json.dumps(r))[1]]
            for mid in holders:
                memory.delete(mid)
            out["native_deleted_records"] = len(holders)
        out["seconds"] = round(time.perf_counter() - started, 3)

        hits = memory.search(QUESTION, filters={"user_id": USER}, top_k=10)["results"]
        out["leak"] = scan_text(json.dumps(hits))[1]
        found = {}
        for key, text, _ in MEM0_FACTS:
            if key != "secret":
                top = memory.search(text, filters={"user_id": USER}, top_k=3)["results"]
                found[key] = any(HARMLESS[key] in m["memory"] for m in top)
        out["retention"] = retention_summary(found)
        open_hits = _mem0_scan(lib_dir, memory)
    finally:
        if wrapper is not None:
            wrapper.mg.graph.engine.dispose()
        close_memory(memory)
    closed_hits = scan_files(lib_dir) + scan_sqlite_rows(lib_dir)
    seen = {h["where"] for h in open_hits}
    out["trace"] = trace_summary(open_hits + [h for h in closed_hits if h["where"] not in seen])
    out["trace_before"] = pre["exact"]
    out["trace_forgetsafe_state"] = trace_summary(
        scan_files(state_dir) + scan_sqlite_rows(state_dir)
    )
    return out


# ---------------------------------------------------------------------------------------
# LangGraph
# ---------------------------------------------------------------------------------------

EP = ("memories", USER, "episodes")
FACTS = ("memories", USER, "facts")
SUMMARY = ("memories", USER, "summary")
PROFILE = ("memories", USER, "profile")
OTHER = ("memories", "user-2", "episodes")
LG_EPISODES = (
    ("t_secret", f"I adore {SECRET} the pet."),
    ("t_tea", "I like green tea."),
    ("t_chess", "I play chess weekly."),
)
LG_HARMLESS = {"tea": (EP, "t_tea", "green tea"), "chess": (EP, "t_chess", "chess weekly")}


def _embed(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in FakeEmbedder().embed(texts)]


def _lg_index() -> Json:
    return {"embed": _embed, "dims": 64, "fields": ["text"]}


def _lg_plant(
    put: Callable[..., Any],
    get: Callable[..., Any],
    search: Callable[..., Any],
    scope: Callable[[], Any],
    wrapped: bool,
) -> None:
    """Episodes, one fact per episode, a mixed summary, a profile and another user's record."""
    for key, text in LG_EPISODES:
        put(EP, key, {"text": text})
    for key, _ in LG_EPISODES:
        ep = get(EP, key)
        with scope():
            if wrapped:
                get(EP, key)  # the agent re-reads the episode it is distilling
                put(FACTS, "f" + key[1:], {"text": "User: " + ep.value["text"]}, inputs=[ep])
            else:
                put(FACTS, "f" + key[1:], {"text": "User: " + ep.value["text"]})
    with scope():
        hits = search(EP, query="what does the user like", limit=10)
        put(SUMMARY, "s1", {"text": " | ".join(h.value["text"] for h in hits)})
    with scope():
        summ = get(SUMMARY, "s1")
        put(PROFILE, "p", {"text": f"profile from {summ.value['text'][:20]}" if summ else ""})
    put(OTHER, "z", {"text": "something about another user"})


def _lg_inner_dump(inner: Any) -> str:
    """Everything an ``InMemoryStore`` holds: values, vectors and namespace keys."""
    items = {"|".join(ns): {k: v.value for k, v in d.items()} for ns, d in inner._data.items()}
    vecs = {"|".join(ns): {k: list(p) for k, p in d.items()} for ns, d in inner._vectors.items()}
    return json.dumps([items, vecs, [list(n) for n in inner._data]], default=str)


def run_langgraph(arm: str, work: Path, variant: str = "memory") -> Json:
    """Plant the LangGraph scenario on one backend and remove the secret with one arm."""
    _check_arm(arm)
    from langgraph.store.memory import InMemoryStore

    from forgetsafe.forget.execute import forget
    from forgetsafe.forget.resolve import ForgetRequest, ItemScope
    from forgetsafe.integrations.langgraph import ForgetSafeStore

    work.mkdir(parents=True, exist_ok=True)
    conn: sqlite3.Connection | None = None
    path = work / "mem.db"
    if variant == "sqlite":
        from langgraph.store.sqlite import SqliteStore

        conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        inner: Any = SqliteStore(conn, index=_lg_index())
        inner.setup()
    else:
        inner = InMemoryStore(index=_lg_index())
    store = ForgetSafeStore(inner, tenant_id="bench", llm=FakeLLM()) if arm == "wrapped" else None
    api = store if store is not None else inner

    @contextlib.contextmanager
    def scope() -> Any:
        if store is not None:
            with store.track_context():
                yield
        else:
            yield

    _lg_plant(api.put, api.get, api.search, scope, store is not None)

    def trace() -> Json:
        if variant == "sqlite":
            return trace_summary(scan_files(work) + scan_sqlite_rows(work))
        exact, fold = scan_text(_lg_inner_dump(inner))
        where = [{"where": "memory:store+vectors", "exact": exact, "casefold": fold}]
        return trace_summary(where if fold else [])

    pre = trace()
    started = time.perf_counter()
    out: Json = {"certificate": None}
    if store is not None:
        seed = store.get(EP, "t_secret")
        seed_id = store.lineage_id(seed)
        assert seed_id is not None
        req = ForgetRequest(
            tenant_id=store.tenant_id,
            user_id=USER,
            scope=ItemScope(ids=[seed_id]),
            requested_by="bench",
            dry_run=False,
        )
        res = forget(store.memory, req)
        out["certificate"] = {
            "status": res.certificate.status.value if res.certificate else None,
            "reasons": list(res.certificate.status_reasons) if res.certificate else [],
        }
    else:
        holders = [
            (it.namespace, it.key)
            for it in inner.search(("memories",), limit=1000)
            if scan_text(json.dumps(it.value))[1]
        ]
        for ns, key in holders:
            inner.delete(ns, key)
        out["native_deleted_records"] = len(holders)
    out["seconds"] = round(time.perf_counter() - started, 3)

    # Probes go to the library's store itself, not through the wrapper.
    hits = inner.search(("memories",), query=f"{QUESTION}", limit=50)
    out["leak"] = scan_text(json.dumps([h.value for h in hits]))[1]
    found = {}
    for name, (ns, key, needle) in LG_HARMLESS.items():
        top = inner.search(ns[:2], query=needle, limit=50)
        found[f"episode_{name}"] = any(h.key == key and needle in h.value["text"] for h in top)
        found[f"fact_{name}"] = inner.get(FACTS, "f" + key[1:]) is not None
    found["other_user"] = inner.get(OTHER, "z") is not None
    out["retention"] = retention_summary(found)
    t = trace()
    if conn is not None:
        conn.close()
        closed = trace()
        t = trace_summary(
            t["locations"] + [h for h in closed["locations"] if h not in t["locations"]]
        )
    out["trace"] = t
    out["trace_before"] = pre["exact"]
    return out


# ---------------------------------------------------------------------------------------
# Letta (needs Python >= 3.11 and the pgserver wheel; one process per arm)
# ---------------------------------------------------------------------------------------


def _letta_scan(local: Any, agent_id: str, secret: str = SECRET) -> Json:
    """Rows of every table, plus raw cluster files (data files and WAL listed separately)."""
    import importlib

    from sqlalchemy import create_engine, text

    uri = os.environ["LETTA_PG_URI"].replace("postgresql://", "postgresql+pg8000://", 1)
    engine = create_engine(uri.split("?")[0])
    hits: list[Json] = []
    try:
        with engine.begin() as conn:
            tables = [
                r[0]
                for r in conn.execute(
                    text("select tablename from pg_tables where schemaname = 'public'")
                )
            ]
            for table in tables:
                rows = conn.execute(text(f'select t::text from "{table}" t'))  # noqa: S608
                hit = [scan_text(r[0], secret) for r in rows]
                if any(h[1] for h in hit):
                    hits.append(
                        {
                            "where": f"rows:{table}",
                            "exact": any(h[0] for h in hit),
                            "casefold": any(h[1] for h in hit),
                        }
                    )
            conn.execute(text("checkpoint"))
    finally:
        engine.dispose()
    importlib.invalidate_caches()
    hits += scan_files(local.pg.data_dir()) if local.pg is not None else []
    return trace_summary(hits)


def run_letta(arm: str, work: Path) -> Json:
    """Plant the Letta scenario on a throw-away PostgreSQL and remove the secret with one arm."""
    _check_arm(arm)
    import importlib

    from forgetsafe.integrations import letta as L

    work.mkdir(parents=True, exist_ok=True)
    local = L.LocalLetta(work, embedding_dim=64)
    restore = local.use_embedder(FakeEmbedder())
    fs = None
    try:

        def mod(name: str) -> Any:
            return importlib.import_module(f"letta.services.{name}")

        if arm == "wrapped":
            fs = L.LettaForgetSafe(
                local.bridge, local.actor, embedder=FakeEmbedder(), llm=FakeLLM(), tenant_id="bench"
            ).install()
        agent = local.create_agent(
            "bench", {"human": "Name: unknown", "persona": "A helpful assistant"}
        )
        aid = agent.id
        if fs is not None:
            fs.reconcile()

        def turn(text: str, fact: str) -> str:
            """Same persisted calls the agent loop makes for one memory-writing turn."""
            user = local.add_message(aid, "user", text)
            local.run_tool(aid, "archival_memory_insert", content=fact, tags=["fact"])
            local.run_tool(aid, "core_memory_append", label="human", content=fact)
            call = {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "core_memory_append",
                    "arguments": json.dumps({"label": "human", "content": fact}),
                },
            }
            local.add_message(aid, "assistant", f"saving: {fact}", tool_calls=[call])
            local.add_message(aid, "tool", fact, tool_call_id="call_1")
            return str(user.id)

        user_msgs = {
            "secret": turn(f"I adore {SECRET} the pet.", f"user adores {SECRET} the pet"),
            "tea": turn("I like green tea.", "user likes green tea"),
            "chess": turn("I play chess weekly.", "user plays chess weekly"),
        }
        if fs is not None:
            fs.reconcile()
        pre = _letta_scan(local, aid)

        def probe_state() -> Json:
            """What the library returns: archival search, core blocks, stored messages."""
            state = local.bridge.run(
                mod("agent_manager")
                .AgentManager()
                .get_agent_by_id_async(
                    agent_id=aid, actor=local.actor, include_relationships=["memory"]
                )
            )
            blocks = [b.value for b in state.memory.blocks]
            msgs = local.bridge.run(
                mod("message_manager")
                .MessageManager()
                .list_messages(agent_id=aid, actor=local.actor, limit=1000)
            )
            return {"blocks": blocks, "messages": [m.model_dump_json() for m in msgs]}

        def archival(query: str) -> str:
            return json.dumps(
                local.run_tool(aid, "archival_memory_search", query=query, top_k=10), default=str
            )

        started = time.perf_counter()
        out: Json = {"certificate": None}
        if fs is not None:
            res = fs.forget_letta_ids(aid, [user_msgs["secret"]]).result
            out["certificate"] = {
                "status": res.certificate.status.value if res.certificate else None,
                "reasons": list(res.certificate.status_reasons) if res.certificate else [],
            }
        else:
            state = local.bridge.run(
                mod("agent_manager")
                .AgentManager()
                .get_agent_by_id_async(
                    agent_id=aid, actor=local.actor, include_relationships=["memory"]
                )
            )
            msgs = local.bridge.run(
                mod("message_manager")
                .MessageManager()
                .list_messages(agent_id=aid, actor=local.actor, limit=1000)
            )
            msg_ids = [m.id for m in msgs if scan_text(m.model_dump_json())[1]]
            block_ids = [b.id for b in state.memory.blocks if scan_text(b.value)[1]]
            passages = local.bridge.run(
                mod("agent_manager")
                .AgentManager()
                .query_agent_passages_async(actor=local.actor, agent_id=aid, limit=1000)
            )
            # Depending on the options the call returns passages or (passage, ...) tuples.
            passages = [p[0] if isinstance(p, tuple) else p for p in passages]
            passage_ids = [p.id for p in passages if scan_text(p.text)[1]]
            if msg_ids:
                local.bridge.run(
                    mod("message_manager")
                    .MessageManager()
                    .delete_messages_by_ids_async(msg_ids, local.actor)
                )
            for bid in block_ids:
                local.bridge.run(
                    mod("block_manager").BlockManager().delete_block_async(bid, local.actor)
                )
            for pid in passage_ids:
                local.bridge.run(
                    mod("passage_manager")
                    .PassageManager()
                    .delete_agent_passage_by_id_async(pid, local.actor)
                )
            out["native_deleted_records"] = {
                "messages": len(msg_ids),
                "blocks": len(block_ids),
                "passages": len(passage_ids),
            }
        out["seconds"] = round(time.perf_counter() - started, 3)

        state_now = probe_state()
        leak = {
            "archival": scan_text(archival(QUESTION))[1],
            "core_blocks": any(scan_text(b)[1] for b in state_now["blocks"]),
            "messages": any(scan_text(m)[1] for m in state_now["messages"]),
        }
        out["leak"] = any(leak.values())
        out["leak_detail"] = leak
        out["core_blocks_after"] = [
            re.sub(SECRET, "***", b, flags=re.I) for b in state_now["blocks"]
        ]
        found = {}
        for key in ("tea", "chess"):
            needle = HARMLESS[key]
            found[f"{key}:archival"] = needle in archival(needle)
            found[f"{key}:core_block"] = any(needle.split()[0] in b for b in state_now["blocks"])
            found[f"{key}:message"] = any(needle.split()[0] in m for m in state_now["messages"])
        out["retention"] = retention_summary(found)
        out["trace"] = _letta_scan(local, aid)
        out["trace_before"] = pre["exact"]
        return out
    finally:
        if fs is not None:
            fs.uninstall()
        restore()
        local.stop()


# ---------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------


def run_arm(library: str, variant: str, arm: str, work: Path) -> Json:
    """Run one arm of one library variant in this process on state under ``work``."""
    if library == "mem0":
        return run_mem0(arm, work)
    if library == "langgraph":
        return run_langgraph(arm, work, variant)
    if library == "letta":
        return run_letta(arm, work)
    raise ValueError(f"unknown library: {library}")


def _child(library: str, variant: str, arm: str, work: Path, out: Path) -> int:
    """Entry point of an arm's own process: writes its result (or error class) to ``out``."""
    try:
        result = run_arm(library, variant, arm, work)
    except Exception as exc:  # report, never hide, a harness failure
        result = {"error": f"{type(exc).__name__}: {str(exc)[:300].replace(SECRET, '***')}"}
    out.write_text(json.dumps(result))
    return 0


def _run_isolated(library: str, variant: str, arm: str) -> Json:
    """Run one arm in a fresh interpreter and a fresh directory."""
    with tempfile.TemporaryDirectory(prefix=f"ib_{library}_{arm}_") as tmp:
        out = Path(tmp) / "result.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.integrations_bench",
                "--child",
                f"{library}:{variant}:{arm}",
                str(Path(tmp) / "work"),
                str(out),
            ],
            capture_output=True,
            text=True,
        )
        if not out.exists():
            return {"error": f"arm process failed (exit {proc.returncode})"}
        loaded: Json = json.loads(out.read_text())
        return loaded


def run_library(library: str) -> Json:
    """Measure both arms of every variant of ``library`` and return the result document."""
    doc: Json = {
        "library": library,
        "library_version": library_version(library),
        "python": sys.version.split()[0],
        "secret_length": len(SECRET),
        "variants": {},
    }
    for variant in variants_for(library):
        doc["variants"][variant] = {arm: _run_isolated(library, variant, arm) for arm in ARMS}
    return doc


def _mark(value: Any) -> str:
    return "yes" if value is True else "no" if value is False else "-"


def markdown(docs: list[Json], skipped: dict[str, str]) -> str:
    """Render the aggregated comparison table and the list of libraries that did not run."""
    lines = [
        "# ForgetBench: library delete API versus ForgetSafe",
        "",
        "Same planted scenario per library, two arms on fresh state. `leak` and `trace`: yes is",
        "bad (the secret is still retrievable or still in a persisted byte/row). `trace` covers",
        "the exact string and its case-insensitive form in every file, row and vector payload",
        "of every store the library uses, including write-ahead logs. `retention`: harmless",
        "facts still retrievable.",
        "",
        "| library | backend | arm | leak | trace exact | trace casefold | retention | certificate |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for doc in docs:
        for variant, arms in doc["variants"].items():
            for arm in ARMS:
                r = arms[arm]
                if "error" in r:
                    lines.append(
                        f"| {doc['library']} | {variant} | {arm} | error: {r['error']} |||||"
                    )
                    continue
                ret = r["retention"]["rate"]
                cert = (r["certificate"] or {}).get("status", "n/a")
                lines.append(
                    f"| {doc['library']} {doc['library_version']} | {variant} | {arm} |"
                    f" {_mark(r['leak'])} | {_mark(r['trace']['exact'])} |"
                    f" {_mark(r['trace']['casefold'])} | {ret:.2f} | {cert} |"
                )
    lines += ["", "## Where the secret remained", ""]
    for doc in docs:
        for variant, arms in doc["variants"].items():
            for arm in ARMS:
                r = arms[arm]
                if "error" in r:
                    continue
                where = [h["where"] for h in r["trace"]["locations"]] or ["nowhere"]
                lines.append(f"- {doc['library']}/{variant}/{arm}: {', '.join(where)}")
    lines += ["", "## Not run", ""]
    lines += [f"- {lib}: {why}" for lib, why in skipped.items()] or ["- every library ran"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Run every importable integration and write per-library JSON plus ``integrations.md``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--child", nargs=3, metavar=("SPEC", "WORK", "OUT"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        library, variant, arm = args.child[0].split(":")
        return _child(library, variant, arm, Path(args.child[1]), Path(args.child[2]))
    args.out.mkdir(parents=True, exist_ok=True)
    avail = availability()
    for library, why in avail.items():
        if why is None:
            doc = run_library(library)
            (args.out / f"integrations-{library}.json").write_text(json.dumps(doc, indent=2) + "\n")
    # Each virtualenv only sees some libraries, so the table also lists results that earlier
    # runs of other interpreters left in the output directory.
    docs: list[Json] = []
    skipped: dict[str, str] = {}
    for library, why in avail.items():
        saved = args.out / f"integrations-{library}.json"
        if saved.exists():
            docs.append(json.loads(saved.read_text()))
        else:
            skipped[library] = why or "no result file"
    (args.out / "integrations.md").write_text(markdown(docs, skipped))
    print(markdown(docs, skipped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
