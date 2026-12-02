"""MCP server: remember, recall and forget through ForgetSafe, over stdio.

Deleting takes two calls, ``plan_forget`` then ``confirm_forget``, so an agent has to show
the plan to a person before anything is removed. Plans and certificates carry ids, kinds
and counts, never the forgotten text.
"""

from __future__ import annotations

import functools
import logging
import os
import re
from collections.abc import Callable
from typing import Any, Literal, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from forgetsafe._version import __version__
from forgetsafe.forget.execute import _row, confirm, forget
from forgetsafe.forget.resolve import (
    ConfirmationRequired,
    FactScope,
    ForgetReason,
    ForgetRequest,
    ItemScope,
    NaturalLanguageScope,
    Scope,
    SessionScope,
    SubjectScope,
    UserScope,
)
from forgetsafe.lineage.model import ItemKind, SubjectType
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.server.config import Settings, build_memory_graph
from forgetsafe.verify.certificate import load_signer, verify_certificate
from forgetsafe.verify.run import get_certificate as certificate_by_id
from forgetsafe.verify.run import latest_certificate

log = logging.getLogger("forgetsafe.mcp")

INSTRUCTIONS = (
    "Long-term memory with deletion that reaches everything built from a memory. "
    "Use remember to store something and recall to look it up. To forget, call plan_forget "
    "first, show the person what it would remove, and call confirm_forget only after they "
    "agree. Never call confirm_forget on your own initiative. Pass plan_forget only the "
    "memories the person meant, since recall also returns weak matches, and show the person "
    "any other memories the plan lists in also_removed. Certificates never contain the "
    "forgotten text."
)
MAX_TEXT = 8000
MAX_PREVIEW = 120
_ID = re.compile(r"^[A-Za-z0-9_.:@+-]{1,128}$")


_F = TypeVar("_F", bound=Callable[..., Any])


class ForgetSafeToolError(ToolError):
    """A failure with a message that is safe to show: it never carries memory content."""


def _clean_id(value: str, what: str) -> str:
    if not _ID.match(value):
        raise ForgetSafeToolError(f"{what} must be 1-128 characters of letters, digits and _.:@+-")
    return value


def _fail(exc: Exception, doing: str) -> ForgetSafeToolError:
    if isinstance(exc, ToolError | ConfirmationRequired | PipelineError):
        return ForgetSafeToolError(str(exc))
    log.error("%s failed: %s", doing, type(exc).__name__)
    return ForgetSafeToolError(f"{doing} failed ({type(exc).__name__}); see the server log")


def _guarded(fn: _F) -> _F:
    """Turn any unexpected error into a generic message, so no traceback or text is logged."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except Exception as exc:
            raise _fail(exc, fn.__name__) from None

    return wrapper  # type: ignore[return-value]


SOURCE_KINDS = (ItemKind.RAW_TURN, ItemKind.TOOL_OUTPUT, ItemKind.DOCUMENT)


def _sources_of(memory: MemoryGraph, fact_ids: list[str]) -> list[str]:
    """The messages the given facts were extracted from.

    Forgetting a fact while keeping the message that states it would leave the
    information in the store, and verification would rightly fail.
    """
    found: list[str] = []
    for item in memory.graph.get_items(fact_ids).values():
        if item.kind is not ItemKind.FACT:
            continue
        derivation = memory.graph.derivation_for_output(item.id)
        for source_id in derivation.input_item_ids if derivation else []:
            source = memory.graph.get_item(source_id)
            if source is not None and source.kind in SOURCE_KINDS and source_id not in found:
                found.append(source_id)
    return found


def _scope(
    item_ids: list[str] | None,
    session_id: str | None,
    subject_type: str | None,
    subject_value: str | None,
    description: str | None,
    everything: bool,
) -> Scope:
    chosen = [
        bool(item_ids),
        bool(session_id),
        bool(subject_type or subject_value),
        bool(description),
        everything,
    ]
    if sum(chosen) != 1:
        raise ForgetSafeToolError(
            "give exactly one of: item_ids, session_id, subject_type with subject_value, "
            "description, or everything=true"
        )
    if item_ids:
        return ItemScope(ids=list(dict.fromkeys(item_ids)))
    if session_id:
        return SessionScope(session_ids=[session_id])
    if subject_type or subject_value:
        if not (subject_type and subject_value):
            raise ForgetSafeToolError("subject_type and subject_value go together")
        try:
            kind = SubjectType(subject_type)
        except ValueError:
            valid = ", ".join(t.value for t in SubjectType)
            raise ForgetSafeToolError(f"subject_type must be one of: {valid}") from None
        return SubjectScope(type=kind, value=subject_value)
    if description:
        return NaturalLanguageScope(text=description)
    return UserScope()


def create_server(
    memory: MemoryGraph, *, default_user: str = "default", default_session: str = "default"
) -> MCPServer:
    """Build the server around an existing memory graph."""
    server = MCPServer("forgetsafe", instructions=INSTRUCTIONS, version=__version__)
    tenant = memory.tenant_id

    def user_of(user_id: str | None) -> str:
        return _clean_id(user_id or default_user, "user_id")

    def own(request_id: str) -> dict[str, Any]:
        try:
            row = _row(memory, request_id)
        except PipelineError:
            raise ForgetSafeToolError("unknown request_id") from None
        if row["tenant_id"] != tenant:
            raise ForgetSafeToolError("unknown request_id")
        return row

    @server.tool(
        annotations=ToolAnnotations(
            title="Remember", read_only_hint=False, destructive_hint=False, idempotent_hint=False
        )
    )
    @_guarded
    def remember(
        text: str, user_id: str | None = None, session_id: str | None = None
    ) -> dict[str, Any]:
        """Store something worth remembering and extract the facts in it.

        Returns the item id of the stored message. Facts are extracted right away so
        recall can find them.
        """
        if not text.strip():
            raise ForgetSafeToolError("text is empty")
        if len(text) > MAX_TEXT:
            raise ForgetSafeToolError(f"text is longer than {MAX_TEXT} characters")
        user = user_of(user_id)
        try:
            turn = memory.add_turn(
                user, _clean_id(session_id or default_session, "session_id"), "user", text
            )
        except Exception as exc:
            raise _fail(exc, "remember") from None
        try:
            facts = memory.extract_facts([turn.id])
        except PipelineError:
            return {
                "item_id": turn.id,
                "facts_extracted": 0,
                "note": "stored, but the model could not extract facts from it",
            }
        except Exception as exc:
            raise _fail(exc, "remember") from None
        return {"item_id": turn.id, "facts_extracted": len(facts)}

    @server.tool(
        annotations=ToolAnnotations(
            title="Build summaries and profile",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
        )
    )
    @_guarded
    def end_session(user_id: str | None = None, session_id: str | None = None) -> dict[str, Any]:
        """Finish a session: build its summary and update the person's profile."""
        user = user_of(user_id)
        try:
            result = memory.end_session(
                user, _clean_id(session_id or default_session, "session_id")
            )
        except Exception as exc:
            raise _fail(exc, "end_session") from None
        return {"facts": len(result.facts), "profile_items": len(result.profile_items)}

    @server.tool(
        annotations=ToolAnnotations(title="Recall", read_only_hint=True, destructive_hint=False)
    )
    @_guarded
    def recall(query: str, user_id: str | None = None, k: int = 5) -> dict[str, Any]:
        """Search what is remembered. Returns the best matches with their item ids.

        Results are ranked, not filtered, so weak matches can appear. Before passing ids to
        plan_forget, keep only the memories the person actually asked to forget.
        """
        user = user_of(user_id)
        try:
            found = memory.retrieve(user, query, max(1, min(k, 20)))
        except Exception as exc:
            raise _fail(exc, "recall") from None
        return {
            "memories": [
                {
                    "item_id": m.item_id,
                    "kind": m.kind.value,
                    "score": round(m.score, 3),
                    "text": m.text,
                    "source_ids": _sources_of(memory, [m.item_id]),
                }
                for m in found
            ]
        }

    @server.tool(
        annotations=ToolAnnotations(
            title="Plan a forget",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
        )
    )
    @_guarded
    def plan_forget(
        user_id: str | None = None,
        item_ids: list[str] | None = None,
        session_id: str | None = None,
        subject_type: Literal["person", "entity", "topic", "pii_type"] | None = None,
        subject_value: str | None = None,
        description: str | None = None,
        everything: bool = False,
        preview_candidates: bool = False,
        include_sources: bool = True,
        preview_collateral: bool = True,
    ) -> dict[str, Any]:
        """Show what forgetting would remove. Nothing is deleted.

        Give exactly one of item_ids, session_id, subject_type with subject_value, a plain
        description of what to forget, or everything=true. Show the result to the person and
        call confirm_forget with the returned request_id only after they agree. Set
        preview_candidates to include a short text preview of each candidate when the plan
        asks you to choose among candidates.

        When item_ids are facts (as recall returns), the sentence that states each one is
        removed from the message it came from, and other facts in that message stay. If a
        fact cannot be cut out that way, the whole message goes, and any other memories lost
        with it are listed in also_removed with a short preview: show them to the person
        before they confirm. Pass include_sources=false to forget the facts alone, which
        leaves the information in the message and fails verification.
        """
        user = user_of(user_id)
        scope = _scope(item_ids, session_id, subject_type, subject_value, description, everything)
        requested = set(scope.ids) if isinstance(scope, ItemScope) else set()
        added: list[str] = []
        asked_about_facts = False
        if isinstance(scope, ItemScope):
            kinds = {i.kind for i in memory.graph.get_items(scope.ids).values()}
            asked_about_facts = ItemKind.FACT in kinds
        if include_sources and isinstance(scope, ItemScope):
            if kinds == {ItemKind.FACT}:
                scope = FactScope(ids=scope.ids)
            elif ItemKind.FACT in kinds:
                added = [i for i in _sources_of(memory, scope.ids) if i not in scope.ids]
                scope = ItemScope(ids=[*scope.ids, *added])
        try:
            result = forget(
                memory,
                ForgetRequest(
                    tenant_id=tenant,
                    user_id=user,
                    scope=scope,
                    reason=ForgetReason.USER_REQUEST,
                    requested_by="mcp",
                    dry_run=True,
                ),
            )
        except Exception as exc:
            raise _fail(exc, "plan_forget") from None
        plan = result.plan
        candidates = []
        for c in plan.candidates:
            entry = dict(c)
            if preview_candidates:
                item = memory.graph.get_item(c["item_id"])
                text = memory.read_text(item) if item else None
                if text is not None:
                    entry["preview"] = text[:MAX_PREVIEW]
            candidates.append(entry)
        collateral = []
        # Facts extracted from a message that was itself the request are the forgotten
        # information, not collateral: only a request about facts can lose other ones.
        for planned in plan.items if asked_about_facts else []:
            if planned.kind != ItemKind.FACT.value or planned.item_id in requested:
                continue
            if planned.action.value == "keep_and_flag":
                continue
            entry = {"item_id": planned.item_id, "kind": planned.kind}
            if preview_collateral:
                fact = memory.graph.get_item(planned.item_id)
                text = memory.read_text(fact) if fact else None
                if text is not None:
                    entry["preview"] = text[:MAX_PREVIEW]
            collateral.append(entry)
        if collateral:
            warning = (
                f"This would also remove {len(collateral)} other memor"
                f"{'y' if len(collateral) == 1 else 'ies'}: show them to the person first. "
            )
        else:
            warning = ""
        return {
            "request_id": result.request_id,
            "scope": plan.scope_kind,
            "items_affected": len(plan.items),
            "sentences_cut_from_messages": len(plan.redactions),
            "also_removed": collateral,
            "counts": plan.counts(),
            "needs_candidate_choice": plan.needs_confirmation,
            "candidates": candidates,
            "added_sources": added,
            "summary": plan.summary(),
            "next": (
                warning
                + "Show this to the person. If they agree, call confirm_forget with request_id"
                + (" and the confirmed_item_ids they chose." if plan.needs_confirmation else ".")
                if plan.items or plan.needs_confirmation
                else "Nothing matched, so there is nothing to forget."
            ),
        }

    @server.tool(
        annotations=ToolAnnotations(
            title="Confirm a forget",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
        )
    )
    @_guarded
    def confirm_forget(
        request_id: str, confirmed_item_ids: list[str] | None = None
    ) -> dict[str, Any]:
        """Delete what a plan listed, then verify it. This cannot be undone.

        Call it only after the person has seen the plan and agreed. For a plan that asked
        to choose among candidates, pass the ids they chose in confirmed_item_ids.
        """
        row = own(request_id)
        if row["status"] != "planned":
            raise ForgetSafeToolError(
                f"request is {row['status']}; only a planned request can be confirmed"
            )
        try:
            result = confirm(memory, request_id, confirmed_item_ids=confirmed_item_ids)
        except ConfirmationRequired:
            raise ForgetSafeToolError(
                "this plan needs the ids of the candidates the person chose: pass confirmed_item_ids"
            ) from None
        except Exception as exc:
            raise _fail(exc, "confirm_forget") from None
        cert = result.certificate
        return {
            "request_id": request_id,
            "status": result.status,
            "certificate_id": cert.certificate_id if cert else None,
            "certificate_status": cert.status.value if cert else None,
            "status_reasons": list(cert.status_reasons) if cert else [],
            "removed": dict(cert.counts_by_kind) if cert else {},
        }

    @server.tool(
        annotations=ToolAnnotations(
            title="Get a deletion certificate", read_only_hint=True, destructive_hint=False
        )
    )
    @_guarded
    def get_certificate(
        request_id: str | None = None, certificate_id: str | None = None
    ) -> dict[str, Any]:
        """Fetch a signed deletion certificate by request id or certificate id.

        Returns the certificate and whether its signature is valid. It never contains the
        forgotten text.
        """
        if bool(request_id) == bool(certificate_id):
            raise ForgetSafeToolError("give either request_id or certificate_id")
        try:
            if request_id:
                own(request_id)
                cert = latest_certificate(memory, request_id)
            else:
                cert = certificate_by_id(memory, certificate_id or "")
        except ForgetSafeToolError:
            raise
        except Exception as exc:
            raise _fail(exc, "get_certificate") from None
        if cert is None or cert.tenant_id != tenant:
            raise ForgetSafeToolError("no such certificate")
        signer = load_signer(memory.graph)
        return {
            "signature_valid": verify_certificate(cert.model_dump_json(), signer.public_key_bytes),
            "certificate": cert.model_dump(mode="json"),
        }

    return server


def build_from_env() -> MCPServer:
    """Create the server from ``FORGETSAFE_*`` settings; stdout stays free for the protocol."""
    settings = Settings.from_env()
    memory = build_memory_graph(settings, os.environ.get("FORGETSAFE_TENANT", "default"))
    return create_server(
        memory,
        default_user=os.environ.get("FORGETSAFE_USER", "default"),
        default_session=os.environ.get("FORGETSAFE_SESSION", "default"),
    )


def main() -> None:
    """Console-script entry point: serve over stdio."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    build_from_env().run("stdio")


if __name__ == "__main__":
    main()
