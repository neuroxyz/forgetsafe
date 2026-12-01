"""API other code uses to record lineage.

``record_item`` persists a standalone item (raw input). Derived items are created
with ``make_item`` and handed to ``graph.derive(...)`` so the derivation and its
outputs are written in one transaction, or not at all.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar, Token
from datetime import datetime
from types import TracebackType
from typing import TYPE_CHECKING, Any, ParamSpec

from forgetsafe.lineage.graph import LineageError, LineageGraph
from forgetsafe.lineage.hashing import hash_params
from forgetsafe.lineage.model import (
    Derivation,
    ItemKind,
    ItemStatus,
    MemoryItem,
    Operator,
    Origin,
    SubjectTag,
    SubjectType,
    new_ulid,
    utcnow,
)

if TYPE_CHECKING:
    from forgetsafe.pipeline.llm import LLM, Completion, Message

_ACTIVE: ContextVar[DerivationBuilder | None] = ContextVar(
    "forgetsafe_active_derivation", default=None
)


def current_derivation() -> DerivationBuilder | None:
    """Return the derivation being recorded in this context, if any."""
    return _ACTIVE.get()


def make_subject(
    graph: LineageGraph,
    tenant_id: str,
    type: SubjectType | str,
    value: str,
    *,
    display: str | None = None,
    confidence: float = 1.0,
) -> SubjectTag:
    """Build a subject tag whose value is hashed with the tenant salt."""
    return SubjectTag(
        type=SubjectType(type),
        value_hash=graph.hash_value(tenant_id, value.strip().lower()),
        display=display,
        confidence=confidence,
    )


def make_item(
    graph: LineageGraph,
    *,
    kind: ItemKind | str,
    tenant_id: str,
    user_id: str,
    content: str | bytes,
    store: str,
    store_key: str,
    session_id: str | None = None,
    subjects: Iterable[SubjectTag] = (),
    origin: Origin | str = Origin.USER,
    origin_ref: str | None = None,
    status: ItemStatus = ItemStatus.LIVE,
    created_at: datetime | None = None,
    item_id: str | None = None,
) -> MemoryItem:
    """Build an item (hashing its content) without persisting it.

    Pass ``item_id`` when the store key must equal the id.
    """
    return MemoryItem(
        id=item_id or new_ulid(),
        kind=ItemKind(kind),
        tenant_id=tenant_id,
        user_id=user_id,
        session_id=session_id,
        created_at=created_at or utcnow(),
        store=store,
        store_key=store_key,
        content_hash=graph.hash_value(tenant_id, content),
        subjects=list(subjects),
        origin=Origin(origin),
        origin_ref=origin_ref,
        status=status,
    )


def record_item(graph: LineageGraph, **kwargs: Any) -> MemoryItem:
    """Create and persist an item that has no derivation (see :func:`make_item`)."""
    item = make_item(graph, **kwargs)
    graph.add_item(item)
    return item


def _ids(values: Iterable[MemoryItem | str]) -> list[str]:
    return list(dict.fromkeys(v.id if isinstance(v, MemoryItem) else v for v in values))


class DerivationBuilder:
    """Context manager that writes a derivation and its outputs atomically."""

    def __init__(
        self,
        graph: LineageGraph,
        operator: Operator,
        *,
        inputs: Iterable[MemoryItem | str],
        context: Iterable[MemoryItem | str],
        model_id: str | None,
        params: Mapping[str, Any],
        operator_version: str,
        transient: bool = False,
    ) -> None:
        """Collect the derivation's metadata; nothing is written until exit."""
        self._transient = transient
        self._graph = graph
        self._operator = operator
        self._inputs = _ids(inputs)
        self._context = _ids(context)
        self._model_id = model_id
        self._params = dict(params)
        self._version = operator_version
        self._outputs: list[MemoryItem] = []
        self._rollback: list[Callable[[], object]] = []
        self.derivation: Derivation | None = None
        self._token: Token[DerivationBuilder | None] | None = None

    def output(self, item: MemoryItem) -> MemoryItem:
        """Register a new (unpersisted) output item."""
        self._outputs.append(item)
        return item

    def add_context(self, item_ids: Iterable[MemoryItem | str]) -> None:
        """Record items that were visible to the operator but are not sources."""
        known = set(self._context)
        for i in _ids(item_ids):
            if i not in known:
                known.add(i)
                self._context.append(i)

    def complete(self, llm: LLM, messages: Sequence[Message], **params: Any) -> Completion:
        """Call the model and record every item in the prompt as context.

        This is the only sanctioned way for pipeline code to reach a model, so a
        prompt can never be sent without its items landing in the lineage.
        """
        completion = llm.complete(messages, **params)
        self.add_context(completion.context_item_ids)
        if self._model_id is None:
            self._model_id = completion.model_id
        return completion

    def on_rollback(self, callback: Callable[[], object]) -> None:
        """Run ``callback`` if the derivation is abandoned.

        Use it to remove content already written to a store: an item that never
        reached the graph could otherwise never be found, and so never forgotten.
        """
        self._rollback.append(callback)

    def __enter__(self) -> DerivationBuilder:
        """Begin collecting outputs."""
        self._token = _ACTIVE.set(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Commit on success; on error undo everything and let the error propagate."""
        if self._token is not None:
            _ACTIVE.reset(self._token)
            self._token = None
        if exc_type is not None:
            self._undo()
            return
        try:
            self._commit()
        except BaseException:
            self._undo()
            raise

    def _undo(self) -> None:
        for callback in reversed(self._rollback):
            callback()
        self._rollback.clear()

    def _commit(self) -> None:
        if self._transient:
            if self._outputs:
                raise LineageError("a transient derivation cannot have outputs")
            return
        if not self._outputs:
            raise LineageError("a derivation must register at least one output")
        d = Derivation(
            output_item_ids=[o.id for o in self._outputs],
            input_item_ids=self._inputs,
            context_item_ids=self._context,
            operator=self._operator,
            operator_version=self._version,
            model_id=self._model_id,
            params_hash=hash_params(self._params),
            params=self._params,
        )
        with self._graph.engine.begin() as conn:
            users = {(o.tenant_id, o.user_id) for o in self._outputs}
            # Same transaction as the insert, so a forget cannot slip in between check and write.
            self._graph._guard(conn, users, self._inputs + self._context)
            for out in self._outputs:
                self._graph._insert_item(conn, out)
            self._graph._insert_derivation(conn, d)
        self.derivation = d


P = ParamSpec("P")


def _collect_items(value: object) -> list[MemoryItem]:
    if isinstance(value, MemoryItem):
        return [value]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [i for v in value for i in _collect_items(v)]
    return []


def tracked(
    operator: Operator | str,
    *,
    operator_version: str = "1",
    model_id: str | None = None,
) -> Callable[[Callable[P, Any]], Callable[..., list[MemoryItem]]]:
    """Record lineage for a function that maps memory items to new items.

    The wrapped function is called with the same arguments; the wrapper
    additionally requires keyword-only ``graph`` and ``context`` (pass ``[]``
    when nothing else was visible). Every ``MemoryItem`` found in the arguments
    is recorded as an input. The function must return unsaved items (see
    :func:`make_item`), alone or in a sequence; they are persisted atomically.
    """
    op = Operator(operator)

    def decorate(fn: Callable[P, Any]) -> Callable[..., list[MemoryItem]]:
        @functools.wraps(fn)
        def wrapper(
            *args: Any,
            graph: LineageGraph | None = None,
            context: Sequence[MemoryItem | str] | None = None,
            params: Mapping[str, Any] | None = None,
            **kwargs: Any,
        ) -> list[MemoryItem]:
            if graph is None:
                raise TypeError(f"{fn.__name__}() requires a keyword argument 'graph'")
            if context is None:
                # Forcing the choice keeps "what did the model see" from being forgotten.
                raise TypeError(f"{fn.__name__}() requires an explicit 'context' (use [] if none)")
            inputs = _collect_items(list(args)) + _collect_items(list(kwargs.values()))
            with graph.derive(
                op,
                inputs=inputs,
                context=context,
                model_id=model_id,
                params=params,
                operator_version=operator_version,
            ) as d:
                result = fn(*args, **kwargs)
                outputs = _collect_items(result)
                if not outputs:
                    raise LineageError(f"{fn.__name__}() returned no MemoryItem")
                for out in outputs:
                    d.output(out)
            return outputs

        return wrapper

    return decorate


__all__ = [
    "DerivationBuilder",
    "current_derivation",
    "make_item",
    "make_subject",
    "new_ulid",
    "record_item",
    "tracked",
]
