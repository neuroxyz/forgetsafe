"""SQL-backed lineage graph with closure and classification queries.

Only ids, kinds, timestamps and salted hashes are stored here, never content.
"""

from __future__ import annotations

import enum
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    TypeDecorator,
    create_engine,
    event,
    select,
    union_all,
)
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import StaticPool

from forgetsafe.lineage.hashing import env_salt, generate_salt, salted_hash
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
    from forgetsafe.lineage.capture import DerivationBuilder

_CHUNK = 500


class LineageError(Exception):
    """Raised for inconsistent lineage; messages carry ids only."""


class ForgottenInputError(LineageError):
    """A derivation tried to use an item that has been forgotten."""


class ForgetInProgress(LineageError):
    """A forget request is running (or interrupted) for this user; resume or wait."""


# Set while a forget request executes so its own writes pass the commit guard.
ACTIVE_FORGET: ContextVar[str | None] = ContextVar("forgetsafe_active_forget", default=None)


class _UTCDateTime(TypeDecorator[datetime]):
    """Store datetimes as UTC and always return aware values (SQLite drops tzinfo)."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value


metadata = MetaData()

items_t = Table(
    "items",
    metadata,
    Column("id", String(26), primary_key=True),
    Column("kind", String(32), nullable=False),
    Column("tenant_id", String(128), nullable=False),
    Column("user_id", String(128), nullable=False),
    Column("session_id", String(128)),
    Column("created_at", _UTCDateTime, nullable=False),
    Column("store", String(64), nullable=False),
    Column("store_key", String(512), nullable=False),
    Column("content_hash", String(64), nullable=False),
    Column("origin", String(16), nullable=False),
    Column("origin_ref", Text),
    Column("status", String(24), nullable=False),
    Index("ix_items_tenant_user", "tenant_id", "user_id"),
    Index("ix_items_session", "session_id"),
    Index("ix_items_store_key", "store", "store_key"),
)

derivations_t = Table(
    "derivations",
    metadata,
    Column("id", String(26), primary_key=True),
    Column("operator", String(32), nullable=False),
    Column("operator_version", String(64), nullable=False),
    Column("model_id", String(256)),
    Column("params_hash", String(64), nullable=False),
    Column("params", JSON, nullable=False),
    Column("created_at", _UTCDateTime, nullable=False),
)


def _link_table(name: str) -> Table:
    return Table(
        name,
        metadata,
        Column("derivation_id", String(26), ForeignKey("derivations.id"), primary_key=True),
        Column("item_id", String(26), ForeignKey("items.id"), primary_key=True),
        Index(f"ix_{name}_item", "item_id"),
    )


inputs_t = _link_table("derivation_inputs")
context_t = _link_table("derivation_context")

# item_id is the primary key: an item has at most one producing derivation
outputs_t = Table(
    "derivation_outputs",
    metadata,
    Column("item_id", String(26), ForeignKey("items.id"), primary_key=True),
    Column("derivation_id", String(26), ForeignKey("derivations.id"), nullable=False),
    Index("ix_derivation_outputs_derivation", "derivation_id"),
)

subjects_t = Table(
    "subjects",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("item_id", String(26), ForeignKey("items.id"), nullable=False),
    Column("type", String(16), nullable=False),
    Column("value_hash", String(64), nullable=False),
    Column("confidence", Float, nullable=False),
    Index("ix_subjects_item", "item_id"),
    Index("ix_subjects_type_value", "type", "value_hash"),
)

tombstones_t = Table(
    "tombstones",
    metadata,
    Column("item_id", String(26), ForeignKey("items.id"), primary_key=True),
    Column("request_id", String(64), nullable=False),
    Column("created_at", _UTCDateTime, nullable=False),
    Index("ix_tombstones_request", "request_id"),
)

audit_t = Table(
    "audit",
    metadata,
    Column("id", String(26), primary_key=True),
    Column("request_id", String(64), nullable=False),
    Column("created_at", _UTCDateTime, nullable=False),
    Column("payload", JSON, nullable=False),
    Index("ix_audit_request", "request_id"),
)

secrets_t = Table(
    "secrets",
    metadata,
    Column("tenant_id", String(128), primary_key=True),
    Column("salt", LargeBinary, nullable=False),
)


backups_t = Table(
    "backups",
    metadata,
    Column("backup_id", String(26), primary_key=True),
    Column("tenant_id", String(128), nullable=False),
    Column("store", String(128), nullable=False),
    Column("label", String(256), nullable=False),
    Column("taken_at", _UTCDateTime, nullable=False),
    Column("expires_at", _UTCDateTime, nullable=True),
    Column("retired_at", _UTCDateTime, nullable=True),
    Index("ix_backups_tenant_store", "tenant_id", "store"),
)

forget_requests_t = Table(
    "forget_requests",
    metadata,
    Column("request_id", String(64), primary_key=True),
    Column("tenant_id", String(128), nullable=False),
    Column("user_id", String(128), nullable=False),
    Column("scope_kind", String(32), nullable=False),
    Column("requested_by", String(128), nullable=False),
    Column("reason", String(32), nullable=False),
    # planned -> running -> completed | completed_pending ; dry runs stay planned
    Column("status", String(24), nullable=False),
    Column("seeds", JSON, nullable=False),
    Column("meta", JSON, nullable=False),
    Column("created_at", _UTCDateTime, nullable=False),
    Column("updated_at", _UTCDateTime, nullable=False),
    Index("ix_forget_requests_user", "tenant_id", "user_id", "status"),
)

forget_steps_t = Table(
    "forget_steps",
    metadata,
    Column("request_id", String(64), ForeignKey("forget_requests.request_id"), primary_key=True),
    Column("idx", Integer, primary_key=True),
    Column("phase", String(24), nullable=False),
    Column("action", String(24), nullable=False),
    Column("item_id", String(26), nullable=False),
    Column("kind", String(32), nullable=False),
    Column("store", String(64), nullable=False),
    Column("status", String(16), nullable=False),
    Column("result", JSON, nullable=False),
)

certificates_t = Table(
    "certificates",
    metadata,
    Column("certificate_id", String(26), primary_key=True),
    Column("request_id", String(64), nullable=False),
    Column("status", String(24), nullable=False),
    Column("body", JSON, nullable=False),
    Column("created_at", _UTCDateTime, nullable=False),
    Index("ix_certificates_request", "request_id"),
)

item_marks_t = Table(
    "item_marks",
    metadata,
    Column("item_id", String(26), ForeignKey("items.id"), primary_key=True),
    Column("mark", String(32), primary_key=True),
)


class DescendantClass(str, enum.Enum):
    """How a descendant relates to the forget set."""

    FULLY_TAINTED = "fully_tainted"
    MIXED = "mixed"
    CONTEXT_ONLY = "context_only"


@dataclass(frozen=True)
class ClassifiedItem:
    """Classification of one descendant, with the edges that explain it."""

    item_id: str
    classification: DescendantClass
    derivation_id: str
    contaminated_inputs: tuple[str, ...]
    contaminated_context: tuple[str, ...]
    clean_inputs: tuple[str, ...]


@dataclass(frozen=True)
class ClassificationResult:
    """Typed result of :meth:`LineageGraph.classify_descendants`."""

    forget_set: frozenset[str]
    items: Mapping[str, ClassifiedItem]
    # Topological order (sources first): the order rederivation must follow.
    order: tuple[str, ...] = field(default_factory=tuple)

    def by_class(self, classification: DescendantClass) -> list[str]:
        """Return item ids with the given classification, in topological order."""
        return [i for i in self.order if self.items[i].classification is classification]


def _chunks(values: Sequence[str], size: int | None = None) -> Iterator[Sequence[str]]:
    size = size or _CHUNK
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _enable_sqlite_fk(dbapi_conn: Any, _record: Any) -> None:
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA foreign_keys=ON")
    cur.close()


class LineageGraph:
    """Lineage storage on SQLite (default) or Postgres."""

    def __init__(self, url: str = "sqlite://", *, engine: Engine | None = None) -> None:
        """Open (and create if needed) the lineage tables at ``url``."""
        if engine is None:
            if url.startswith("sqlite"):
                kwargs: dict[str, Any] = {"connect_args": {"check_same_thread": False}}
                if url in ("sqlite://", "sqlite:///:memory:"):
                    # One shared connection, otherwise each checkout sees an empty DB.
                    kwargs["poolclass"] = StaticPool
                engine = create_engine(url, **kwargs)
                event.listen(engine, "connect", _enable_sqlite_fk)
            else:
                engine = create_engine(url)
        self.engine = engine
        metadata.create_all(engine)
        self._salts: dict[str, bytes] = {}

    # ----- salts and hashing -------------------------------------------------

    def salt_for(self, tenant_id: str) -> bytes:
        """Return the tenant salt: environment first, else the secrets table."""
        cached = self._salts.get(tenant_id)
        if cached is not None:
            return cached
        salt = env_salt(tenant_id)
        if salt is None:
            salt = self._stored_salt(tenant_id)
        self._salts[tenant_id] = salt
        return salt

    def _stored_salt(self, tenant_id: str) -> bytes:
        query = select(secrets_t.c.salt).where(secrets_t.c.tenant_id == tenant_id)
        with self.engine.connect() as conn:
            row = conn.execute(query).first()
        if row is not None:
            return bytes(row[0])
        try:
            with self.engine.begin() as conn:
                conn.execute(
                    secrets_t.insert().values(tenant_id=tenant_id, salt=(fresh := generate_salt()))
                )
            return fresh
        except IntegrityError:
            # Another writer created the salt first; use theirs.
            with self.engine.connect() as conn:
                row = conn.execute(query).first()
            if row is None:
                raise
            return bytes(row[0])

    def hash_value(self, tenant_id: str, value: str | bytes) -> str:
        """Hash ``value`` with the tenant's salt."""
        return salted_hash(self.salt_for(tenant_id), value)

    # ----- items -------------------------------------------------------------

    def add_item(self, item: MemoryItem) -> None:
        """Persist one item and its subject tags."""
        with self.engine.begin() as conn:
            self._guard(conn, {(item.tenant_id, item.user_id)}, ())
            self._insert_item(conn, item)

    def _guard(
        self, conn: Connection, users: set[tuple[str, str]], source_ids: Sequence[str]
    ) -> None:
        """Refuse writes that would undermine a forget; runs inside the writing transaction."""
        owner = ACTIVE_FORGET.get()
        for tenant, user in users:
            q = select(forget_requests_t.c.request_id).where(
                forget_requests_t.c.tenant_id == tenant,
                forget_requests_t.c.user_id == user,
                forget_requests_t.c.status == "running",
            )
            if owner is not None:
                q = q.where(forget_requests_t.c.request_id != owner)
            if conn.execute(q).first() is not None:
                raise ForgetInProgress("a forget request is running for this user; resume or wait")
        ids = list(dict.fromkeys(source_ids))
        for chunk in _chunks(ids):
            hit = conn.execute(
                select(tombstones_t.c.item_id).where(tombstones_t.c.item_id.in_(chunk))
            ).first()
            if hit is not None:
                raise ForgottenInputError(f"item {hit[0]} was forgotten and cannot be a source")

    def _insert_item(self, conn: Connection, item: MemoryItem) -> None:
        conn.execute(
            items_t.insert().values(
                id=item.id,
                kind=item.kind.value,
                tenant_id=item.tenant_id,
                user_id=item.user_id,
                session_id=item.session_id,
                created_at=item.created_at,
                store=item.store,
                store_key=item.store_key,
                content_hash=item.content_hash,
                origin=item.origin.value,
                origin_ref=item.origin_ref,
                status=item.status.value,
            )
        )
        if item.subjects:
            conn.execute(
                subjects_t.insert(),
                [
                    {
                        "item_id": item.id,
                        "type": s.type.value,
                        "value_hash": s.value_hash,
                        "confidence": s.confidence,
                    }
                    for s in item.subjects
                ],
            )

    def get_items(self, item_ids: Iterable[str]) -> dict[str, MemoryItem]:
        """Load items by id; missing ids are omitted."""
        ids = list(dict.fromkeys(item_ids))
        out: dict[str, MemoryItem] = {}
        with self.engine.connect() as conn:
            for chunk in _chunks(ids):
                rows = conn.execute(select(items_t).where(items_t.c.id.in_(chunk))).mappings()
                for row in rows:
                    out[row["id"]] = MemoryItem(
                        id=row["id"],
                        kind=ItemKind(row["kind"]),
                        tenant_id=row["tenant_id"],
                        user_id=row["user_id"],
                        session_id=row["session_id"],
                        created_at=row["created_at"],
                        store=row["store"],
                        store_key=row["store_key"],
                        content_hash=row["content_hash"],
                        origin=Origin(row["origin"]),
                        origin_ref=row["origin_ref"],
                        status=ItemStatus(row["status"]),
                    )
            for chunk in _chunks(list(out)):
                rows = conn.execute(
                    select(subjects_t)
                    .where(subjects_t.c.item_id.in_(chunk))
                    .order_by(subjects_t.c.id)
                ).mappings()
                for row in rows:
                    out[row["item_id"]].subjects.append(
                        SubjectTag(
                            type=SubjectType(row["type"]),
                            value_hash=row["value_hash"],
                            confidence=row["confidence"],
                        )
                    )
        return out

    def get_item(self, item_id: str) -> MemoryItem | None:
        """Load one item, or ``None`` if unknown."""
        return self.get_items([item_id]).get(item_id)

    def find_items(
        self,
        tenant_id: str,
        user_id: str | None = None,
        *,
        kinds: Iterable[ItemKind] | None = None,
        session_id: str | None = None,
        origin: Origin | None = None,
        origin_ref: str | None = None,
        content_hash: str | None = None,
        include_tombstoned: bool = False,
    ) -> list[MemoryItem]:
        """Query items of a tenant, oldest first; tombstoned items are hidden by default."""
        q = select(items_t.c.id).where(items_t.c.tenant_id == tenant_id)
        if user_id is not None:
            q = q.where(items_t.c.user_id == user_id)
        if kinds is not None:
            q = q.where(items_t.c.kind.in_([k.value for k in kinds]))
        if session_id is not None:
            q = q.where(items_t.c.session_id == session_id)
        if origin is not None:
            q = q.where(items_t.c.origin == origin.value)
        if origin_ref is not None:
            q = q.where(items_t.c.origin_ref == origin_ref)
        if content_hash is not None:
            q = q.where(items_t.c.content_hash == content_hash)
        if not include_tombstoned:
            q = q.where(items_t.c.status != ItemStatus.TOMBSTONED.value)
        # ULIDs are monotonic within a process, so id order is creation order.
        q = q.order_by(items_t.c.created_at, items_t.c.id)
        with self.engine.connect() as conn:
            ids = [r[0] for r in conn.execute(q)]
        found = self.get_items(ids)
        return [found[i] for i in ids]

    def add_subjects(self, item_id: str, subjects: Iterable[SubjectTag]) -> None:
        """Attach more subject tags to an item, skipping ones it already has."""
        with self.engine.begin() as conn:
            have = {
                (r[0], r[1])
                for r in conn.execute(
                    select(subjects_t.c.type, subjects_t.c.value_hash).where(
                        subjects_t.c.item_id == item_id
                    )
                )
            }
            rows = []
            for tag in subjects:
                key = (tag.type.value, tag.value_hash)
                if key not in have:
                    have.add(key)
                    rows.append(
                        {
                            "item_id": item_id,
                            "type": tag.type.value,
                            "value_hash": tag.value_hash,
                            "confidence": tag.confidence,
                        }
                    )
            if rows:
                conn.execute(subjects_t.insert(), rows)

    def inputs_consumed(self, operator: Operator, item_ids: Iterable[str]) -> set[str]:
        """Return which of ``item_ids`` are an input of some derivation using ``operator``."""
        ids = list(dict.fromkeys(item_ids))
        out: set[str] = set()
        with self.engine.connect() as conn:
            for chunk in _chunks(ids):
                q = (
                    select(inputs_t.c.item_id)
                    .join(derivations_t, derivations_t.c.id == inputs_t.c.derivation_id)
                    .where(
                        derivations_t.c.operator == operator.value, inputs_t.c.item_id.in_(chunk)
                    )
                )
                out.update(r[0] for r in conn.execute(q))
        return out

    def item_for_key(self, store: str, store_key: str) -> str | None:
        """Return the id of the item stored at ``store_key``, if the graph knows it."""
        with self.engine.connect() as conn:
            row = conn.execute(
                select(items_t.c.id)
                .where(items_t.c.store == store, items_t.c.store_key == store_key)
                .limit(1)
            ).first()
        return None if row is None else str(row[0])

    def mark(self, item_id: str, mark: str) -> None:
        """Record a durable per-item flag (idempotent)."""
        with self.engine.begin() as conn:
            if (
                conn.execute(
                    select(item_marks_t.c.item_id).where(
                        item_marks_t.c.item_id == item_id, item_marks_t.c.mark == mark
                    )
                ).first()
                is None
            ):
                conn.execute(item_marks_t.insert().values(item_id=item_id, mark=mark))

    def marked(self, mark: str, item_ids: Iterable[str]) -> set[str]:
        """Return which of ``item_ids`` carry ``mark``."""
        ids = list(dict.fromkeys(item_ids))
        out: set[str] = set()
        with self.engine.connect() as conn:
            for chunk in _chunks(ids):
                out.update(
                    r[0]
                    for r in conn.execute(
                        select(item_marks_t.c.item_id).where(
                            item_marks_t.c.mark == mark, item_marks_t.c.item_id.in_(chunk)
                        )
                    )
                )
        return out

    def set_item_content(self, item_id: str, content_hash: str, status: ItemStatus) -> None:
        """Update an item whose stored text was rewritten in place."""
        with self.engine.begin() as conn:
            conn.execute(
                items_t.update()
                .where(items_t.c.id == item_id)
                .values(content_hash=content_hash, status=status.value)
            )

    def replace_subjects(self, item_id: str, subjects: Iterable[SubjectTag]) -> None:
        """Replace all subject tags of an item."""
        with self.engine.begin() as conn:
            conn.execute(subjects_t.delete().where(subjects_t.c.item_id == item_id))
            rows = [
                {
                    "item_id": item_id,
                    "type": t.type.value,
                    "value_hash": t.value_hash,
                    "confidence": t.confidence,
                }
                for t in subjects
            ]
            if rows:
                conn.execute(subjects_t.insert(), rows)

    def find_by_subject(
        self, tenant_id: str, user_id: str, type: SubjectType, value_hash: str
    ) -> list[str]:
        """Ids of the user's live items carrying a subject tag, oldest first."""
        q = (
            select(items_t.c.id)
            .join(subjects_t, subjects_t.c.item_id == items_t.c.id)
            .where(
                items_t.c.tenant_id == tenant_id,
                items_t.c.user_id == user_id,
                items_t.c.status != ItemStatus.TOMBSTONED.value,
                subjects_t.c.type == type.value,
                subjects_t.c.value_hash == value_hash,
            )
            .order_by(items_t.c.created_at, items_t.c.id)
            .distinct()
        )
        with self.engine.connect() as conn:
            return [r[0] for r in conn.execute(q)]

    def set_status(self, item_ids: Iterable[str], status: ItemStatus) -> None:
        """Set the lifecycle status of items (idempotent)."""
        ids = list(item_ids)
        with self.engine.begin() as conn:
            for chunk in _chunks(ids):
                conn.execute(
                    items_t.update().where(items_t.c.id.in_(chunk)).values(status=status.value)
                )

    # ----- tombstones and audit ----------------------------------------------

    def tombstone(self, item_ids: Iterable[str], request_id: str) -> None:
        """Mark items tombstoned so reads stop returning them; safe to repeat."""
        ids = list(dict.fromkeys(item_ids))
        now = utcnow()
        with self.engine.begin() as conn:
            for chunk in _chunks(ids):
                existing = {
                    r[0]
                    for r in conn.execute(
                        select(tombstones_t.c.item_id).where(tombstones_t.c.item_id.in_(chunk))
                    )
                }
                fresh = [i for i in chunk if i not in existing]
                if fresh:
                    conn.execute(
                        tombstones_t.insert(),
                        [
                            {"item_id": i, "request_id": request_id, "created_at": now}
                            for i in fresh
                        ],
                    )
                conn.execute(
                    items_t.update()
                    .where(items_t.c.id.in_(chunk))
                    .values(status=ItemStatus.TOMBSTONED.value)
                )

    def tombstoned_by(self, item_ids: Iterable[str]) -> dict[str, str]:
        """Map each tombstoned id to the request that first tombstoned it."""
        ids = list(dict.fromkeys(item_ids))
        out: dict[str, str] = {}
        with self.engine.connect() as conn:
            for chunk in _chunks(ids):
                rows = conn.execute(
                    select(tombstones_t.c.item_id, tombstones_t.c.request_id).where(
                        tombstones_t.c.item_id.in_(chunk)
                    )
                )
                out.update({r[0]: r[1] for r in rows})
        return out

    def is_tombstoned(self, item_id: str) -> bool:
        """Return whether the item has a tombstone."""
        with self.engine.connect() as conn:
            return (
                conn.execute(
                    select(tombstones_t.c.item_id).where(tombstones_t.c.item_id == item_id)
                ).first()
                is not None
            )

    def append_audit(self, request_id: str, payload: Mapping[str, Any]) -> str:
        """Append an audit record. The payload must hold ids, counts and hashes only."""
        audit_id = new_ulid()
        with self.engine.begin() as conn:
            conn.execute(
                audit_t.insert().values(
                    id=audit_id, request_id=request_id, created_at=utcnow(), payload=dict(payload)
                )
            )
        return audit_id

    def audit_records(self, request_id: str) -> list[dict[str, Any]]:
        """Return audit payloads for a request, oldest first."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(audit_t.c.payload)
                .where(audit_t.c.request_id == request_id)
                .order_by(audit_t.c.id)
            )
            return [dict(r[0]) for r in rows]

    # ----- derivations -------------------------------------------------------

    def derive(
        self,
        operator: Operator | str,
        *,
        inputs: Iterable[MemoryItem | str] = (),
        context: Iterable[MemoryItem | str] = (),
        model_id: str | None = None,
        params: Mapping[str, Any] | None = None,
        operator_version: str = "1",
        transient: bool = False,
    ) -> DerivationBuilder:
        """Start recording a derivation; use as ``with graph.derive(...) as d``.

        A ``transient`` derivation still routes model calls through ``d.complete``
        (so the prompt rule holds) but writes nothing: for calls whose result is not
        stored, such as a dry-run classifier.
        """
        from forgetsafe.lineage.capture import DerivationBuilder

        return DerivationBuilder(
            self,
            Operator(operator),
            inputs=inputs,
            context=context,
            model_id=model_id,
            params=params or {},
            operator_version=operator_version,
            transient=transient,
        )

    def _insert_derivation(self, conn: Connection, d: Derivation) -> None:
        conn.execute(
            derivations_t.insert().values(
                id=d.id,
                operator=d.operator.value,
                operator_version=d.operator_version,
                model_id=d.model_id,
                params_hash=d.params_hash,
                params=d.params,
                created_at=d.created_at,
            )
        )
        for table, ids in (
            (inputs_t, d.input_item_ids),
            (context_t, d.context_item_ids),
        ):
            if ids:
                conn.execute(table.insert(), [{"derivation_id": d.id, "item_id": i} for i in ids])
        conn.execute(
            outputs_t.insert(),
            [{"derivation_id": d.id, "item_id": i} for i in d.output_item_ids],
        )

    def get_derivation(self, derivation_id: str) -> Derivation | None:
        """Load a derivation with all of its edges."""
        with self.engine.connect() as conn:
            row = (
                conn.execute(select(derivations_t).where(derivations_t.c.id == derivation_id))
                .mappings()
                .first()
            )
            if row is None:
                return None

            def ids(table: Table) -> list[str]:
                rows = conn.execute(
                    select(table.c.item_id)
                    .where(table.c.derivation_id == derivation_id)
                    .order_by(table.c.item_id)
                )
                return [r[0] for r in rows]

            return Derivation(
                id=row["id"],
                output_item_ids=ids(outputs_t),
                input_item_ids=ids(inputs_t),
                context_item_ids=ids(context_t),
                operator=Operator(row["operator"]),
                operator_version=row["operator_version"],
                model_id=row["model_id"],
                params_hash=row["params_hash"],
                params=row["params"],
                created_at=row["created_at"],
            )

    def derivation_for_output(self, item_id: str) -> Derivation | None:
        """Return the derivation that produced an item, if any."""
        with self.engine.connect() as conn:
            row = conn.execute(
                select(outputs_t.c.derivation_id).where(outputs_t.c.item_id == item_id)
            ).first()
        return None if row is None else self.get_derivation(row[0])

    # ----- closure -----------------------------------------------------------

    def _closure(self, seeds: Iterable[str], *, forward: bool, include_context: bool) -> set[str]:
        seed_list = list(dict.fromkeys(seeds))
        if not seed_list:
            return set()
        link_parts = [select(inputs_t.c.item_id, inputs_t.c.derivation_id)]
        if include_context:
            link_parts.append(select(context_t.c.item_id, context_t.c.derivation_id))
        links = union_all(*link_parts).cte("links")
        if forward:
            # input/context item -> derivation -> output item
            edges = (
                select(links.c.item_id.label("src"), outputs_t.c.item_id.label("dst"))
                .join(outputs_t, outputs_t.c.derivation_id == links.c.derivation_id)
                .cte("edges")
            )
        else:
            # output item -> derivation -> input/context item
            edges = (
                select(outputs_t.c.item_id.label("src"), links.c.item_id.label("dst"))
                .join(links, links.c.derivation_id == outputs_t.c.derivation_id)
                .cte("edges")
            )
        result: set[str] = set()
        with self.engine.connect() as conn:
            for chunk in _chunks(seed_list):
                reach = (select(edges.c.dst.label("item_id")).where(edges.c.src.in_(chunk))).cte(
                    "reach", recursive=True
                )
                # UNION (not ALL) so diamonds and shared ancestors terminate and dedupe.
                reach = reach.union(select(edges.c.dst).where(edges.c.src == reach.c.item_id))
                result.update(r[0] for r in conn.execute(select(reach.c.item_id)))
        return result

    def descendants(self, item_ids: Iterable[str], include_context: bool = True) -> set[str]:
        """Everything reachable from ``item_ids`` through derivations.

        Context edges are followed by default because an item that was in a
        prompt may have leaked into the output. Seeds appear in the result only
        if they are themselves reachable from another seed.
        """
        return self._closure(item_ids, forward=True, include_context=include_context)

    def ancestors(self, item_ids: Iterable[str], include_context: bool = True) -> set[str]:
        """Everything the given items were derived from (inputs and context)."""
        return self._closure(item_ids, forward=False, include_context=include_context)

    # ----- classification ----------------------------------------------------

    def classify_descendants(self, forget_set: Iterable[str]) -> ClassificationResult:
        """Classify every descendant of ``forget_set``.

        * FULLY_TAINTED: no clean input remains, so nothing legitimate can be
          rederived (context is irrelevant to this decision).
        * MIXED: at least one contaminated input and at least one clean input.
        * CONTEXT_ONLY: no contaminated input; forgotten material was only in
          the context window.

        Contamination propagates: an output derived from a MIXED item is itself
        affected until that item is rederived, so it is classified too.
        """
        seeds = frozenset(forget_set)
        desc = sorted(self.descendants(seeds) - seeds)
        if not desc:
            return ClassificationResult(seeds, {}, ())

        producer: dict[str, str] = {}
        ins: dict[str, set[str]] = {}
        ctx: dict[str, set[str]] = {}
        with self.engine.connect() as conn:
            for chunk in _chunks(desc):
                for item_id, did in conn.execute(
                    select(outputs_t.c.item_id, outputs_t.c.derivation_id).where(
                        outputs_t.c.item_id.in_(chunk)
                    )
                ):
                    producer[item_id] = did
            dids = sorted(set(producer.values()))
            for chunk in _chunks(dids):
                for table, target in ((inputs_t, ins), (context_t, ctx)):
                    for did, item_id in conn.execute(
                        select(table.c.derivation_id, table.c.item_id).where(
                            table.c.derivation_id.in_(chunk)
                        )
                    ):
                        target.setdefault(did, set()).add(item_id)

        desc_set = set(desc)
        deps = {
            i: (ins.get(producer[i], set()) | ctx.get(producer[i], set())) & desc_set for i in desc
        }
        order = self._toposort(deps)

        tainted: set[str] = set(seeds)  # forget set plus FULLY_TAINTED items
        recoverable: set[str] = set()  # MIXED / CONTEXT_ONLY: fixed by rederivation
        classified: dict[str, ClassifiedItem] = {}
        for item_id in order:
            did = producer[item_id]
            i_set, c_set = ins.get(did, set()), ctx.get(did, set())
            bad = tainted | recoverable
            bad_in, bad_ctx = i_set & bad, c_set & bad
            if i_set and i_set <= tainted:
                cls = DescendantClass.FULLY_TAINTED
                tainted.add(item_id)
            elif bad_in:
                cls = DescendantClass.MIXED
                recoverable.add(item_id)
            elif bad_ctx:
                cls = DescendantClass.CONTEXT_ONLY
                recoverable.add(item_id)
            else:
                # Reached only through a context edge to an item that turned out
                # unaffected; nothing to do for it.
                continue
            classified[item_id] = ClassifiedItem(
                item_id=item_id,
                classification=cls,
                derivation_id=did,
                contaminated_inputs=tuple(sorted(bad_in)),
                contaminated_context=tuple(sorted(bad_ctx - bad_in)),
                clean_inputs=tuple(sorted(i_set - bad)),
            )
        return ClassificationResult(seeds, classified, tuple(i for i in order if i in classified))

    @staticmethod
    def _toposort(deps: Mapping[str, set[str]]) -> list[str]:
        remaining = {n: len(d) for n, d in deps.items()}
        users: dict[str, list[str]] = {}
        for node, ds in deps.items():
            for dep in ds:
                users.setdefault(dep, []).append(node)
        ready = deque(sorted(n for n, c in remaining.items() if c == 0))
        order: list[str] = []
        while ready:
            node = ready.popleft()
            order.append(node)
            for user in sorted(users.get(node, ())):
                remaining[user] -= 1
                if remaining[user] == 0:
                    ready.append(user)
        if len(order) != len(deps):
            raise LineageError("cycle detected in lineage graph")
        return order
