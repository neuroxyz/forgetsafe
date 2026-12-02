"""Registry of backups that may still hold forgotten data.

A backup holds a request's data only if it was taken before the request finished and
has neither expired nor been retired. Once a store has registered backups, the registry
replaces the generic "backups exist" flag for that store.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import insert, select, update

from forgetsafe.lineage.graph import LineageGraph, backups_t
from forgetsafe.lineage.model import new_ulid, utcnow


@dataclass(frozen=True)
class Backup:
    """One backup or snapshot of a store. ``expires_at`` of ``None`` means it never expires."""

    backup_id: str
    tenant_id: str
    store: str
    label: str
    taken_at: datetime
    expires_at: datetime | None
    retired_at: datetime | None

    def holds(self, since: datetime, now: datetime) -> bool:
        """Whether this backup can still contain data deleted at ``since``."""
        if self.retired_at is not None or self.taken_at >= since:
            return False
        return self.expires_at is None or self.expires_at > now


def _backup(row: object) -> Backup:
    m = row._mapping  # type: ignore[attr-defined]
    return Backup(**{k: m[k] for k in Backup.__dataclass_fields__})


def register_backup(
    graph: LineageGraph,
    tenant_id: str,
    store: str,
    label: str,
    *,
    taken_at: datetime | None = None,
    expires_at: datetime | None = None,
) -> Backup:
    """Record a backup of ``store``. Pass ``expires_at`` when a retention policy deletes it."""
    taken = taken_at or utcnow()
    if expires_at is not None and expires_at <= taken:
        raise ValueError("a backup must expire after it was taken")
    backup_id = new_ulid()
    with graph.engine.begin() as conn:
        conn.execute(
            insert(backups_t).values(
                backup_id=backup_id,
                tenant_id=tenant_id,
                store=store,
                label=label,
                taken_at=taken,
                expires_at=expires_at,
                retired_at=None,
            )
        )
    return Backup(backup_id, tenant_id, store, label, taken, expires_at, None)


def list_backups(
    graph: LineageGraph, tenant_id: str, store: str | None = None, *, active_only: bool = False
) -> list[Backup]:
    """List a tenant's backups, oldest first."""
    q = select(backups_t).where(backups_t.c.tenant_id == tenant_id)
    if store is not None:
        q = q.where(backups_t.c.store == store)
    with graph.engine.connect() as conn:
        found = [_backup(r) for r in conn.execute(q.order_by(backups_t.c.backup_id))]
    if not active_only:
        return found
    now = utcnow()
    return [
        b for b in found if b.retired_at is None and (b.expires_at is None or b.expires_at > now)
    ]


def retire_backup(graph: LineageGraph, tenant_id: str, backup_id: str) -> bool:
    """Mark a backup as destroyed. Returns whether a live backup was found."""
    with graph.engine.begin() as conn:
        res = conn.execute(
            update(backups_t)
            .where(
                backups_t.c.backup_id == backup_id,
                backups_t.c.tenant_id == tenant_id,
                backups_t.c.retired_at.is_(None),
            )
            .values(retired_at=utcnow())
        )
    return bool(res.rowcount)


def backup_reasons(
    graph: LineageGraph, tenant_id: str, store: str, since: datetime, declared: bool
) -> list[str]:
    """Why a store's backups still block a clean verdict for data deleted at ``since``."""
    registered = list_backups(graph, tenant_id, store)
    if not registered:
        return [f"{store}: backups are not touched"] if declared else []
    now = utcnow()
    out = []
    for b in registered:
        if b.holds(since, now):
            when = f"until {b.expires_at.date().isoformat()}" if b.expires_at else "with no expiry"
            out.append(f"{store}: backup '{b.label}' still holds the data {when}")
    return out
