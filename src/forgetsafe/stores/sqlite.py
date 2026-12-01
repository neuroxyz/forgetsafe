"""SQLite text store for raw turns, facts, summaries and profiles."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from sqlalchemy import Column, Engine, MetaData, String, Table, Text, create_engine, event, select
from sqlalchemy.pool import StaticPool

from forgetsafe.stores.base import DeleteResult, StoreCapabilities


def _pragmas(dbapi_conn: Any, _record: Any) -> None:
    cur = dbapi_conn.cursor()
    # Overwrite freed pages with zeros, otherwise DELETE leaves content in the file.
    cur.execute("PRAGMA secure_delete=ON")
    cur.close()


class SqliteTextStore:
    """Text blobs in a SQLite file (or memory).

    Deletion uses ``secure_delete`` so freed pages are zeroed and the delete is
    reported as physical. Copies outside the database file (filesystem snapshots,
    backups) are out of this store's reach; pass ``has_backups=True`` when they exist
    so the certificate says so.
    """

    name = "sqlite"

    def __init__(self, url: str = "sqlite://", *, has_backups: bool = False) -> None:
        """Open or create the store at ``url``."""
        kwargs: dict[str, Any] = {"connect_args": {"check_same_thread": False}}
        if url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool
        self._engine: Engine = create_engine(url, **kwargs)
        event.listen(self._engine, "connect", _pragmas)
        meta = MetaData()
        self._t = Table(
            "text_items",
            meta,
            Column("key", String(512), primary_key=True),
            Column("text", Text, nullable=False),
        )
        meta.create_all(self._engine)
        self._has_backups = has_backups

    @property
    def capabilities(self) -> StoreCapabilities:
        """Hard delete, no compaction; backups only if declared."""
        return StoreCapabilities(
            supports_hard_delete=True, requires_compaction=False, has_backups=self._has_backups
        )

    def put(self, key: str, text: str) -> None:
        """Insert or replace ``key``."""
        with self._engine.begin() as conn:
            conn.execute(self._t.delete().where(self._t.c.key == key))
            conn.execute(self._t.insert().values(key=key, text=text))

    def get(self, key: str) -> str | None:
        """Return the text for ``key`` or ``None``."""
        with self._engine.connect() as conn:
            row = conn.execute(select(self._t.c.text).where(self._t.c.key == key)).first()
        return None if row is None else str(row[0])

    def exists(self, key: str) -> bool:
        """Return whether ``key`` is stored."""
        with self._engine.connect() as conn:
            return (
                conn.execute(select(self._t.c.key).where(self._t.c.key == key)).first() is not None
            )

    def delete(self, key: str) -> DeleteResult:
        """Delete ``key`` and zero its pages."""
        with self._engine.begin() as conn:
            conn.execute(self._t.delete().where(self._t.c.key == key))
        note = "secure_delete overwrote freed pages"
        if self._has_backups:
            note += "; backups are not touched"
        return DeleteResult(physically_removed=True, note=note)

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys whose text satisfies ``predicate``."""
        with self._engine.connect() as conn:
            for key, text in conn.execute(select(self._t.c.key, self._t.c.text)):
                if predicate(text):
                    yield str(key)

    def pending_physical_delete(self) -> frozenset[str]:
        """Always empty: deletes are immediate."""
        return frozenset()

    def residual_risk(self) -> str:
        """No known residue inside the store."""
        return ""
