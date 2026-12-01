"""pgvector (PostgreSQL) vector store.

How deletion works in PostgreSQL (16, checked by grepping the data directory):

* ``DELETE`` only marks the row dead; the text is still in the heap file (and the
  vector in the HNSW index) until it is vacuumed.
* ``VACUUM FULL`` rewrites the table and ``REINDEX`` the index, after which the
  relation files no longer contain the row.
* The write-ahead log still holds the original insert until the segment is
  recycled or archived. SQL cannot confirm that, so it is reported as residual
  risk, and replicas or archived WAL are covered by ``has_backups``.

Deletes therefore report ``physically_removed=False``; :meth:`PgVectorStore.compact`
runs ``VACUUM FULL``, ``REINDEX`` and a ``CHECKPOINT`` (best effort, needs privileges).
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from forgetsafe.stores.base import DeleteResult, SearchHit, StoreCapabilities, Vector, unit

try:
    import psycopg
    from pgvector.psycopg import register_vector
    from psycopg import sql
except ImportError as exc:  # pragma: no cover
    raise ImportError("install forgetsafe[pgvector] to use PgVectorStore") from exc

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


class PgVectorStore:
    """Cosine search in a PostgreSQL table with an HNSW index."""

    name = "pgvector"

    def __init__(
        self, dsn: str, dim: int, *, table: str = "forgetsafe_vectors", has_backups: bool = False
    ) -> None:
        """Connect to ``dsn`` (``postgresql://...``) and create the table if needed."""
        if not _IDENT.match(table):
            raise ValueError("invalid table name")
        # Accept SQLAlchemy-style URLs too.
        self._dsn = dsn.replace("postgresql+psycopg://", "postgresql://")
        self._dim = dim
        self._table = sql.Identifier(table)
        self._table_name = table
        self._has_backups = has_backups
        self._pending: set[str] = set()
        self._lock = threading.Lock()
        self._conn: Any = psycopg.connect(self._dsn, autocommit=True)  # VACUUM needs autocommit
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._conn.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {t} (key text PRIMARY KEY, txt text, emb vector({d}))"
            ).format(t=self._table, d=sql.Literal(dim))
        )
        self._conn.execute(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {i} ON {t} USING hnsw (emb vector_cosine_ops)"
            ).format(i=sql.Identifier(table + "_emb_idx"), t=self._table)
        )

    def close(self) -> None:
        """Close the connection."""
        self._conn.close()

    def _q(self, query: sql.Composable, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            cur = self._conn.execute(query, params)
            return list(cur.fetchall()) if cur.description else []

    @property
    def capabilities(self) -> StoreCapabilities:
        """Soft delete until VACUUM FULL."""
        return StoreCapabilities(False, True, self._has_backups)

    def put(self, key: str, vector: Vector, text: str | None = None) -> None:
        """Insert or replace ``key`` (an overwrite leaves the old row dead until compact)."""
        if self.exists(key):
            self._pending.add(key)
        self._q(
            sql.SQL(
                "INSERT INTO {t} (key, txt, emb) VALUES (%s, %s, %s) "
                "ON CONFLICT (key) DO UPDATE SET txt = EXCLUDED.txt, emb = EXCLUDED.emb"
            ).format(t=self._table),
            (key, text, unit(vector)),
        )

    def get(self, key: str) -> NDArray[np.float32] | None:
        """Return the stored vector."""
        rows = self._q(sql.SQL("SELECT emb FROM {t} WHERE key = %s").format(t=self._table), (key,))
        if not rows:
            return None
        value = rows[0][0]
        # Depending on the pgvector release the driver yields a Vector or an ndarray.
        return np.asarray(
            value.to_numpy() if hasattr(value, "to_numpy") else value, dtype=np.float32
        )

    def exists(self, key: str) -> bool:
        """Return whether ``key`` is live."""
        return bool(
            self._q(sql.SQL("SELECT 1 FROM {t} WHERE key = %s").format(t=self._table), (key,))
        )

    def delete(self, key: str) -> DeleteResult:
        """Delete the row; the heap and index keep it until :meth:`compact`."""
        self._q(sql.SQL("DELETE FROM {t} WHERE key = %s").format(t=self._table), (key,))
        self._pending.add(key)
        return DeleteResult(False, "row marked dead; bytes remain until VACUUM FULL (compact())")

    def search(self, vector: Vector, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` nearest live keys."""
        if k <= 0:
            return []
        q = unit(vector)
        rows = self._q(
            sql.SQL("SELECT key, 1 - (emb <=> %s) FROM {t} ORDER BY emb <=> %s LIMIT %s").format(
                t=self._table
            ),
            (q, q, k),
        )
        return [SearchHit(str(r[0]), float(r[1])) for r in rows]

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys whose text satisfies ``predicate``."""
        rows = self._q(
            sql.SQL("SELECT key, txt FROM {t} WHERE txt IS NOT NULL").format(t=self._table)
        )
        for key, text in rows:
            if predicate(text):
                yield str(key)

    def pending_physical_delete(self) -> frozenset[str]:
        """Keys deleted in this process that compaction has not yet finalized."""
        return frozenset(self._pending)

    def compact(self) -> int:
        """Rewrite the table and index so deleted rows leave the relation files."""
        self._q(sql.SQL("VACUUM FULL {t}").format(t=self._table))
        self._q(sql.SQL("REINDEX TABLE {t}").format(t=self._table))
        try:
            self._q(sql.SQL("CHECKPOINT"))
        except psycopg.errors.InsufficientPrivilege:
            pass  # flushing is an optimisation; residual_risk() already mentions the WAL
        finalized = len(self._pending)
        self._pending.clear()
        return finalized

    def residual_risk(self) -> str:
        """The WAL keeps the original insert until its segment is recycled."""
        return "PostgreSQL WAL may retain deleted rows until segments are recycled or archived"
