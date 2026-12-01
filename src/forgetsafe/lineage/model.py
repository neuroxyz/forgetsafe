"""Lineage data model: items, subject tags and derivations."""

from __future__ import annotations

import os
import re
import threading
import time
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
ULID_RE = re.compile(r"^[0-7][0-9A-HJKMNP-TV-Z]{25}$")

Ulid = Annotated[str, StringConstraints(pattern=ULID_RE.pattern)]
HexDigest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


_ulid_lock = threading.Lock()
_last_ts = -1
_last_rand = 0


def new_ulid(timestamp_ms: int | None = None) -> str:
    """Generate a ULID: 48-bit millisecond timestamp plus 80 random bits.

    Ids generated in the same millisecond in this process are strictly
    increasing, so sorting by id preserves creation order (audit relies on it).
    """
    global _last_ts, _last_rand
    if timestamp_ms is not None:
        ts, rand = timestamp_ms, int.from_bytes(os.urandom(10), "big")
    else:
        with _ulid_lock:
            ts = int(time.time() * 1000)
            if ts <= _last_ts:
                ts, rand = _last_ts, (_last_rand + 1) % (1 << 80)
            else:
                rand = int.from_bytes(os.urandom(10), "big")
            _last_ts, _last_rand = ts, rand
    value = (ts << 80) | rand
    chars = []
    for _ in range(26):
        chars.append(_CROCKFORD[value & 31])
        value >>= 5
    return "".join(reversed(chars))


def utcnow() -> datetime:
    """Return the current time as an aware UTC datetime."""
    return datetime.now(timezone.utc)


class ItemKind(str, Enum):
    """What a memory item is."""

    RAW_TURN = "raw_turn"
    TOOL_OUTPUT = "tool_output"
    DOCUMENT = "document"
    FACT = "fact"
    SUMMARY = "summary"
    PROFILE = "profile"
    EMBEDDING = "embedding"
    INDEX_ENTRY = "index_entry"
    CACHE_ENTRY = "cache_entry"
    EXPORT = "export"


class Origin(str, Enum):
    """Who or what produced the content of an item."""

    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    IMPORT = "import"


class ItemStatus(str, Enum):
    """Lifecycle state of an item."""

    LIVE = "live"
    TOMBSTONED = "tombstoned"
    REDERIVED = "rederived"
    PENDING_EXTERNAL = "pending_external"


class SubjectType(str, Enum):
    """Category of a subject tag."""

    PERSON = "person"
    ENTITY = "entity"
    TOPIC = "topic"
    PII_TYPE = "pii_type"
    CUSTOM = "custom"


class Operator(str, Enum):
    """The operation that produced a derivation's outputs."""

    EXTRACT_FACTS = "extract_facts"
    SUMMARIZE = "summarize"
    UPDATE_PROFILE = "update_profile"
    EMBED = "embed"
    INDEX = "index"
    CACHE = "cache"
    CUSTOM = "custom"


class SubjectTag(BaseModel):
    """A salted reference to something an item is about."""

    model_config = ConfigDict(extra="forbid")

    type: SubjectType
    value_hash: HexDigest
    # Never persisted by the graph: kept only so callers can show it in-process.
    display: str | None = Field(default=None, repr=False)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class MemoryItem(BaseModel):
    """One unit of stored memory, described without its content."""

    model_config = ConfigDict(extra="forbid")

    id: Ulid = Field(default_factory=new_ulid)
    kind: ItemKind
    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    session_id: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    store: str = Field(min_length=1)
    store_key: str = Field(min_length=1)
    content_hash: HexDigest
    subjects: list[SubjectTag] = Field(default_factory=list)
    origin: Origin = Origin.USER
    origin_ref: str | None = None
    status: ItemStatus = ItemStatus.LIVE


class Derivation(BaseModel):
    """How a set of output items was produced.

    ``input_item_ids`` are the intended sources; ``context_item_ids`` are every
    item that was visible to the operator (for example in a prompt) even if it
    was not meant as a source. Deletion follows both kinds of edge.
    """

    model_config = ConfigDict(extra="forbid")

    id: Ulid = Field(default_factory=new_ulid)
    output_item_ids: list[Ulid]
    input_item_ids: list[Ulid] = Field(default_factory=list)
    context_item_ids: list[Ulid] = Field(default_factory=list)
    operator: Operator
    operator_version: str = "1"
    model_id: str | None = None
    params_hash: HexDigest
    # Configuration needed to rerun the operator; must never hold user content.
    params: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def _check_edges(self) -> Derivation:
        for name in ("output_item_ids", "input_item_ids", "context_item_ids"):
            ids = getattr(self, name)
            if len(set(ids)) != len(ids):
                raise ValueError(f"{name} contains duplicates")
        if not self.output_item_ids:
            raise ValueError("a derivation needs at least one output")
        overlap = set(self.output_item_ids) & (
            set(self.input_item_ids) | set(self.context_item_ids)
        )
        if overlap:
            # An output feeding itself would make the lineage cyclic.
            raise ValueError("an output cannot also be an input or context item")
        return self
