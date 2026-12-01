import pytest
from pydantic import ValidationError

from forgetsafe.lineage.hashing import env_salt, generate_salt, hash_params, salted_hash
from forgetsafe.lineage.model import (
    ULID_RE,
    Derivation,
    ItemKind,
    MemoryItem,
    Operator,
    SubjectTag,
    SubjectType,
    new_ulid,
)

H = "a" * 64


def _item(**kw: object) -> MemoryItem:
    base: dict[str, object] = dict(
        kind=ItemKind.RAW_TURN, tenant_id="t", user_id="u", store="s", store_key="k", content_hash=H
    )
    base.update(kw)
    return MemoryItem.model_validate(base)


def test_ulid_format_and_ordering() -> None:
    a, b = new_ulid(1000), new_ulid(2000)
    assert ULID_RE.match(a) and len(a) == 26
    assert a < b


def test_item_defaults() -> None:
    item = _item()
    assert ULID_RE.match(item.id)
    assert item.created_at.tzinfo is not None
    assert item.status.value == "live" and item.origin.value == "user"


def test_item_rejects_bad_hash_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        _item(content_hash="nothex")
    with pytest.raises(ValidationError):
        _item(bogus=1)


def test_subject_display_not_in_repr() -> None:
    tag = SubjectTag(type=SubjectType.PERSON, value_hash=H, display="someone")
    assert "someone" not in repr(tag)
    with pytest.raises(ValidationError):
        SubjectTag(type=SubjectType.TOPIC, value_hash=H, confidence=1.5)


def test_derivation_validation() -> None:
    a, b = new_ulid(), new_ulid()
    d = Derivation(
        output_item_ids=[b], input_item_ids=[a], operator=Operator.SUMMARIZE, params_hash=H
    )
    assert d.context_item_ids == []
    bads: tuple[dict[str, list[str]], ...] = (
        dict(output_item_ids=[]),
        dict(output_item_ids=[b], input_item_ids=[b]),
        dict(output_item_ids=[b], context_item_ids=[b]),
        dict(output_item_ids=[b], input_item_ids=[a, a]),
    )
    for bad in bads:
        with pytest.raises(ValidationError):
            Derivation.model_validate({"operator": "custom", "params_hash": H, **bad})


def test_salted_hash_differs_by_salt_and_is_stable() -> None:
    s1, s2 = generate_salt(), generate_salt()
    assert salted_hash(s1, "x") == salted_hash(s1, b"x")
    assert salted_hash(s1, "x") != salted_hash(s2, "x")
    assert len(salted_hash(s1, "x")) == 64


def test_hash_params_canonical() -> None:
    assert hash_params({"a": 1, "b": 2}) == hash_params({"b": 2, "a": 1})


def test_env_salt_resolution() -> None:
    assert env_salt("t1", {}) is None
    assert env_salt("t1", {"FORGETSAFE_SALT_t1": "abc"}) == b"abc"
    m1 = env_salt("t1", {"FORGETSAFE_MASTER_SALT": "m"})
    m2 = env_salt("t2", {"FORGETSAFE_MASTER_SALT": "m"})
    assert m1 and m2 and m1 != m2
    # ids outside [A-Za-z0-9_] never read a per-tenant variable
    assert env_salt("a-b", {"FORGETSAFE_SALT_a-b": "x"}) is None


def test_ulids_are_strictly_increasing_within_a_millisecond() -> None:
    ids = [new_ulid() for _ in range(5000)]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
