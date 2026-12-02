# Scopes

A `ForgetRequest` names what to forget through its `scope`. Requests are **dry runs by default**.
`reason` is a closed set (`user_request`, `consent_withdrawn`, `account_deletion`,
`legal_erasure`, `poisoned_content`, `correction`, `other`) so that free text can never reach an
audit record.

```python
from forgetsafe import ForgetRequest, forget
from forgetsafe.forget.resolve import ItemScope

request = ForgetRequest(
    tenant_id="acme",
    user_id="u1",
    scope=ItemScope(ids=[turn_id]),
    reason="consent_withdrawn",
    requested_by="support-agent",
    dry_run=False,
)
result = forget(memory, request)
print(result.status, result.certificate.status)
```

Every scope is restricted to the requesting user's items in the requesting tenant. Ids that
belong to anyone else are ignored and counted as `unmatched`.

| Scope | Selects | Example |
|---|---|---|
| `ItemScope(ids)` | specific items | `ItemScope(ids=[turn.id])` |
| `FactScope(ids)` | facts to forget, cutting only the stating sentence out of the message | `FactScope(ids=[fact.id])` |
| `SessionScope(session_ids)` | everything said in those sessions | `SessionScope(session_ids=["s1"])` |
| `TimeScope(start, end)` | everything created in `[start, end)` | last week's conversations |
| `SubjectScope(type, value)` | everything tagged with a subject | `SubjectScope(type="person", value="my ex")`, `SubjectScope(type="pii_type", value="health")` |
| `OriginScope(origin, origin_ref)` | everything from one origin | a poisoned page: `OriginScope(origin="import", origin_ref="https://evil.example")` |
| `UserScope()` | account deletion: everything held for the user | |
| `NaturalLanguageScope(text)` | a free-text request | `"forget everything about my ex"` |
| `SupersedeScope(old_fact_id, new_text)` | a correction | `SupersedeScope(old_fact_id=f.id, new_text="I live in Dhaka")` |

## Facts

`ItemScope` with a fact id forgets that fact and leaves the message it came from, so the information stays in the store and verification fails.
`FactScope` is for forgetting what a fact says. Where the message states other things too, only the stating sentence is cut out and the other facts stay.
A fact that is not worded the same way in its message cannot be cut out, so that whole message is removed and the plan lists the other facts lost with it.
The request itself (ids only) is kept between the plan and the confirmation, so the same sentences are cut when you confirm.

## Subject scopes and content that has not been consolidated yet

Subject tags and the vector index only exist after consolidation (`end_session`). Resolution
therefore also scans source items that have no tags, facts or embeddings yet, so something typed a
moment ago cannot dodge a deletion.

## Natural language

Resolution tries subject-tag matching first, then embedding search, then a model classifier over
the candidates with a strict JSON schema. It always returns candidates with a confidence and the
method that found them (`subject`, `embedding`, or `source` for the turn a matched fact came from).
Candidates at or above `ForgetPolicy.nl_confidence_threshold` (default 0.85) are acted on; if any
candidate is below it, or there is none, the request needs confirmation and nothing is deleted:

```python
dry = forget(memory, ForgetRequest(..., scope=NaturalLanguageScope(text="forget my chess hobby")))
print(dry.plan.candidates)  # ids, kinds, confidence, method
confirm(memory, dry.request_id, confirmed_item_ids=[c["item_id"] for c in dry.plan.candidates])
```

The request text can name the thing being forgotten, so it is **never persisted**; only the resolved
seed ids are.

## Supersede

`SupersedeScope` forgets the old fact and its descendants, adds the replacement text as a new turn,
extracts its facts and updates the profile. If the source turn also says other things, only the
stale sentence is cut out of it; if the claim cannot be isolated (the stored fact is a paraphrase),
the source turn is deleted and the plan says so. Restatements of the old value in *other* turns are
not part of this scope; verification will report them.

## Confirmation and cancellation

```python
dry = forget(memory, request)  # persists the plan only
result = confirm(memory, dry.request_id)  # re-plans from the stored seeds, then runs
cancel(memory, dry.request_id)  # drops a request that will not be confirmed
```

`confirm` re-plans so the execution reflects the graph as it is now, not as it was at dry-run time.
