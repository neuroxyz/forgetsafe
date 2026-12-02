# Backups

Deleting from a live store does not touch its backups. ForgetSafe does not pretend otherwise: a certificate stays
`VERIFIED_WITH_PENDING` while a backup that may hold the data still exists, and turns `VERIFIED` when none does.

## Declaring backups

Without a registry, a store created with `has_backups=True` yields the generic reason `<store>: backups are not touched`
and cannot clear. To let a certificate clear, register each backup with its retention:

```python
from datetime import datetime, timedelta, timezone
import forgetsafe as fs

now = datetime.now(timezone.utc)
fs.register_backup(
    mg.graph,
    "acme",
    "qdrant",
    "nightly snapshot",
    taken_at=now - timedelta(days=1),
    expires_at=now + timedelta(days=30),
)
```

Once a store has any registered backup, the registry replaces the generic flag for that store.

| Command | Same thing from a shell |
|---|---|
| `forgetsafe backups add qdrant "nightly snapshot" --expires 2027-01-15` | register |
| `forgetsafe backups list` | show all, with expiry |
| `forgetsafe backups retire <id>` | you destroyed it |

The REST API has `POST /v1/backups`, `GET /v1/backups` and `DELETE /v1/backups/{id}`.

## Which backups count

A backup holds a request's data only if all of these are true:

* it was **taken before** the deletion finished (a later backup cannot contain the data),
* it has **not been retired**,
* it has **not expired**. A backup with no `expires_at` never expires and blocks the verdict until you retire it.

Each blocking backup appears in `status_reasons`, for example
`qdrant: backup 'nightly snapshot' still holds the data until 2027-01-15`. The certificate's `backups` list shows every
registered backup and why it does or does not count.

## Clearing a pending certificate

```python
fs.recheck(mg, request_id)  # one request
fs.recheck_pending(mg)  # every pending request of the tenant
```

```bash
forgetsafe recheck [REQUEST_ID]
```

`recheck` repeats the structural checks and re-reads the registry. If the status changed, it issues a **new signed
certificate** whose `previous_certificate_id` points at the old one; the old certificate is kept. Only a
`VERIFIED_WITH_PENDING` certificate can move, and the content and behavioural results are carried over because probes are
never stored. A request that is `FAILED` or `INCOMPLETE` is returned unchanged.

Run `recheck_pending` on a schedule (cron, a CI job) so certificates clear when retention windows pass.

## What ForgetSafe does not do

It does not delete or inspect backups. It trusts the dates you register, so an inaccurate expiry gives an inaccurate
certificate. Backups of stores you never registered, and copies outside ForgetSafe's stores, are out of reach.
