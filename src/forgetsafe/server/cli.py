"""Command-line interface: ``forgetsafe forget | confirm | verify | cert | lineage | compact``."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import typer

from forgetsafe.backups import list_backups, register_backup, retire_backup
from forgetsafe.forget.execute import ForgetResult, confirm, forget
from forgetsafe.forget.resolve import (
    ForgetReason,
    ForgetRequest,
    ItemScope,
    NaturalLanguageScope,
    OriginScope,
    Scope,
    SessionScope,
    SubjectScope,
    SupersedeScope,
    UserScope,
)
from forgetsafe.lineage.model import Origin, SubjectType
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.server.config import Settings, build_memory_graph
from forgetsafe.verify.certificate import DeletionCertificate, render_html
from forgetsafe.verify.run import (
    get_certificate,
    latest_certificate,
    recheck,
    recheck_pending,
    verify_request,
)

app = typer.Typer(help="Lineage-complete deletion for AI agent memory.", no_args_is_help=True)
Tenant = Annotated[str, typer.Option("--tenant", envvar="FORGETSAFE_TENANT", help="Tenant id.")]
AsJson = Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")]


def _open(tenant: str) -> MemoryGraph:
    return build_memory_graph(Settings.from_env(), tenant)


def _scope(
    subject: str | None,
    sessions: list[str],
    items: list[str],
    origin: str | None,
    text: str | None,
    supersede: str | None,
    new_text: str | None,
    everything: bool,
) -> Scope:
    chosen = [
        bool(subject),
        bool(sessions),
        bool(items),
        bool(origin),
        bool(text),
        bool(supersede),
        everything,
    ]
    if sum(chosen) != 1:
        raise typer.BadParameter(
            "choose exactly one of --subject, --session, --item, --origin, --text, --supersede, --all"
        )
    if subject:
        kind, _, value = subject.partition(":")
        if not value:
            raise typer.BadParameter("--subject must look like 'person:my ex'")
        return SubjectScope(type=SubjectType(kind), value=value)
    if sessions:
        return SessionScope(session_ids=sessions)
    if items:
        return ItemScope(ids=items)
    if origin:
        kind, _, ref = origin.partition(":")
        return OriginScope(origin=Origin(kind), origin_ref=ref or None)
    if text:
        return NaturalLanguageScope(text=text)
    if supersede:
        if not new_text:
            raise typer.BadParameter("--supersede needs --new-text")
        return SupersedeScope(old_fact_id=supersede, new_text=new_text)
    return UserScope()


def _print_result(result: ForgetResult, as_json: bool) -> None:
    cert = result.certificate
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "request_id": result.request_id,
                    "status": result.status,
                    "needs_confirmation": result.plan.needs_confirmation,
                    "counts": result.plan.counts(),
                    "certificate_id": cert.certificate_id if cert else None,
                    "certificate_status": cert.status.value if cert else None,
                },
                indent=2,
            )
        )
        return
    typer.echo(result.plan.summary())
    typer.echo(f"\nrequest: {result.request_id}   status: {result.status}")
    if cert is not None:
        typer.echo(f"certificate: {cert.certificate_id}   {cert.status.value}")
        for reason in cert.status_reasons:
            typer.echo(f"  - {reason}")
    elif result.status == "planned":
        typer.echo(f"nothing was changed; run `forgetsafe confirm {result.request_id}` to execute")


def _exit_code(result: ForgetResult) -> int:
    return 1 if result.status == "verification_failed" else 0


@app.command("forget")
def forget_cmd(
    user: Annotated[str, typer.Option("--user", help="User whose memory is affected.")],
    tenant: Tenant = "default",
    subject: Annotated[
        str | None, typer.Option(help="e.g. 'person:my ex' or 'pii_type:health'")
    ] = None,
    session: Annotated[list[str] | None, typer.Option(help="Session id (repeatable).")] = None,
    item: Annotated[list[str] | None, typer.Option(help="Item id (repeatable).")] = None,
    origin: Annotated[
        str | None, typer.Option(help="e.g. 'tool:calendar' or 'import:https://x'")
    ] = None,
    text: Annotated[str | None, typer.Option(help="Natural-language request.")] = None,
    supersede: Annotated[str | None, typer.Option(help="Old fact id to replace.")] = None,
    new_text: Annotated[str | None, typer.Option(help="Replacement text for --supersede.")] = None,
    everything: Annotated[bool, typer.Option("--all", help="Delete the whole account.")] = False,
    reason: Annotated[
        ForgetReason, typer.Option(help="Why the data is removed.")
    ] = ForgetReason.USER_REQUEST,
    requested_by: Annotated[str, typer.Option(help="Who asked.")] = "cli",
    dry_run: Annotated[
        bool, typer.Option("--dry-run/--no-dry-run", help="Plan only (default).")
    ] = True,
    as_json: AsJson = False,
) -> None:
    """Plan (default) or run a forget request."""
    scope = _scope(
        subject, session or [], item or [], origin, text, supersede, new_text, everything
    )
    mg = _open(tenant)
    result = forget(
        mg,
        ForgetRequest(
            tenant_id=tenant,
            user_id=user,
            scope=scope,
            reason=reason,
            requested_by=requested_by,
            dry_run=dry_run,
        ),
    )
    _print_result(result, as_json)
    raise typer.Exit(_exit_code(result))


@app.command("confirm")
def confirm_cmd(
    request_id: str,
    tenant: Tenant = "default",
    item: Annotated[
        list[str] | None, typer.Option(help="Chosen candidate id (repeatable).")
    ] = None,
    as_json: AsJson = False,
) -> None:
    """Execute a planned request."""
    result = confirm(_open(tenant), request_id, confirmed_item_ids=item or None)
    _print_result(result, as_json)
    raise typer.Exit(_exit_code(result))


def _find_cert(mg: MemoryGraph, ident: str) -> DeletionCertificate | None:
    return get_certificate(mg, ident) or latest_certificate(mg, ident)


@app.command("verify")
def verify_cmd(request_id: str, tenant: Tenant = "default", as_json: AsJson = False) -> None:
    """Re-verify a finished request and print its certificate status."""
    cert = verify_request(_open(tenant), request_id)
    if as_json:
        typer.echo(cert.model_dump_json(indent=2))
    else:
        typer.echo(f"certificate {cert.certificate_id}: {cert.status.value}")
        for reason in cert.status_reasons:
            typer.echo(f"  - {reason}")
    raise typer.Exit(1 if cert.status.value == "FAILED" else 0)


@app.command("recheck")
def recheck_cmd(
    request_id: Annotated[
        str | None, typer.Argument(help="Omit to recheck every pending request.")
    ] = None,
    tenant: Tenant = "default",
) -> None:
    """Re-evaluate pending backups and issue new certificates where the status changed."""
    mg = _open(tenant)
    certs = [recheck(mg, request_id)] if request_id else recheck_pending(mg)
    for cert in certs:
        typer.echo(f"{cert.request_id}: {cert.status.value} ({cert.certificate_id})")
    if not certs:
        typer.echo("nothing changed")


backups_app = typer.Typer(
    help="Track backups that may still hold forgotten data.", no_args_is_help=True
)
app.add_typer(backups_app, name="backups")


@backups_app.command("add")
def backups_add(
    store: str,
    label: str,
    expires: Annotated[datetime | None, typer.Option(help="When retention destroys it.")] = None,
    taken: Annotated[datetime | None, typer.Option(help="Defaults to now.")] = None,
    tenant: Tenant = "default",
) -> None:
    """Register a backup of a store."""
    mg = _open(tenant)
    b = register_backup(
        mg.graph, tenant, store, label, taken_at=_utc(taken), expires_at=_utc(expires)
    )
    typer.echo(b.backup_id)


@backups_app.command("list")
def backups_list(tenant: Tenant = "default") -> None:
    """List registered backups."""
    for b in list_backups(_open(tenant).graph, tenant):
        end = (
            "retired"
            if b.retired_at
            else (b.expires_at.date().isoformat() if b.expires_at else "no expiry")
        )
        typer.echo(f"{b.backup_id}  {b.store:12} {b.label}  [{end}]")


@backups_app.command("retire")
def backups_retire(backup_id: str, tenant: Tenant = "default") -> None:
    """Mark a backup as destroyed."""
    if not retire_backup(_open(tenant).graph, tenant, backup_id):
        typer.echo("unknown or already retired backup", err=True)
        raise typer.Exit(2)


def _utc(value: datetime | None) -> datetime | None:
    return value if value is None or value.tzinfo else value.replace(tzinfo=timezone.utc)


@app.command("cert")
def cert_cmd(
    ident: Annotated[str, typer.Argument(help="Certificate id or request id.")],
    tenant: Tenant = "default",
    html: Annotated[Path | None, typer.Option(help="Write the one-page HTML here.")] = None,
    out: Annotated[Path | None, typer.Option(help="Write the signed JSON here.")] = None,
) -> None:
    """Show a certificate; optionally write its HTML and signed JSON."""
    cert = _find_cert(_open(tenant), ident)
    if cert is None:
        typer.echo("no such certificate", err=True)
        raise typer.Exit(2)
    if html:
        html.write_text(render_html(cert), encoding="utf-8")
    if out:
        out.write_text(cert.model_dump_json(indent=2), encoding="utf-8")
    if not html and not out:
        typer.echo(cert.model_dump_json(indent=2))


@app.command("lineage")
def lineage_cmd(item_id: str, tenant: Tenant = "default") -> None:
    """Print an item's ancestors and descendants (ids and kinds only)."""
    mg = _open(tenant)
    item = mg.graph.get_item(item_id)
    if item is None or item.tenant_id != tenant:
        typer.echo("no such item", err=True)
        raise typer.Exit(2)
    anc, desc = mg.graph.ancestors([item_id]), mg.graph.descendants([item_id])
    found = mg.graph.get_items(anc | desc)
    typer.echo(f"{item.kind.value} {item_id} [{item.status.value}]")
    for title, ids in (("ancestors", anc), ("descendants", desc)):
        typer.echo(f"{title}:")
        for i in sorted(ids):
            if i in found:
                typer.echo(f"  {found[i].kind.value:12} {i}")


@app.command("mcp")
def mcp_cmd(tenant: Tenant = "default") -> None:
    """Serve memory, recall and forget over MCP (stdio) for Claude Code, Codex and others."""
    try:
        from forgetsafe.server.mcp_server import main
    except ModuleNotFoundError:
        typer.echo('the MCP server needs its extra: pip install "forgetsafe[mcp]"', err=True)
        raise typer.Exit(2) from None
    os.environ["FORGETSAFE_TENANT"] = tenant
    main()


@app.command("compact")
def compact_cmd(tenant: Tenant = "default") -> None:
    """Physically remove soft-deleted data from stores that need it."""
    mg = _open(tenant)
    for name, store in mg.stores().items():
        compact = getattr(store, "compact", None)
        if compact is None:
            continue
        n = compact()
        risk = store.residual_risk()
        typer.echo(f"{name}: finalized {n} key(s)" + (f"; residual risk: {risk}" if risk else ""))


def main() -> None:
    """Console-script entry point."""
    if os.environ.get("FORGETSAFE_TENANT") is None:
        os.environ.setdefault("FORGETSAFE_TENANT", "default")
    app()
