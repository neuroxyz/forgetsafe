"""A patient withdraws consent for health data: forget everything tagged as health, keep the rest.

Offline by default; set FORGETSAFE_LLM_BASE_URL to use a real model.
"""

import tempfile
from pathlib import Path

from forgetsafe import ForgetRequest, forget
from forgetsafe.forget.resolve import ForgetReason, SubjectScope
from forgetsafe.lineage.model import SubjectType
from forgetsafe.server.config import Settings, build_memory_graph

settings = Settings.from_env()
settings.home, settings.db_url = Path(tempfile.mkdtemp()), None
clinic = build_memory_graph(settings, "clinic")

clinic.add_turn("pat-17", "visit-1", "user", "I was diagnosed with asthma last spring.")
clinic.add_turn("pat-17", "visit-1", "user", "I take medication for it every morning.")
clinic.add_turn("pat-17", "visit-1", "user", "I prefer appointments after lunch.")
clinic.end_session("pat-17", "visit-1")

result = forget(
    clinic,
    ForgetRequest(
        tenant_id="clinic",
        user_id="pat-17",
        dry_run=False,
        scope=SubjectScope(type=SubjectType.PII_TYPE, value="health"),
        reason=ForgetReason.CONSENT_WITHDRAWN,
        requested_by="patient-portal",
    ),
)
cert = result.certificate
print("certificate:", cert.status.value, "| removed:", cert.counts_by_kind)
print("still remembered:", clinic.get_profile("pat-17"))
print(
    "asked about health ->",
    clinic.answer("pat-17", "What was I diagnosed with?", record=False).text,
)
