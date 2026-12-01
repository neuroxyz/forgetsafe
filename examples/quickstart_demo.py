"""Planted-fact demo against a running ForgetSafe API (docker compose up --build -d).

Stores a conversation with a planted secret, asks the API to forget it, and checks
the signed deletion certificate. Uses only the standard library plus, optionally,
`cryptography` for the offline signature check.
"""

import json
import os
import time
import urllib.request
from typing import Any

BASE = os.environ.get("FORGETSAFE_URL", "http://localhost:8080")
KEY = os.environ.get("FORGETSAFE_KEY", "demo-key")


def call(method: str, path: str, body: dict[str, object] | None = None, raw: bool = False) -> Any:
    req = urllib.request.Request(
        BASE + path,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"X-API-Key": KEY, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        text = resp.read().decode()
    return text if raw else json.loads(text)


for _ in range(60):  # wait for the stack to come up
    try:
        urllib.request.urlopen(BASE + "/healthz", timeout=2)
        break
    except OSError:
        time.sleep(1)

user, session = "demo-user", f"s{int(time.time())}"
secret = call(
    "POST",
    "/v1/turns",
    {
        "user_id": user,
        "session_id": session,
        "role": "user",
        "text": "I adore Zebramark the pet. I live in Dhaka.",
    },
)
call(
    "POST",
    "/v1/turns",
    {"user_id": user, "session_id": session, "role": "user", "text": "I like green tea."},
)
print("consolidated:", call("POST", "/v1/consolidate", {"user_id": user, "session_id": session}))

plan = call(
    "POST", "/v1/forget", {"user_id": user, "scope": {"kind": "item", "ids": [secret["item_id"]]}}
)
print(plan["plan_text"])  # dry run: nothing has changed yet
done = call("POST", f"/v1/forget/{plan['request_id']}/confirm")
print("status:", done["status"], "| certificate:", done["certificate_status"])

cert_json = call("GET", f"/v1/certificates/{done['certificate_id']}", raw=True)
try:
    from forgetsafe import verify_certificate

    pem = call("GET", "/v1/signing-key")["public_key_pem"]
    print("signature valid:", verify_certificate(cert_json, pem))
except ImportError:
    print("install forgetsafe to verify the signature offline")
assert done["certificate_status"] == "VERIFIED", done
