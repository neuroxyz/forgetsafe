"""LLM protocol, prompt builder and an OpenAI-compatible HTTP client.

Every call returns the ids of the items that were placed in the prompt, so lineage
capture can record them as context. Prompts must be assembled with
:class:`PromptBuilder`; item text added any other way would bypass that tracking.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from forgetsafe.pipeline.errors import LLMError


@dataclass(frozen=True)
class Message:
    """One chat message plus the ids of memory items whose text it contains."""

    role: str
    content: str
    item_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Completion:
    """A model reply and the exact ids that were in the prompt that produced it."""

    text: str
    context_item_ids: tuple[str, ...]
    model_id: str


@runtime_checkable
class LLM(Protocol):
    """A chat model."""

    model_id: str

    def complete(self, messages: Sequence[Message], **params: Any) -> Completion:
        """Run the chat and return the reply with the prompt's item ids."""
        ...


def prompt_item_ids(messages: Sequence[Message]) -> tuple[str, ...]:
    """Return the distinct item ids across messages, in first-seen order."""
    return tuple(dict.fromkeys(i for m in messages for i in m.item_ids))


def _escape(text: str) -> str:
    # Keep stored text from forging block delimiters.
    return text.replace("[[", "[ [")


class PromptBuilder:
    """Builds a system + user message pair while tracking which items it contains."""

    def __init__(self, task: str, instruction: str) -> None:
        """Start a prompt for ``task`` (a short identifier such as ``summarize``)."""
        self._system = f"TASK:{task}\n{instruction}"
        self._blocks: list[str] = []
        self._ids: list[str] = []

    def add_item(self, label: str, item_id: str, text: str) -> None:
        """Add a memory item's text; its id is recorded as prompt context."""
        self._blocks.append(f"[[{label} id={item_id}]]\n{_escape(text)}\n[[/{label}]]")
        if item_id not in self._ids:
            self._ids.append(item_id)

    def add_text(self, label: str, text: str) -> None:
        """Add text that is not a stored memory item (an instruction, a live question)."""
        self._blocks.append(f"[[{label} id=-]]\n{_escape(text)}\n[[/{label}]]")

    def build(self) -> list[Message]:
        """Return the chat messages."""
        return [
            Message("system", self._system),
            Message("user", "\n".join(self._blocks), tuple(self._ids)),
        ]


JSON_MODE: dict[str, Any] = {"response_format": {"type": "json_object"}}


class OpenAICompatibleLLM:
    """Client for any ``/chat/completions`` endpoint (OpenAI, vLLM, Ollama, LM Studio)."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        """Configure the endpoint; the key defaults to ``OPENAI_API_KEY``."""
        self.model_id = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self._timeout = timeout

    def complete(self, messages: Sequence[Message], **params: Any) -> Completion:
        """POST the chat; errors report the status only, never the prompt."""
        body = {
            "model": self.model_id,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            **params,
        }
        text, failure, status = self._post(body)
        if status == 400 and "response_format" in body:
            # some servers reject JSON mode; the reply is still validated against the schema
            del body["response_format"]
            text, failure, status = self._post(body)
        if failure is not None:
            # raised outside the except blocks so no response object rides along in __context__
            raise LLMError(failure)
        return Completion(text, prompt_item_ids(messages), self.model_id)

    def _post(self, body: dict[str, Any]) -> tuple[Any, str | None, int | None]:
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        req = urllib.request.Request(
            self._url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        failure: str | None = None
        status: int | None = None
        text: Any = None
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:  # noqa: S310
                payload = json.load(resp)
            text = payload["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as exc:
            status = exc.code
            failure = f"model endpoint returned HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError):
            failure = "model endpoint unreachable"
        except (KeyError, IndexError, TypeError, ValueError):
            failure = "model endpoint returned an unexpected response"
        if failure is None and not isinstance(text, str):
            failure = "model endpoint returned an unexpected response"
        return text, failure, status
