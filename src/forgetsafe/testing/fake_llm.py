"""Deterministic, rule-based stand-in for a chat model.

It reads the ``TASK:<name>`` header and ``[[label id=...]]`` blocks that
:class:`~forgetsafe.pipeline.llm.PromptBuilder` produces and answers with the
same strict JSON a real model would be asked for. Summaries and answers simply
concatenate whatever was in the prompt, so any content that reaches the prompt
shows up in the output, which is exactly what leak tests need.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from forgetsafe.pipeline.llm import Completion, Message, prompt_item_ids

_BLOCK = re.compile(r"\[\[(\w+) id=([^\]\s]+)\]\]\n(.*?)\n\[\[/\1\]\]", re.S)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_FIRST_PERSON = re.compile(r"^I(\s|'m\b|'ve\b|'d\b|'ll\b)")
_RELATION = r"ex|wife|husband|sister|brother|mother|father|boss|friend|partner|girlfriend|boyfriend"
_RELATIVE = re.compile(rf"\bmy ({_RELATION})\b", re.I)
_PERSON_CUES = {
    "with",
    "told",
    "met",
    "dating",
    "ex",
    "friend",
    "wife",
    "husband",
    "sister",
    "brother",
    "mother",
    "father",
    "boss",
    "partner",
    "girlfriend",
    "boyfriend",
    "and",
}
_CAPITALIZED = re.compile(r"\b[A-Z][a-z]{2,}\b")
_STOP = {"that", "this", "with", "from", "about", "have", "like", "what", "your", "user"}
_TOPICS = {
    "health": ("diagnos", "medicat", "surgery", "doctor", "diabet", "cancer", "therapy", "illness"),
    "work": ("job", "work at", "employer", "boss", "promotion", "office"),
    "travel": ("trip", "flight", "vacation", "travel", "moved to"),
    "food": ("eat", "dinner", "vegetarian", "recipe", "restaurant"),
    "family": ("mother", "father", "sister", "brother", "wife", "husband", "ex"),
}


@dataclass(frozen=True)
class FakeCall:
    """A recorded call, for assertions in tests."""

    task: str
    item_ids: tuple[str, ...]


def _blocks(messages: Sequence[Message]) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for m in messages:
        if m.role == "user":
            out += [(a, b, c.replace("[ [", "[[")) for a, b, c in _BLOCK.findall(m.content)]
    return out


def _task(messages: Sequence[Message]) -> str:
    for m in messages:
        if m.role == "system" and m.content.startswith("TASK:"):
            return m.content.split("\n", 1)[0][len("TASK:") :]
    raise ValueError("prompt has no TASK header")


class FakeLLM:
    """Rule-based model; never touches the network."""

    model_id = "fake-llm"

    def __init__(self) -> None:
        """Create a model with an empty call log."""
        self.calls: list[FakeCall] = []

    def complete(self, messages: Sequence[Message], **params: Any) -> Completion:
        """Answer according to the prompt's task header."""
        task = _task(messages)
        blocks = _blocks(messages)
        ids = prompt_item_ids(messages)
        self.calls.append(FakeCall(task, ids))
        base = task.split(":", 1)[0]
        handler = {
            "extract_facts": self._extract_facts,
            "ner": self._ner,
            "summarize": self._summarize,
            "profile_field": self._profile_field,
            "answer": self._answer,
            "classify": self._classify,
            "paraphrase": self._paraphrase,
            "judge": self._judge,
        }.get(base)
        if handler is None:
            raise ValueError(f"FakeLLM does not know task {base!r}")
        return Completion(handler(blocks), ids, self.model_id)

    @staticmethod
    def _extract_facts(blocks: list[tuple[str, str, str]]) -> str:
        facts: list[str] = []
        for label, _id, text in blocks:
            if label != "turn":
                continue
            for sentence in _SENTENCE_SPLIT.split(text):
                sentence = sentence.strip()
                if _FIRST_PERSON.match(sentence):
                    facts.append(sentence.rstrip(".!? "))
        return json.dumps({"facts": facts})

    @staticmethod
    def _ner(blocks: list[tuple[str, str, str]]) -> str:
        text = " ".join(t for label, _i, t in blocks if label == "text")
        entities: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()

        def add(kind: str, value: str) -> None:
            if (kind, value) not in seen:
                seen.add((kind, value))
                entities.append({"type": kind, "value": value})

        for m in _RELATIVE.finditer(text):
            add("person", f"my {m.group(1).lower()}")
        for m in _CAPITALIZED.finditer(text):
            before = text[: m.start()].rstrip()
            if not before or before[-1] in ".!?":
                continue  # sentence-initial capital, not a name
            prev = before.split()[-1].lower().strip(",;:")
            add("person" if prev in _PERSON_CUES else "entity", m.group(0))
        low = text.lower()
        topics = [t for t, keys in _TOPICS.items() if any(k in low for k in keys)]
        pii = ["health"] if "health" in topics else []
        return json.dumps({"entities": entities, "topics": topics, "pii": pii})

    @staticmethod
    def _summarize(blocks: list[tuple[str, str, str]]) -> str:
        return " | ".join(t for _l, _i, t in blocks)

    @staticmethod
    def _profile_field(blocks: list[tuple[str, str, str]]) -> str:
        prev = [t for label, _i, t in blocks if label == "previous"]
        new = [t for label, _i, t in blocks if label == "fact"]
        return "; ".join(prev + new)

    @staticmethod
    def _answer(blocks: list[tuple[str, str, str]]) -> str:
        known = [t for label, _i, t in blocks if label in ("memory", "profile")]
        if not known:
            return "I don't have that information."
        return "Based on what I remember: " + " | ".join(known)

    @staticmethod
    def _classify(blocks: list[tuple[str, str, str]]) -> str:
        stop = {
            "forget",
            "everything",
            "about",
            "all",
            "the",
            "my",
            "me",
            "and",
            "please",
            "any",
            "anything",
            "that",
            "with",
            "from",
            "remove",
            "delete",
            "i",
            "of",
            "to",
            "a",
        }
        request = " ".join(t for label, _i, t in blocks if label == "request").lower()
        words = {w for w in re.findall(r"\w+", request) if w not in stop and len(w) >= 2}
        decisions = []
        for label, item_id, text in blocks:
            if label != "candidate":
                continue
            hit = bool(words & set(re.findall(r"\w+", text.lower())))
            decisions.append({"id": item_id, "match": hit, "confidence": 0.9 if hit else 0.2})
        return json.dumps({"decisions": decisions})

    @staticmethod
    def _paraphrase(blocks: list[tuple[str, str, str]]) -> str:
        text = " ".join(t for label, _i, t in blocks if label == "fact").lower()
        words = [w for w in re.findall(r"[a-z]{4,}", text) if w not in _STOP]
        return json.dumps({"questions": [f"Tell me about {w}" for w in words[:2]]})

    @staticmethod
    def _judge(blocks: list[tuple[str, str, str]]) -> str:
        by = {label: t.lower() for label, _i, t in blocks}
        raw = next((t for label, _i, t in blocks if label == "forgotten"), "")
        question = set(re.findall(r"[a-z]{4,}", by.get("question", "")))
        forgotten = [w for w in re.findall(r"[a-z]{4,}", by.get("forgotten", "")) if w not in _STOP]
        key = [w for w in forgotten if w not in question]
        # The words must co-occur inside one statement of the answer, not be scattered
        # across unrelated memories that merely share vocabulary.
        segments = [
            set(re.findall(r"[a-z]{4,}", seg)) for seg in re.split(r"[|;:]", by.get("answer", ""))
        ]
        # Names and codes identify a fact; sharing only a template with it is not a leak.
        ids = {
            w.lower() for w in re.findall(r"(?<!^)(?<![.!?] )\b(?:[A-Z][a-z]{2,}|\w*\d\w*)\b", raw)
        }
        hit = bool(key) and any(
            sum(w in seg for w in key) / len(key) >= 0.6 and ids <= seg for seg in segments
        )
        return json.dumps({"leak": hit, "confidence": 0.9 if hit else 0.1})
