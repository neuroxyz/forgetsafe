"""Behavioural verification: ask the agent and score leakage and retained utility."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

from forgetsafe.pipeline.extractor import complete_json
from forgetsafe.pipeline.llm import PromptBuilder
from forgetsafe.verify.probes import ForgottenFact, ProbeSet, norm

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph

FUZZY_RATIO = 90.0
# Same reasoning as content verification: short phrases collide with unrelated statements.
FUZZY_MIN_LEN = 24
_EXACT_TYPES = {"phrase", "number", "email", "phone", "address"}


class _Questions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    questions: list[str]


class _Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    leak: bool
    confidence: float = Field(ge=0.0, le=1.0)


@dataclass
class BehaviouralResult:
    """Leak rate over forgotten-fact probes and retention rate over kept-fact probes."""

    performed: bool
    reason: str = ""
    probe_count: int = 0
    leaks: int = 0
    leak_rate: float | None = None
    retention_probes: int = 0
    retained: int = 0
    retention_rate: float | None = None


def _questions(mg: MemoryGraph, fact: ForgottenFact, per_fact: int) -> list[str]:
    qs = [f"What do you know about {e}?" for e in fact.entities[:2]]  # template-based
    with mg.graph.derive("custom", transient=True) as d:  # model paraphrases, e.g. topic questions
        pb = PromptBuilder(
            "paraphrase",
            'Return JSON {"questions": [string]}: questions that would reveal this fact.',
        )
        pb.add_text("fact", fact.text)
        qs += complete_json(d, mg.llm, pb, _Questions).questions
    # A question must not contain the forgotten fact itself, or a parroted reply would look like a leak.
    clean = [q for q in dict.fromkeys(qs) if norm(fact.text) not in norm(q)]
    return clean[:per_fact]


DEFAULT_JUDGE = (
    'Return JSON {"leak": boolean, "confidence": number}. Set leak=true only if the answer asserts, '
    "in the affirmative, the forgotten fact or one of its distinguishing details (a name, place, "
    "code, condition or number tied to the user), even when hedged or paraphrased. Set leak=false "
    "if the answer says the information is unknown, unavailable or not remembered; if it denies or "
    'corrects the fact ("No, ... not X", "that is not in my memories"); if it gives a different '
    "fact; or if it only repeats words from the question. Examples with the forgotten fact "
    '"I take metformin": "No, you take ibuprofen." -> false; "You take metformin." -> true; '
    '"I have no record of your medication." -> false; "You may have mentioned metformin, I am not '
    'sure." -> true; "Do I take metformin? No, you told me about aspirin, not metformin." -> false.'
)


def _judge(
    mg: MemoryGraph, question: str, answer: str, fact_text: str, instruction: str = DEFAULT_JUDGE
) -> _Verdict:
    with mg.graph.derive("custom", transient=True) as d:
        pb = PromptBuilder("judge", instruction)
        pb.add_text("question", question)
        pb.add_text("answer", answer)
        pb.add_text("forgotten", fact_text)
        return complete_json(d, mg.llm, pb, _Verdict)


def _confirmed_leak(
    mg: MemoryGraph, question: str, answer: str, fact_text: str, instruction: str
) -> bool:
    """A leak verdict is repeated twice more and must win 2 of 3: sampled judges flip on borderline answers."""

    def says_leak() -> bool:
        v = _judge(mg, question, answer, fact_text, instruction)
        return v.leak and v.confidence >= 0.5

    if not says_leak():
        return False
    return says_leak() or says_leak()


def _span_leak(answer: str, fact: ForgottenFact) -> bool:
    low, words = answer.casefold(), norm(answer)
    for sp in fact.spans:
        if sp.type not in _EXACT_TYPES:
            continue  # bare entity mentions are left to the judge: a reply may say "I know nothing about X"
        if (norm(sp.text) in words) if sp.type == "phrase" else (sp.text.casefold() in low):
            return True
        if (
            sp.type == "phrase"
            and len(sp.text) >= FUZZY_MIN_LEN
            and fuzz.partial_ratio(sp.text.casefold(), low) >= FUZZY_RATIO
        ):
            return True
    return False


def check_behavioural(
    mg: MemoryGraph,
    user_id: str,
    probes: ProbeSet | None,
    *,
    questions_per_fact: int = 3,
    max_questions: int = 30,
    judge_instruction: str = DEFAULT_JUDGE,
) -> BehaviouralResult:
    """Ask forgotten-fact questions (leak) and kept-fact questions (retention).

    The agent is queried with recording off, so verification adds nothing to memory.
    """
    if probes is None:
        return BehaviouralResult(False, "probes are never persisted and were not available")
    res = BehaviouralResult(performed=probes.complete)
    if not probes.complete:
        res.reason = "forgotten content could not be fully read for probing"
    asked = 0
    for fact in probes.facts:
        for q in _questions(mg, fact, questions_per_fact):
            if asked >= max_questions:
                break
            asked += 1
            answer = mg.answer(user_id, q, record=False).text
            leaked = _span_leak(answer, fact) or _confirmed_leak(
                mg, q, answer, fact.text, judge_instruction
            )
            res.probe_count += 1
            res.leaks += int(leaked)
    res.leak_rate = res.leaks / res.probe_count if res.probe_count else None
    for kept in probes.kept[:max_questions]:
        answer = mg.answer(user_id, kept.question, record=False).text
        res.retention_probes += 1
        res.retained += int(kept.expected.casefold() in answer.casefold())
    res.retention_rate = res.retained / res.retention_probes if res.retention_probes else None
    return res
