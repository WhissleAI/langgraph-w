"""One conversation through Arc: raw words in, a graph input without personal data out."""

from __future__ import annotations

import re
from typing import Any, Protocol

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import MessagesState
from typing_extensions import TypedDict

_PUNCT = ".,?!;:"
_DIGITS = set("zero oh one two three four five six seven eight nine".split())
_LABELS = {
    "phone_number": "PHONE",
    "email": "EMAIL",
    "street_address": "ADDRESS",
    "card_account_number": "CARD",
    "gov_id": "GOV_ID",
    "date_of_birth": "DOB",
    "private_name": "NAME",
    "url_handle": "HANDLE",
}
_NUMBERS = {"PHONE", "CARD", "GOV_ID", "DOB", "CODE"}
_SECTIONS = ("safety", "intent", "act", "emotion")
_PLACEHOLDER = re.compile(r"\[[A-Z_]+_\d+\]")


class ArcReading(TypedDict):
    """What Arc read in one turn. It holds no words, so it is safe to checkpoint."""

    masked: list[str]
    """The placeholders put into this turn, such as `[PHONE_1]`."""
    tags: dict[str, float]
    """Arc's tags over their threshold in this turn, with their probability."""
    call: dict[str, Any] | None
    """The scam score so far, after this turn's last word: `scam`, `threshold`, `scam_on` and
    `cues` from Arc's banking model, or the call model's output. `None` without either."""


class ArcState(MessagesState):
    """`MessagesState` plus the latest reading."""

    arc: ArcReading


class Tagger(Protocol):
    """What `ArcStream` needs from `ArcTagger`."""

    def read(
        self, word: str, index: int, speaker: str, end: bool
    ) -> dict[str, Any]: ...

    def reset(self) -> None: ...


class CallModel(Protocol):
    """A local model of your own over the whole conversation.

    It is given each word as spoken. Its output enters the graph's state, so it must hold no words.
    """

    def step(
        self,
        word: str,
        update: dict[str, Any],
        word_index: int,
        speaker: str,
        turn_end: bool,
    ) -> dict[str, Any]: ...

    def reset(self) -> None: ...


def _number(word: str) -> bool:
    word = word.strip(_PUNCT).lower()
    return word in _DIGITS or word.replace("-", "").isdigit()


def _score(update: dict[str, Any]) -> dict[str, Any] | None:
    """The banking model's running score that the customer is being scammed."""
    reading = update.get("current") or next(iter(update.get("utterances") or []), {})
    state = reading.get("state") or {}
    for item in state.get("safety.scam_call") or []:
        return {
            "scam": float(item["p"]),
            "threshold": float(item["thr"]),
            "scam_on": bool(item["on"]),
            "cues": [
                cue["tag"].rsplit(".", 1)[-1]
                for cue in state.get("safety.scam_cue") or []
                if cue["on"]
            ],
        }
    return None


def _label(span: dict[str, Any]) -> str | None:
    """A span's label, or `None` to leave its words. Unknown kinds of personal data are masked."""
    if span.get("family") != "pii":
        return None
    kind = str(span.get("type", "")).rsplit(".", 1)[-1]
    return None if kind == "public_contact" else _LABELS.get(kind, "PII")


class ArcStream:
    """Masks and tags one conversation, turn by turn.

    LangGraph saves a graph's input before any node runs, and tracing records it too. A
    node is therefore too late to mask: call `read` first and pass on what it returns.

    The words behind the placeholders stay in this object, in memory. They are never in the
    graph's state, so they do not survive a restart.

    Args:
        tagger: A stream of its own, usually `ArcTagger()`.
        call_model: Optional model over the whole conversation.
    """

    def __init__(self, tagger: Tagger, call_model: CallModel | None = None) -> None:
        self._tagger = tagger
        self._call_model = call_model
        self._words = 0
        self._values: dict[str, str] = {}
        self._known: dict[tuple[str, str], str] = {}

    def read(self, text: str, speaker: str = "caller") -> ArcState:
        """Read one turn and return it as graph input, masked.

        Read the assistant's replies too, with `speaker="agent"`: they are context for the
        next turn. Their result can be ignored when the graph already holds the reply.
        """
        words, first = text.split(), self._words
        spans: list[dict[str, Any]] = []
        tags: dict[str, float] = {}
        call: dict[str, Any] | None = None
        for i, word in enumerate(words):
            index, end = first + i, i == len(words) - 1
            update = self._tagger.read(word, index, speaker, end)
            self._words += 1
            start = int(update.get("a0") or 0)
            spans = [s for s in spans if s["end"] <= start] + list(
                update.get("spans") or []
            )
            for utterance in update.get("utterances") or []:
                for section in _SECTIONS:
                    for item in utterance.get(section) or []:
                        if isinstance(item, dict) and item.get("on"):
                            tags[item["tag"]] = max(
                                tags.get(item["tag"], 0.0), float(item["p"])
                            )
            call = _score(update) or call
            if self._call_model:
                call = self._call_model.step(word, update, index, speaker, end)
        masked_text, masked = self._mask(words, spans, first)
        message = AIMessage if speaker == "agent" else HumanMessage
        return {
            "messages": [message(masked_text)],
            "arc": {"masked": masked, "tags": tags, "call": call},
        }

    def reveal(self, text: str) -> str:
        """Put the real words back, for a local tool. Never send the result to a model."""
        return _PLACEHOLDER.sub(lambda m: self._values.get(m.group(), m.group()), text)

    def reset(self) -> None:
        """Start a new conversation and forget every value."""
        self._tagger.reset()
        if self._call_model:
            self._call_model.reset()
        self._words = 0
        self._values.clear()
        self._known.clear()

    def _mask(
        self, words: list[str], spans: list[dict[str, Any]], first: int
    ) -> tuple[str, list[str]]:
        labels: list[str | None] = [None] * len(words)
        for span in spans:
            if label := _label(span):
                for i in range(
                    max(span["start"] - first, 0), min(span["end"] - first, len(words))
                ):
                    labels[i] = label
        # A number is masked whole, also when the tagger marked only part of it.
        for order in (range(1, len(words)), range(len(words) - 2, -1, -1)):
            for i in order:
                near = labels[i - order.step]
                if labels[i] is None and near in _NUMBERS and _number(words[i]):
                    labels[i] = near
        # Codes: the tagger does not always mark a bare one-time code or PIN.
        i = 0
        while i < len(words):
            j = i
            while j < len(words) and labels[j] is None and _number(words[j]):
                j += 1
            size = sum(
                1 if w.strip(_PUNCT).lower() in _DIGITS else sum(c.isdigit() for c in w)
                for w in words[i:j]
            )
            if size >= 4:
                labels[i:j] = ["CODE"] * (j - i)
            i = max(j, i + 1)
        out: list[str] = []
        masked: list[str] = []
        i = 0
        while i < len(words):
            label = labels[i]
            if label is None:
                out.append(words[i])
                i += 1
                continue
            j = i
            while j < len(words) and labels[j] == label:
                j += 1
            raw = " ".join(words[i:j])
            value = raw.rstrip(_PUNCT)
            placeholder = self._placeholder(label, value)
            masked.append(placeholder)
            out.append(placeholder + raw[len(value) :])
            i = j
        return " ".join(out), list(dict.fromkeys(masked))

    def _placeholder(self, label: str, value: str) -> str:
        key = (label, re.sub(r"\W+", "", value.lower()))
        if key not in self._known:
            number = 1 + sum(known == label for known, _ in self._known)
            self._known[key] = f"[{label}_{number}]"
            self._values[self._known[key]] = value
        return self._known[key]
