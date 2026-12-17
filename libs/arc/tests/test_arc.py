"""The first group needs no model. The last needs a built Arc Tagger: set ARCTAG_HOME."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from langgraph.arc import ArcState, ArcStream, ArcTagger

HOME = os.environ.get("ARCTAG_HOME")
real = pytest.mark.skipif(not HOME, reason="ARCTAG_HOME is not set")


class FakeTagger:
    """Marks given words, revises its mind when told to, and tags every turn it closes."""

    def __init__(self, kinds: dict[str, str], retract: str | None = None) -> None:
        self.kinds, self.retract, self.resets = kinds, retract, 0

    def read(self, word: str, index: int, speaker: str, end: bool) -> dict[str, Any]:
        kind = self.kinds.get(word.strip(".,"))
        span = {
            "start": index,
            "end": index + 1,
            "family": "pii",
            "type": f"safety.pii.{kind}",
        }
        tag = {"tag": "intent.request_action", "p": 0.9, "on": True}
        off = {"tag": "intent.offer_help", "p": 0.1, "on": False}
        back = word == self.retract
        return {
            "a0": index - 1 if back else index,
            "spans": [span] if kind and not back else [],
            "utterances": [{"text": "raw words", "intent": [tag, off]}] if end else [],
        }

    def reset(self) -> None:
        self.resets += 1


class WordCounter:
    """A call model that records what it was given."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, int, str, bool]] = []

    def step(
        self,
        word: str,
        update: dict[str, Any],
        word_index: int,
        speaker: str,
        turn_end: bool,
    ) -> dict[str, Any]:
        self.seen.append((word, word_index, speaker, turn_end))
        return {"words": len(self.seen)}

    def reset(self) -> None:
        self.seen.clear()


def text(state: ArcState) -> str:
    return str(state["messages"][0].content)


def test_masks_and_reveals() -> None:
    arc = ArcStream(FakeTagger({"Maria": "private_name", "555-0137": "phone_number"}))
    out = arc.read("Hi, Maria. Call 555-0137, please.")
    assert text(out) == "Hi, [NAME_1]. Call [PHONE_1], please."
    assert out["arc"]["masked"] == ["[NAME_1]", "[PHONE_1]"]
    assert out["arc"]["tags"] == {"intent.request_action": 0.9}
    assert (
        arc.reveal("to=[PHONE_1] for [NAME_1], [NAME_9]")
        == "to=555-0137 for Maria, [NAME_9]"
    )


def test_same_value_keeps_its_placeholder() -> None:
    arc = ArcStream(FakeTagger({"Maria": "private_name", "Jake": "private_name"}))
    arc.read("Maria here")
    assert text(arc.read("pay Jake, not Maria.")) == "pay [NAME_2], not [NAME_1]."


@pytest.mark.parametrize(
    ("said", "masked"),
    [
        ("the code is 829174.", "the code is [CODE_1]."),
        ("it is eight two nine one", "it is [CODE_1]"),
        ("in 2 or 3 days", "in 2 or 3 days"),
        ("card 4111 1111 now", "card [CARD_1] now"),
    ],
)
def test_numbers_are_masked_whole(said: str, masked: str) -> None:
    fake = FakeTagger({"4111": "card_account_number"})
    assert text(ArcStream(fake).read(said)) == masked


def test_unknown_kinds_are_masked_and_public_contacts_are_not() -> None:
    arc = ArcStream(FakeTagger({"xyz": "something_new", "911": "public_contact"}))
    assert text(arc.read("xyz or 911")) == "[PII_1] or 911"


def test_the_tagger_may_change_its_mind() -> None:
    arc = ArcStream(FakeTagger({"May": "private_name"}, retract="10th"))
    assert text(arc.read("by May 10th")) == "by May 10th"


def test_a_failing_tagger_lets_nothing_through() -> None:
    class Broken(FakeTagger):
        def read(self, *args: Any) -> dict[str, Any]:
            raise RuntimeError("closed")

    with pytest.raises(RuntimeError, match="closed"):
        ArcStream(Broken({})).read("my pin is 4821")


def test_reset_forgets() -> None:
    fake = FakeTagger({"Maria": "private_name", "Jake": "private_name"})
    arc = ArcStream(fake)
    arc.read("Maria")
    arc.reset()
    assert fake.resets == 1 and arc.reveal("[NAME_1]") == "[NAME_1]"
    assert text(arc.read("Jake")) == "[NAME_1]"


def test_the_call_model_follows_the_whole_conversation() -> None:
    model = WordCounter()
    arc = ArcStream(FakeTagger({}), model)
    arc.read("How can I help?", speaker="agent")
    out = arc.read("Hi there")
    assert out["arc"]["call"] == {"words": 6}
    assert model.seen[-2:] == [("Hi", 4, "caller", False), ("there", 5, "caller", True)]


def stored(saver: InMemorySaver) -> str:
    """Everything the checkpointer holds, as text."""
    return repr((dict(saver.storage), dict(saver.writes), dict(saver.blobs)))


def test_raw_words_never_reach_the_checkpointer() -> None:
    seen: list[str] = []

    def reply(state: ArcState) -> dict[str, Any]:
        seen.append(str(state["messages"][-1].content))
        return {"messages": [("ai", "Done.")]}

    saver = InMemorySaver()
    graph = StateGraph(ArcState)
    graph.add_node(reply)
    graph.add_edge(START, "reply")
    graph.add_edge("reply", END)
    app = graph.compile(checkpointer=saver)
    arc = ArcStream(FakeTagger({"Lopez": "private_name"}))
    app.invoke(arc.read("Lopez, code 829174"), {"configurable": {"thread_id": "1"}})
    assert seen == ["[NAME_1], code [CODE_1]"]
    assert "[NAME_1]" in stored(saver)
    assert "Lopez" not in stored(saver) and "829174" not in stored(saver)


@real
def test_real_tagger() -> None:
    arc = ArcStream(ArcTagger())
    arc.read("Thanks for calling. How can I help?", speaker="agent")
    out = arc.read("My name is Maria Lopez and my number is 415 555 0137.")
    assert "Lopez" not in text(out) and "0137" not in text(out)
    assert "Maria Lopez" in arc.reveal(text(out))
    assert out["arc"]["tags"] and out["arc"]["call"] is None


@real
def test_real_banking_model() -> None:
    if not (Path(str(HOME)) / "models" / "banking" / "arctag_meta.json").is_file():
        pytest.skip("the banking model is not there")
    arc = ArcStream(ArcTagger(model="banking"))
    calm = arc.read("Hi, what time does the branch open tomorrow?")["arc"]["call"]
    assert calm is not None and not calm["scam_on"]
    arc.reset()
    arc.read("He's from your fraud team and says my money is at risk.")
    call = arc.read("He wants the code you texted me and told me to tell nobody.")
    assert call["arc"]["call"] is not None and call["arc"]["call"]["scam_on"]


def test_an_unknown_model_says_where_it_looked(tmp_path: Path) -> None:
    (tmp_path / "build").mkdir()
    for name in ("libarctag.dylib", "libarctag.so", "arctag.dll"):
        (tmp_path / "build" / name).touch()
    with pytest.raises(FileNotFoundError, match="banking"):
        ArcTagger(tmp_path, model="banking")


def test_the_score_comes_from_the_tagger() -> None:
    class Scored(FakeTagger):
        def read(
            self, word: str, index: int, speaker: str, end: bool
        ) -> dict[str, Any]:
            score = {
                "tag": "safety.scam_call.customer",
                "p": 0.9,
                "thr": 0.8,
                "on": True,
            }
            cue = {"tag": "safety.scam_cue.secrecy", "p": 0.7, "thr": 0.5, "on": True}
            state = {"safety.scam_call": [score], "safety.scam_cue": [cue]}
            return {
                **super().read(word, index, speaker, end),
                "current": {"state": state},
            }

    assert ArcStream(Scored({})).read("keep it quiet")["arc"]["call"] == {
        "scam": 0.9,
        "threshold": 0.8,
        "scam_on": True,
        "cues": ["secrecy"],
    }


@real
def test_closed_tagger_raises() -> None:
    tagger = ArcTagger()
    tagger.close()
    with pytest.raises(RuntimeError, match="closed"):
        ArcStream(tagger).read("my pin is 4821")
