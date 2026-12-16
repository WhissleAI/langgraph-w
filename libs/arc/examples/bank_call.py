"""A bank call that pauses for a person when the call model crosses its threshold.

    ARCTAG_HOME=/path/to/arc-tagger-c python examples/bank_call.py call.txt

`call.txt` has one turn a line: `caller: ...` or `agent: ...`. No language model is needed. To
use one, call it in `assistant`: it only ever sees masked text.
"""

import os
import sys
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from langgraph.arc import ArcState, ArcStream, ArcTagger

sys.path.insert(0, str(Path(os.environ["ARCTAG_HOME"]) / "variants" / "bank-calls"))
from arctag_bank_calls import BankCalls


def check(state: ArcState) -> str:
    call = state["arc"]["call"]
    return "review" if call and call["scam_on"] else "assistant"


def review(state: ArcState) -> dict[str, Any]:
    call = state["arc"]["call"] or {}
    decision = interrupt({"why": "possible scam", "score": round(call["scam"], 3)})
    return {"messages": [("ai", f"A specialist reviewed this call: {decision}.")]}


def assistant(state: ArcState) -> dict[str, Any]:
    return {"messages": [("ai", "Okay.")]}


builder = StateGraph(ArcState)
builder.add_node(review)
builder.add_node(assistant)
builder.add_conditional_edges(START, check, ["review", "assistant"])
builder.add_edge("review", END)
builder.add_edge("assistant", END)
graph = builder.compile(checkpointer=InMemorySaver())


def main(path: str) -> None:
    arc = ArcStream(ArcTagger(), BankCalls())
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        speaker, _, text = line.partition(":")
        if not text.strip():
            continue
        turn = arc.read(text, speaker.strip())
        print(f"{speaker}: {turn['messages'][0].content}")
        if speaker.strip() == "agent":
            continue
        config = {"configurable": {"thread_id": "call"}}
        out = graph.invoke(turn, config)
        if "__interrupt__" in out:
            print("   paused:", out["__interrupt__"][0].value)
            out = graph.invoke(Command(resume="hold the transfer"), config)
            print("  ", out["messages"][-1].content)
            break


if __name__ == "__main__":
    main(sys.argv[1])
