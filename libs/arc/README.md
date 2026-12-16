# langgraph-arc

Masks personal data and tags what was said, on your own machine, before text enters a LangGraph graph.
It runs [Arc Tagger](https://github.com/WhissleAI/arc-tagger-c), a small text model, on the CPU.

```python
from langgraph.arc import ArcState, ArcStream, ArcTagger

arc = ArcStream(ArcTagger())  # one per conversation
turn = arc.read("This is Maria Lopez, my number is 415 555 0137.")

turn["messages"][0].content  # "This is [NAME_1], my number is [PHONE_1]."
turn["arc"]["tags"]  # Arc's tags for the turn, with probabilities

graph.invoke(turn, config)  # graph = StateGraph(ArcState) ...
```

## Why it isn't a node

LangGraph saves a graph's input to the checkpointer before the first node runs, and tracing records it too. A node that
masks is already too late. `read` runs before the graph, and a test checks that no raw word reaches the checkpointer.

## Use

- **Assistant replies:** read them with `arc.read(reply, speaker="agent")`, as context for the next turn.
- **Tools that need the real value:** call `arc.reveal(text)` inside the tool. Never send its result to a model, and
  don't return it from the tool.
- **Threads:** a stream isn't thread-safe. `read` blocks for a few milliseconds per word, so in async code run it with
  `asyncio.to_thread`.
- **Restarts:** the real values live only in the `ArcStream` object. After a restart, old placeholders can't be revealed.
- **Scores over the whole conversation:** pass a call model, such as Arc Tagger's `variants/bank-calls`, as
  `ArcStream(ArcTagger(), BankCalls())`. Its output is in `turn["arc"]["call"]`.

[examples/bank_call.py](examples/bank_call.py) pauses a call for a person when the score crosses its threshold.
That model is a preview and misses most scams in independent tests, so use it to learn the pattern, not to protect anyone.

## Limits

- Arc Tagger can miss personal data. Any number of four or more digits is masked as a code as well, unless it has a
  currency sign or a comma. Test on your own text before relying on it.
- Arc's `safety.scam.*` tags describe the words, and don't prove a scam. Ordinary callers trigger them too.

## Set up

Build Arc Tagger, fetch its model, and set `ARCTAG_HOME` to the checkout. This package is MIT. Arc Tagger has its own
licence, for non-commercial use.
