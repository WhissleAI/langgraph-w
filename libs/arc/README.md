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
- **Bank calls:** `ArcTagger(model="banking")` adds a running score that the caller is being scammed, in
  `turn["arc"]["call"]`. Giving a name and card dips it for one turn, so keep the higher of the last two turns.
- **Your own model over the conversation:** pass it as `ArcStream(ArcTagger(), model)`.

[examples/bank_call.py](examples/bank_call.py) pauses a call for a person when the score crosses its threshold.
The banking model is a preview. On 200 synthetic calls it caught 50 of 100 scams and flagged 7 of 100 ordinary calls,
so use it to learn the pattern, not to protect anyone.

## Choose a model

| model | fetch it, in the arc-tagger-c checkout | use it |
|---|---|---|
| standard | `./scripts/fetch_model.sh`, with a Hugging Face token | `ArcTagger()` |
| banking (preview) | `ARCTAG_KEY=... ./scripts/fetch_banking.sh`, with a key from Whissle | `ArcTagger(model="banking")` |

`ARCTAG_MODEL` changes the default. A folder's path works too.

## Limits

- Arc Tagger can miss personal data. Any number of four or more digits is masked as a code as well, unless it has a
  currency sign or a comma. Test on your own text before relying on it.
- Arc's `safety.scam.*` tags describe the words, and don't prove a scam. Ordinary callers trigger them too.

## Set up

Build Arc Tagger, fetch its model, and set `ARCTAG_HOME` to the checkout. This package is MIT. Arc Tagger has its own
licence, for non-commercial use.
