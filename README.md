# PersonaTrace

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![MCP](https://img.shields.io/badge/MCP-ready-4B5563)](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/MCP.md)

**Local memory for AI applications. Remember what a user said, what still applies, and where it came from.**

[中文](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/README.zh-CN.md) · [Quick start](#quick-start) · [MCP setup](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/MCP.md) · [Evaluation and comparisons](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/LONGMEMEVAL.md)

## Why PersonaTrace

**An assistant sees the information it receives. What a person is doing between conversations is usually unknown.** A Tuesday rehearsal can inform how an assistant answers. Whether the person is actually rehearsing today depends on the information available in this turn.

Suppose a user says, “Start with the short version when I'm at Tuesday rehearsal.” When they ask for a proposal review at 19:00 next Tuesday, the host can start with a summary while leaving their actual activity uncertain. On Wednesday the rehearsal preference does not apply. If the user cancels today's rehearsal and asks for details, today's exception and their current request take priority. After they change the ongoing preference, the next rehearsal uses the new version. Historical queries can still show the earlier preference and its source.

The [four-scenario example](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/scripts/demo_correction.py) shows the memory PersonaTrace supplies to the host.

## What the host gets

| Use case | What PersonaTrace returns |
|---|---|
| A user changes their mind | The current preference, its earlier version, and the relevant quotes. A host can supply `supersedes` to replace a record and reuse an operation ID on retry. |
| Conditional preferences and one-off exceptions | Confirmed weekly contexts, their applicable preferences, and the result after cancelling or moving a single occurrence. |
| Short-term commitments | Dated intentions and an agenda with completion, cancellation, and expiry. |
| Past conversations | Dated turns with speakers and sources, including relevant history for personalized recommendations. |

SQLite is the default store for structured writes. The host supplies the conclusions to save, and PersonaTrace manages their time, state, and provenance. The host owns the model, reply, and decision to speak. An existing assistant can adopt just the preference and correction path.

## Quick start

Install from this checkout with Python 3.10+.

```bash
python -m pip install -e .
python -m scripts.demo_correction
```

Record a turn, attach a structured preference, and read it back:

```python
from personatrace import MergedMemory

memory = MergedMemory(user_id="demo", sqlite_path="demo-memory.db")
try:
    turn = memory.record_turn("Start with a summary when reviewing proposals.", operation_id="message-1")
    memory.write(
        beliefs=[{"category": "style_notes", "label": "Start proposal reviews with a summary"}],
        episode_id=turn["episode_id"],
    )
    context = memory.build_context("Can you review this proposal?")
    print(context.related[0]["label"])
    print(context.related[0]["evidence_texts"])
finally:
    memory.close()
```

`record_turn()` stores raw conversation. `write()` accepts conclusions supplied by the host and runs offline. `build_context()` returns structured data. The host can use `inject()` to render a prompt fragment.

### MCP

```json
{
  "mcpServers": {
    "personatrace": { "command": "personatrace-mcp" }
  }
}
```

Start with `memory_turn`, `memory_remember`, `memory_context`, and `memory_episodes`. For sums or differences, `memory_calculate` takes operands and units that the host has verified. [Tool and configuration guide](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/MCP.md)

### Semantic search for longer conversation histories

Install `python -m pip install -e ".[vector]"` from this checkout and set `PERSONA_EMBEDDING_MODEL` in the MCP server environment. Local Chroma supplies semantic candidates. SQLite supplies original turns and state. Use `personatrace-doctor --reindex` to backfill existing turns. Lexical and time retrieval remain available if the index is unavailable. [Setup](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/MCP.md#optional-semantic-search-for-conversation-history)

On the same 30 English preference questions, enabling the Chroma arm increased correct evidence-session hits from **22/30 to 25/30** and direct hits on at least one marked turn from **12/30 to 16/30**. With an existing index, the local median query time went from **17.4 ms to 586.1 ms**. This comparison measures evidence retrieval.

## Evaluation

**LongMemEval_s with DeepSeek Flash scored 456/500 (91.2%).** The 488 questions outside the 12-question configuration pilot scored **444/488 (90.98%)**.

| Question type | Correct | Accuracy |
|---|---:|---:|
| Single-session assistant | 56/56 | 100% |
| Single-session user | 66/70 | 94.29% |
| Single-session preference | 25/30 | 83.33% |
| Knowledge update | 74/78 | 94.87% |
| Multi-session | 116/133 | 87.22% |
| Temporal reasoning | 119/133 | 89.47% |

DeepSeek Flash answered and judged the questions. The run used hybrid retrieval, cross-encoder reranking, and up to 18 sessions. The scored set used **12,307,609 input tokens and 905,092 output tokens**. Wall time including startup and the pilot was **13 min 17 s**. These are end-to-end QA results for the recorded configuration. Routine behavior and MCP integration have separate regression tests and the runnable example above.

[Method, previous results, and comparisons](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/LONGMEMEVAL.md) · [Summary JSON](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/benchmarks/longmemeval/deepseek-flash-2026-12-02.json) · [500 per-question results](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/benchmarks/longmemeval/deepseek-flash-2026-12-02.jsonl)

## Design and maintenance

- [Temporal memory](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/MEMORY_V2.md) · [Design notes](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/DESIGN_NOTES.md) · [Pitfalls](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/PITFALLS.md) · [Routine research](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/ROUTINE_MEMORY_RESEARCH.md)
- [Local retrieval checks](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/LOCAL_EVAL.md) · [Upgrade and migration](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/docs/UPGRADING.md) · [Changelog](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/CHANGELOG.md)

[MIT License](https://github.com/Stellfract-Frost/PersonaTrace/blob/main/LICENSE)
