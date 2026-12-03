# MCP

PersonaTrace exposes a memory API, not an assistant. Hosts decide when to call
it, how to render the result, and whether to speak. The MCP layer returns
structured data only; it does not write prompts or take over the conversation.

## 1. Connect

```json
{
  "mcpServers": {
    "personatrace": {
      "command": "personatrace-mcp"
    }
  }
}
```

If the package is not installed, use the repository entry:

```json
{
  "mcpServers": {
    "personatrace": {
      "command": "python",
      "args": ["-m", "personatrace.mcp_server"]
    }
  }
}
```

The default store is SQLite (`~/.personatrace/memory.db`). No Redis, MySQL,
API key, or network is required. Set `PERSONA_DB` to another path to move it;
`PERSONA_DB=off` uses an in-process store for tests only.

### Optional semantic search for conversation history

Install `personatrace[vector]` and set `PERSONA_EMBEDDING_MODEL` in the MCP
server's `env` configuration to a Sentence Transformers model ID or a local
model directory. MCP uses Chroma to find candidate conversations and reads
their original text and current facts from SQLite.

```json
{
  "mcpServers": {
    "personatrace": {
      "command": "personatrace-mcp",
      "env": {
        "PERSONA_EMBEDDING_MODEL": "BAAI/bge-small-zh-v1.5"
      }
    }
  }
}
```

The default index directory sits beside the SQLite file (for example,
`memory.db.chroma`). Set `PERSONA_CHROMA_PATH` for a custom location. Each
SQLite path and model identifier gets its own collection. If replacing the
weights inside an existing local model directory, use a new Chroma path so the
older vectors are rebuilt.

To index existing conversations, run `personatrace-doctor --reindex` with
the same `PERSONA_DB`, `PERSONA_EMBEDDING_MODEL`, and optional
`PERSONA_CHROMA_PATH` as the MCP server. It checks all users in that database
in batches and skips turns already indexed. New turns are indexed on write.
The first run with a model ID can download its weights. A local model directory
works offline. If the index fails, MCP uses lexical and time retrieval, and
doctor can check the configuration and index coverage.
Tools that use the index get a 90-second default worker deadline when a model
is configured to allow for a cold start. An explicit `PERSONA_MCP_TIMEOUT`
still sets the deadline for all tools.

## 2. Tools

| Tool | Purpose |
|---|---|
| `memory_state` | beliefs at the current or a historical moment |
| `memory_recall` | pinned and ranked beliefs applicable to the turn, with hidden count |
| `memory_observe` | write one evidence-backed belief |
| `memory_correct` | invalidate a belief; history is kept |
| `memory_predict` | next action from the behavior sequence |
| `memory_remember` | write already-extracted beliefs / intentions; no LLM call |
| `memory_context` | structured memory, dated evidence, agenda and applicable routine context |
| `memory_agenda` | read-only short-term agenda with due, importance and bucket |
| `memory_turn` | store one raw turn; returns an `episode_id`; no extraction |
| `memory_episodes` | raw-turn search by topic and time range, including stored activity reports when available |
| `memory_calculate` | sum or difference of caller-selected decimal values in the same unit |
| `memory_routine_probe` | read-only weekly-routine probe candidates for this turn |
| `memory_routine_feedback` | `asked / confirmed / one_off / denied / skipped_today / rescheduled / unanswered / ended` |
| `memory_routine_label` | explicit weekly routine with weekday/time/term/exceptions |
| `memory_routine_observe` | link a reported activity to its source turn and build a candidate from independent dates |

### Fields that matter

- `retention`: how much of the belief is still fresh. `R = exp(-t/S)`.
- `as_of` / `known_as_of`: valid time and transaction time. With only `as_of`,
  the result is a true snapshot of what was known then.
- `staleness`: time since support / stability. Above 1 means more than half a
  shelf life has passed.
- `due_in`: days until due (negative = overdue). This is the planning field.
- `time_kind` / `time_raw`: typed time (`due / past / range / recurring`) and the
  original expression. On `memory_observe`, omitting these fields preserves the
  old value; passing `null` / `"none"` / `""` clears it.
- `revive`: `memory_observe` reopens a corrected belief by default when the new
  observation is at or after its invalidation time; pass `false` to keep it
  closed.
- `hidden`: how many related items were squeezed out by the budget.
- `agenda_lines`: short-term intentions; `[proactive]` marks the one item whose
  time bucket changed and may be raised proactively.
- `episodes`: dated user and assistant turns for retrospective queries and
  personal queries with relevant history. `belief_updates` marks linked
  conclusions that were invalid at the query time and identifies a current
  replacement when available.
- `memory_calculate`: exact arithmetic for operands selected by the caller.
  Pass `{"operation":"sum","values":["2","1.5"],"unit":"weeks"}` to get
  `{"value":"3.5","unit":"weeks"}`. Use a common unit for all inputs. For
  `difference`, the tool subtracts the second value from the first.
- `routine_probes`: in-turn probe candidates; the host decides whether to ask.
  A probe is never sent by the server.
- `routine_context`: up to two confirmed or trusted routines whose local
  window is within 30 minutes of the turn. Each result includes its occurrence
  ID, `phase`, `window_at`, `window_basis`, evidence and scoped preferences.
  A start anchored to an event clock also has the original `starts_at` field.
  `confirmed_days` counts distinct occurrence dates confirmed through the
  feedback log. A manually labelled schedule can have zero logged dates. The
  `routine_policy` instructs the host to prioritize the user's current request
  and corrections. `allow_probe: false` disables asking about an otherwise
  eligible routine. A nonempty `sensitivity` suppresses both routine channels.

### Use a weekly schedule when answering

1. Call `memory_routine_label` with
   `{"action":"排练","weekdays":[2],"time":"19:00","status":"trusted"}`.
   Supply the original turn's `episode_id` if available. Weekdays use ISO
   numbering and the server uses the time zone in `PERSONA_TZ`.
2. Call `memory_remember` with a belief such as
   `{"category":"style_notes","label":"排练时先给摘要","routine_id":"<id from label>"}`.
   `memory_context` exposes scoped beliefs under the matching routine's
   `preferences`. Earlier beliefs without a `routine_id` continue to use
   general recall.
3. If the user says today's rehearsal is cancelled, send `skipped_today`
   with the `occurrence_id` from context, or pass it in `skip_occurrences` on
   one read for a temporary override. Use `rescheduled` with
   `replacement_date` (YYYY-MM-DD) to move that occurrence at the same local time.
   Use `ended` for a schedule the user has discontinued.
4. For a lasting change, write a new belief in the same scope with
   `supersedes` set to the old belief ID. The default SQLite backend replaces
   it atomically. Historical context can still return the earlier preference
   with its own evidence.

Feedback retries return the stored result for that occurrence and action.
To revise the most recent feedback before another schedule edit, pass
`revises` with the previous result and include the reason in `note`. Use
`asked` when the host delivers a question and retain the occurrence ID in
that conversation. Send `confirmed` on an affirmative answer or `unanswered`
if the user passes over the question. Previewing a probe and receiving no turn
both leave feedback untouched. An unanswered observed candidate keeps its
evidence and denial count. An actual question gives it a 14-day cooldown.
Use `one_off` when the user explicitly says this occurrence was exceptional.
An unconfirmed candidate goes dormant until fresh evidence on another date.
For an established routine this marks an exception for that occurrence.
After recorded delivery, other questions for this user are suppressed for
30 minutes. `memory_context` offers at most one question and skips a tie in
weight and distance. Pass `include_probes: false` for a task-focused turn.

`memory_recall` uses the same schedule window as `memory_context`. Pass
`skip_occurrences` to both calls for a turn with a temporary exception. For
an audit of applicable and out-of-window preferences, set
`include_inapplicable_routines: true` or inspect `memory_state`.

### Retrying turn and memory writes

- Reuse the same `operation_id` in `memory_turn` when delivery is uncertain.
  It returns the existing episode and preserves its original timestamp.
- Pass that `episode_id` to `memory_remember`. A second delivery of the same
  belief or intention from the turn keeps the original effect. A reference
  to an episode owned by another user is rejected before any items are saved.
- For standalone writes, supply `operation_id` to `memory_remember` and
  reuse it with the same request when retrying. Items that already committed
  keep their IDs and values. Reusing that operation ID with different input
  returns an error. Use a new operation ID for a new observation.
- A preference replaced with `supersedes` can be restored by explicitly
  replacing the currently active preference. Redelivery of the old preference
  leaves it inactive.

The Python facade exposes the same context with `build_context()` and
`inject()`. Pass `mark_agenda=False` to `inject()` for a draft that leaves
agenda display counters alone. Previewing a future agenda leaves stored
statuses intact. `IntentStore.sweep()` explicitly persists overdue expiry.
Existing SQLite schedules keep their IDs and current values. Schedule history
before the first retained snapshot depends on the legacy row's timestamps.

### Observations from conversation

After `memory_turn`, the host can pass its `episode_id`, an activity name,
the local `occurrence_date` and the reported `time` to `memory_routine_observe`.
A Wednesday message about Tuesday uses Tuesday as the activity date. Omit
`time` when the user gave only a date. The tool returns
`occurrence_time_unknown` and the original turn remains available.

For weekly observations, the same activity within 30 minutes of a candidate's
original time can support it on another matching weekday. Replays and extra
reports on one date count once. Unconfirmed observed candidates stop prompting
after 28 days without further evidence. User confirmation makes the schedule
eligible for reply context. Explicit timetables use `memory_routine_label`.

For a linked observation, the source turn sets the latest possible activity
time. An explicit `now` sets when the result became known and must be at or
after the source turn. This lets a host process old turns later while keeping
their original local dates. A linked label also checks the source timestamp.
Repeating the same dated, timed observation from the same episode reuses its
original routine even if a closer time slot was added afterwards.

A Python host can call `personatrace.activity_extraction.analyze_episode`
after recording a turn, passing its own `chat_json` client. The model reads
natural-language time expressions in the user's local context. For example,
“just got off the night shift” yields a recent end with the exact minute left
empty. “I started my shift at seven last night” can yield a dated 19:00 start.
`memory_episodes` returns stored reports in `activity_reports` on the matching
source turn, subject to its `before` cutoff. Dated starts and ends with a known
clock use separate candidates. For a recent start or end, the source message
time can anchor a future conversation window while the event minute stays
empty. MCP hosts can submit this with `phase: "end"`, `window_basis: "report_time"`
and an `episode_id`, omitting the event date and clock. The first reported day
is quiet. The default weekly scope is that weekday. Explicit calendar evidence
can supply multiple ISO weekdays and a one- or two-week interval.
The asking priority of an unconfirmed observed candidate halves over 28 days
without fresh evidence, then it stops prompting. `memory_turn` uses zero model calls.

Run `python -m scripts.demo_routine_extraction` for a recorded-output replay.
The integration plan describes evidence validation, costs and reply evaluation.
[Python example](../scripts/demo_routine_extraction.py) · [Integration plan](ROUTINE_EXTRACTION_PLAN.zh-CN.md)

### Retrying vector cleanup

`memory_prune` reports the number of deleted SQLite episodes and
`pending_vector_deletions`. For a database previously opened with an index,
offline cleanup keeps the affected IDs until the index is available again.
Retry the prune with the same index attached or run
`personatrace-doctor --reindex` to finish pending deletions.

## 3. Minimal sequence

```json
{"jsonrpc":"2.0","id":1,"method":"initialize"}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call",
 "params":{"name":"memory_remember","arguments":{
   "beliefs":[{"category":"identity","label":"Name is Mo"}],
   "intentions":[{"action":"attend class","due":"tomorrow","importance":0.9}],
   "source":"direct"
 }}}
{"jsonrpc":"2.0","id":4,"method":"tools/call",
 "params":{"name":"memory_context","arguments":{"query":"When is my deadline?"}}}
```

Protocol: newline-delimited JSON-RPC 2.0 over stdio. Notifications (no `id`)
produce no response.

## 4. Contract

| Contract | Implementation |
|---|---|
| Core protocol has no SDK dependency | stdlib JSON-RPC loop |
| Merged tools are optional | lazy `MergedMemory` import; Pydantic + SQLite |
| Failure does not take the host down | one isolated worker process with per-tool deadlines and kill on expiry; exceptions become `isError` results |
| Batch-safe | JSON-RPC arrays are processed one by one; malformed/non-object messages return an error |
| Wire is UTF-8 | stdin/stdout are reconfigured explicitly, independent of the host locale |
| Internal errors stay internal | generic `-32603` on the wire; traceback goes to stderr |
| One user namespace | both tool families use `PERSONA_USER_ID` and the same store |
| No conversation pollution | tools return structured data; no prompt mutation |
| No scope creep | no proactive messaging, no persona, no UI |

The old five tools (`state / recall / observe / correct / predict`) and the
merged tools now resolve to the same `MemoryV2` instance/namespace. The merged
tools add intentions, episodes and routines in the same SQLite file.

`as_of` is snapshot time by default: it selects what was known at that moment.
Pass `known_as_of` (for example, now) to ask what the current store knows about
a historical date.

In-memory mode (`PERSONA_DB=off`) runs in-process because a child process cannot
share it; durable mode uses the isolated worker and a real deadline.

## 5. Tests

```bash
python -m pytest test_mcp_server.py -q
python -m pytest test_memory_v2.py -q
```

`test_stdio_end_to_end` starts a real subprocess and walks
`initialize → tools/list → observe → state`. The merged tests cover
`remember → context → agenda` through both the handler and a subprocess.
`test_worker_timeout_is_real_and_restartable` proves a sleeping tool is killed
at the deadline and the next call starts a fresh worker; the batch tests send a
JSON array through stdin and assert the process still exits 0.
