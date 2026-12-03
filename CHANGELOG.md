# Changelog

## Unreleased

- Python hosts can opt in to semantic activity extraction after recording a turn.
  Episode search retains quoted evidence for starts, ends and ongoing activities,
  including relative times such as “just got off work”. Recent starts and ends
  can anchor a future in-chat question at the message's local time. Explicit
  weekday evidence controls which days match. Hosts can acknowledge delivery
  with `asked`. One confirmation enables the routine. `one_off` records a
  qualified answer, and silence preserves the underlying evidence. A single
  turn can attest multiple distinct dates without counting retries twice.
- Episode cleanup rejects invalid time bounds. Retrying a prune or reindex
  finishes pending vector deletions after an index outage.
- Shared SQLite stores preserve each user's turns, intentions and schedules
  when identifiers contain colons. The merged facade checks the kernel owner.
- Historical reads retain earlier validity windows after a belief is restored
  and reinforced. `memory_routine_observe` links activity reports to their
  source turns and counts independent dates in a weekly time window.
- `memory_context` can retrieve history for personal questions, show dated
  evidence excerpts, and flag linked facts that have been replaced.
- Set `PERSONA_EMBEDDING_MODEL` to enable local Chroma retrieval in MCP.
  `personatrace-doctor --reindex` backfills missing vectors in batches.
- `memory_calculate` computes exact sums and differences from values and units
  already selected by the host.
- The December 2 LongMemEval_s run graded **456/500 (91.2%)** using DeepSeek
  Flash for answers and judging. [Evaluation record](docs/LONGMEMEVAL.md)
  includes all six categories, configuration, timing, token usage, and
  per-question results.
- `memory_turn` and `memory_remember` accept a stable `operation_id`.
  Repeated deliveries preserve belief hits and intention state. Replaced beliefs
  stay inactive until explicitly restored. Episode links require the same user.
- `memory_recall` applies routine windows by default. New evidence versions
  preserve historical quotes, and vector cache eviction applies after the
  current call has collected its working set.

- Confirmed weekly schedules now supply conditional preferences to
  `memory_context` and `inject()`. Hosts can cancel or move one occurrence,
  retry feedback, and replace a long-term preference with `supersedes`.
  Existing SQLite rows keep their IDs and gain schedule snapshots on update.
- Conservative belief dedup recognizes equivalent wording. Conflicting labels
  retain independent evidence until the host confirms a correction. Constraints
  beyond the pinned budget still compete for ordinary recall.
- SQLite belief writes commit current state, history, evidence and timeline
  together. Historical recall expands evidence from the selected snapshot.
  Agenda previews compute expiry without persisting it.

- `expand` now returns the user's own words on the primary write path.
  `remember()` / `memory_remember` store `evidence_id=episode_id` and do not
  copy the turn into L0 (raw text stays stored once), so back-expansion used
  to return an empty list for every belief written that way. `MemoryV2` accepts
  an optional `evidence_resolver(user_id, evidence_id) -> str` second hop and
  `MergedMemory` injects one backed by the episode store — the provenance
  traversal shape Graphiti/Zep uses, rather than duplicating the text.
  A resolver failure is counted as `evidence_missing`, never raised, and a
  cross-user evidence id is refused with a warning instead of returned.
- `expand` is now only the number of L0 quotes. `reasoning` and
  `evidence_count` ride along with the tag layer in `memory_state` /
  `memory_recall` / `/v1/state`, because the belief is already in memory and
  reading them costs no extra I/O. Default stays 0, which still means "read no
  L0 raw text".
- `expand` is validated in one place (`normalize_expand`): negative values used
  to reach `evidence[-max(1, -1):]` and return one quote for a request that
  asked for none; values above the schema's 5 were accepted silently; garbage
  produced a bare `int()` error. Now clamped to `[0, 5]` with a readable error.
- Back-expansion is proportional to what is returned. `_state` truncates to
  `limit` before enriching and `recall` enriches only the picked rows, so
  `memory_state(limit=30, expand=2)` reads 30 beliefs instead of every belief
  in the store. Large stores used to drift into the 8s MCP deadline, which
  surfaces as `memory_timeout`.
- Missing L0 text is reported instead of looking like an empty success:
  `evidence_missing` counts quote IDs that resolved to no stored text
  (never written, pruned with `MAX_EVIDENCE`, or migrated label-only rows).
  `_state` also reports the effective `expand` and how many rows were expanded.
- MCP argument coercion no longer flips semantics: `bool("false")` used to be
  `True` for `include_archived` / `allow_probe` / `revive`, and `limit=-1`
  silently became `rows[:-1]`. Integers/floats are clamped and booleans are
  parsed; unparseable values raise a named error.
- The worker deadline is configurable: `PERSONA_MCP_TIMEOUT` overrides it for
  the whole process, and `memory_context` / `memory_episodes` get 30s by default
  because they may call a remote embedder or reranker while every other tool is
  local SQLite. Timeout errors now report the budget used and whether the
  operation was side-effect free, instead of leaving the host to guess.
- `LLMClient.chat` / `chat_json` and `call_structured` accept `timeout`, and
  `MergedMemory.remember(..., timeout=)` forwards its per-attempt budget.
  Optional keywords are filtered against the client's signature, so wrappers and
  test doubles that only implement `chat_json(messages, max_tokens)` keep
  working instead of failing three retries and looking like "nothing to
  remember".
- `chat_json` accepts `thinking`, which its docstring already documented. On
  providers that reason by default, thinking tokens count against
  `max_tokens`, truncate the JSON, and turn a successful extract into
  `no_result`.
- `dropped_beliefs` was hardcoded to `0`, so a belief that passed validation but
  failed on write was invisible to the host. It now counts them, `remember()`
  reports the same field, and a `no_result` response says whether the LLM was
  missing or the extraction failed.
- Integer confidences on a 5-point scale are scaled (`3 → 0.6`) instead of
  being stored as full certainty; `1.5` keeps its documented "malformed 0..1,
  clamp it" behaviour.
- The time facet also recognises `什么时间 / 多久 / 多长时间`, the Chinese
  counterparts of the `how long` it already matched. Bare window words
  (`下个月 / 这周 / 周末`) are deliberately still rejected: measured on the
  200-belief × 50-query fixture, opening the bucket for them drops recall@3
  from 62.0% to 60.0%, because `time_bucket` ranks by "nearest due" without
  looking at the query and pushes the nearest deadlines into the top three.
- Past-dated rows read as `发生在 7 天前` instead of `已过期 7 天` — a memory is
  not a missed deadline.
- New `memory_prune` tool exposes the retention sweep that only existed as
  `MergedMemory.prune_episodes`: it deletes old raw turns only, leaves beliefs
  alone, and says so in its response. It rejects `max_age_days <= 0` instead of
  reinterpreting a documented no-op as "delete everything but today", and gets
  a 30s deadline so a large sweep cannot be killed halfway and leave the store
  half-pruned.
- The vector index is now reconcilable: `EpisodeStore.stats()` reports
  `indexed` next to `episodes`, `EpisodeStore.reindex()` re-upserts rows that
  exist in SQLite but not in the collection, and `doctor` checks the pair and
  offers `--reindex`. A failed upsert used to leave only a warning, so a store
  drifted towards lexical-only recall with nothing to notice or repair it.
- `doctor` also verifies the raw-turn layer (write a turn, read it back by id)
  and cleans its probe turn afterwards. Before, "记忆链路正常" only covered
  the belief kernel while episodes, intentions and the vector index — the parts
  that fail most quietly — went unchecked.
- `RoutineStore.label(..., now=)` honours a caller-supplied time instead of
  stamping `last_confirmed_at` with the wall clock, and `observe()` compares
  pause/dormancy expiry against the observation time. A routine imported as
  `confirmed` with a past anchor no longer looks freshly confirmed, which used
  to suppress probes for a full stale window. `MergedMemory.label_routine`
  forwards `now` instead of using it only for the default anchor date.

## 2.1.2

- `今晚12点` now uses the same evening-midnight rule as `晚上12点`; a bare
  `今晚` still falls back to 23:59:59.

## 2.1.1

- `晚上12点` now resolves to midnight at the end of the named day
  (`次日 00:00`), not noon. `中午12点` stays noon; `晚上12点半` keeps the
  half-hour and rolls the date.
- Bare three-letter English weekdays are no longer date cues in free text.
  `备考 SAT` returns `None` instead of next Saturday; explicit forms such as
  `next Sat` / `on Sat` still work. Full weekday names still parse.
- Add regression coverage for both cases.

## 2.1.0

- Episode fusion no longer concatenates the two retrieval arms. Each arm is
  min-max scaled and blended (vector 1.0 / lexical 0.5); the old concatenation
  made the lexical arm unreachable whenever the vector arm filled the limit.
  `merged` recall@3 75.6% → 79.9%, `all@10` 88.0% → 93.2% on the 133-question
  LongMemEval subset. Pure RRF was measured and rejected: it loses the score
  magnitude that session aggregation relies on (recall@3 79.9% → 60.1%).
- Optional cross-encoder reranking inside the store: `EpisodeStore.search(...,
  reranker=, rerank_top=30)`, `MergedMemory(reranker=...)` and
  `MergedMemory.episodes_search(..., reranker=)`. Reranked results report
  rank-monotone scores so downstream aggregation cannot invert the order.
  With reranking: recall@3 85.5%, `all@10` 94.7%, MRR 0.925.
- Intentions now expire for real: `IntentStore.sweep()` writes `expired` back to
  rows whose grace window has passed, `select_agenda()` sweeps before reading,
  and `list(..., sweep=True)` is available. Recurring series are skipped.
- Unparsed or past due dates are no longer dropped silently:
  `_write_intentions` returns `(written, dropped)` and logs each drop,
  `write()`/`remember()` report a real `dropped_intentions` count.
- Time parsing covers hour-level offsets and more English forms: `两小时后`,
  `半小时后`, `in 2 hours`, `2 hours later`, `after 2 hours`, `half an hour`,
  `3 days later`, `after 3 days`.
- `LLMClient.chat()` accepts `thinking="enabled"|"disabled"`; the default
  (`None`) leaves the provider setting untouched. Reasoning models bill thinking
  tokens against `max_tokens`, so an undersized budget returns empty content.
- `VectorStore` (retired v1 layer) is no longer exported from `__all__`; it stays
  importable for `scripts/migrate_v1.py`.
- Evaluation harness: `--session-chars`, `--context-k`, `--assistant-chars`,
  `--workers`, `--no-thinking`, `--date-hint`, `--ids`; per-stage token
  accounting and incremental result checkpoints.

## 2.0.2

- Fix CI: add `python-dateutil` (weekly recurrence) and Windows `tzdata`
  (ZoneInfo) to runtime dependencies.
- Use one wall-clock source for `MergedMemory` defaults and `MemoryV2.observe`;
  this fixes a Windows/Python 3.10 case where a just-written belief was hidden
  by a few milliseconds of `datetime.now()` vs `time.time()` skew.
- Cap pinned categories at half the top-k budget (`max(1, k // 2)`) instead of
  letting constraints/boundaries consume every slot. Kernel `v2 native
  (pinned)` goes from 2.0% to 52.0% recall@3 on the 200/50 fixture.
- Parse explicit Chinese years (`2029年3月1日`) without dropping the year or
  applying the future rollover; `每年12月25日` is now typed as `recurring`.
- Make the MCP timeout test tolerate cold-runner imports.

## 2.0.1

- Trim the retired v1 configuration surface (`mem0`, rerank, decay, capacity
  fields); keep only LLM, embedding dimensions and the migration `data_dir`.

## 2.0.0

- **Breaking:** remove the runtime v1 pipeline (`PersonaManager`, extractor,
  formatter, file loader, rhythm, graph memory, intent extractor, similarity,
  models, temporal context, utils) and their tests/exports.
- Keep a minimal migration shim: `PersonaConfig`, `VectorStore` and
  `scripts/migrate_v1.py` for old Chroma profiles.
- Version target is Python 3.10+.

## 1.6.5

- MCP worker isolation with an enforceable 8s deadline, batch handling and
  UTF-8 stdio; one user namespace for both tool families.
- Bi-temporal belief history, `as_of` snapshots, `known_as_of`, revival,
  explicit due clearing, CAS and compare-and-delete.
- Visible backend fallback (`last_backend_warning`, doctor exit code); one
  durable store for beliefs/intentions/episodes/routines by default.
- Kernel lexical retrieval, pinned-category unification, episode search beyond
  the recent 500, evidence keys scoped per belief, safer dedup, CI and ruff
  gate.
