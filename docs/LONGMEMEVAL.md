# LongMemEval_s results

The December 2, 2026 run scored **456/500 (91.2%)**. The 488 questions outside
the configuration pilot scored **444/488 (90.98%)**. The benchmark uses the
English [LongMemEval_s dataset](https://huggingface.co/datasets/xiaowu0162/longmemeval)
and covers six question types.

[Run summary JSON](../benchmarks/longmemeval/deepseek-flash-2026-12-02.json) ·
[500 answers and per-question metrics](../benchmarks/longmemeval/deepseek-flash-2026-12-02.jsonl) ·
[Experiment runner](../scripts/eval_flash_longmemeval.py)

## Scores by question type

| Question type | Correct | Accuracy | Input tokens | Output tokens |
|---|---:|---:|---:|---:|
| Single-session assistant | 56/56 | 100% | 2,488,891 | 26,619 |
| Single-session user | 66/70 | 94.29% | 846,823 | 34,128 |
| Single-session preference | 25/30 | 83.33% | 1,498,127 | 111,027 |
| Knowledge update | 74/78 | 94.87% | 945,364 | 96,967 |
| Multi-session | 116/133 | 87.22% | 3,636,672 | 210,546 |
| Temporal reasoning | 119/133 | 89.47% | 2,891,732 | 425,805 |
| **Overall** | **456/500** | **91.20%** | **12,307,609** | **905,092** |

All 500 questions received an answer and a verdict. The benchmark contained 30
abstention questions, of which 28 were graded correct. The selected contexts
contained all marked evidence turns for 468 of the 479 questions with turn
annotations. Of the 44 incorrect answers, 35 had all marked turns visible,
seven lacked a reference session, and two were incorrect abstentions. Evidence
coverage was checked against the assembled text after retrieval.

## Published results from related systems

All columns below are reported end-to-end answer scores on LongMemEval_s.
The systems used different answering models, judge models, retrieval setups,
and prompts. The table provides context for the results.

| Question type | PersonaTrace | Mem0 Platform v3, top 50 | Supermemory, Sonnet 5.5 answer |
|---|---:|---:|---:|
| Single-session assistant | 100% | 98.2% | 98.2% |
| Single-session user | 94.29% | 98.6% | 94.3% |
| Single-session preference | 83.33% | 93.3% | 100% |
| Knowledge update | 94.87% | 93.6% | 94.9% |
| Multi-session | 87.22% | 93.2% | 88.7% |
| Temporal reasoning | 89.47% | 94.0% | 95.5% |
| **Overall** | **91.2%** | **94.8%** | **94.0%** |

PersonaTrace used DeepSeek Flash for answering and judging. The Mem0 column is
the managed platform's v3 pipeline, using its published top-50 configuration.
Supermemory used Claude Sonnet 5.5 for answering and the benchmark's
`gpt-4o-2024-08-06` judge. Supermemory reports 91.4% with another answering
model, `gpt-6.2-sol`, using that same judge.
[Mem0 results](https://github.com/mem0ai/memory-benchmarks#results) ·
[Supermemory results](https://supermemory.ai/research/runs/longmemeval/)

The clearest gaps here are preference recommendation and temporal reasoning.
Cross-session performance also trails Mem0's top-50 run. Assistant recall and
knowledge update are close in these published figures. Preference has 30
questions, so each answer changes that category by about 3.33 percentage points.

## Configuration

| Setting | Run value |
|---|---|
| Answer model | `deepseek-flash`, thinking enabled, `max` effort |
| Judge | `deepseek-flash`, thinking enabled, `high` effort, fixed yes/no rubric |
| Candidate retrieval | PersonaTrace lexical and Chroma vector fusion, depth 80 |
| Local embeddings | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` |
| Local reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, first 30 candidate exchanges |
| Context | At most 18 sessions, 16,000 characters per session, evidence-aware turn selection with dates and speakers |
| Assistant turns | Eligible in full for assistant recall and preference. Other question types use a 240-character cap per assistant turn. |
| Calculation | Exact sum/difference tool on eligible multi-session and temporal questions |
| Concurrency | 18 API question workers, CPU retrieval, 4 Torch threads |
| Answer budget | 24,576 output tokens per answer call, with a 32,768-token retry for empty output |

The pilot drew two questions per type with seed 482. Both configurations
scored 12/12. The 18-session, `max` effort configuration won the tie. Its 12
pilot predictions are included in the 500-question total. The 488-question
figure excludes them.

The runner records turns with `MergedMemory.record_turn()` and retrieves with
`MergedMemory.episodes_search()`. It passes the question type to the answer
prompt. Reference answers and marked evidence labels go to scoring and reporting.
The benchmark measures the episode retrieval and answer configuration. The
normal MCP `memory_context` path, routine exceptions, and structured
`supersedes` behavior have their own regression tests and the
[four-scenario example](../scripts/demo_correction.py).
[DeepSeek thinking settings](https://api-docs.deepseek.com/guides/thinking_mode/) ·
[LongMemEval methodology](https://github.com/xiaowu0162/LongMemEval)

## Runtime and API usage

| Scope | Requests | Input tokens | Output tokens |
|---|---:|---:|---:|
| Answering, including tool follow-ups | 747 | 12,219,524 | 834,788 |
| Judging | 500 | 88,085 | 70,304 |
| **Scored 500 questions** | **1,247** | **12,307,609** | **905,092** |
| Whole experiment, including both pilot arms and the connection check | 1,277 | 12,535,524 | 919,464 |

- **Wall time** 797.169 seconds including startup and the pilot. The phase
  following the pilot took 711.125 seconds.
- **Scored-set cache and reasoning** 2,027,392 cache-hit input tokens,
  10,280,217 cache-miss input tokens, and 849,127 reasoning tokens included in
  the output total. There were 252 calculation tool invocations.
- **Scored-set request latency** median 1.54 seconds and p95 20.71 seconds
  across successful API requests. The whole experiment recorded zero API failures.
- **Estimated cost** CNY 13.94 (USD 2.09) for the scored set and CNY 14.20
  (USD 2.13) for the whole experiment. The calculation uses provider-reported
  cache and output usage and DeepSeek's published off-peak rates at request
  start. [DeepSeek API pricing](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

## Reproduce

Run from the repository root. The frozen run used the original English
`longmemeval_s.json` from the [dataset provider](https://huggingface.co/datasets/xiaowu0162/longmemeval).
The published summary contains its SHA-256. Cache the two Sentence Transformers
models in the configuration table, or download them once with:

```bash
python -m pip install -e ".[vector,llm]"
python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('sentence-transformers/multi-qa-MiniLM-L6-cos-v1'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
```

Set `PERSONA_LLM_API_KEY` in your environment. The next command uses the
DeepSeek API for the pilot, answering, and judging. It builds missing local
Chroma vectors and writes to a new output directory.

```bash
python -m scripts.eval_flash_longmemeval --data data/longmemeval_s.json --chroma data/chroma_lme --output data/flash_reproduction
```

The runner writes settings, pilot verdicts, incremental API usage and
`questions_final.json`. The public JSONL contains generated answers, verdicts,
evidence coverage, timings, and usage split by answer and judge. Join dataset
references by `question_id` to run an independent judge.

## Earlier measurements

The original 500-question run scored **423/500 (84.6%)**. A later published
summary of **431/500 (86.2%)** retained 470 results and replaced 30 preference
answers with rerun and rejudged results. That summary had 18/30 preference,
105/133 multi-session, 67/78 knowledge update, and 119/133 temporal reasoning.
The December run changed the answer and judge settings as well as context
assembly. The difference measures the complete evaluated configurations.

In an offline 30-question comparison on the normal `build_context()` path,
enabling the MiniLM Chroma arm increased evidence-session hits from 22 to 25 and
direct hits on at least one marked turn from 12 to 16. The local median query
time with the existing index increased from 17.4 ms to 586.1 ms. This comparison
used the same question times and result budget in both arms and ran without a
cross-encoder.

The [200-belief regression fixture](LOCAL_EVAL.md) tracks local ranking changes
in CI. The external result uses the English episode benchmark above.
