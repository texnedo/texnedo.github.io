---
title: 'QA MCP: can better code search make an agent cheaper?'
date: '2026-12-27'
summary: An experiment in helping coding agents find relevant code and answer questions with fewer tokens.
tags: [AI agents, Code search, MCP]
---

Agents are already quite good at navigating codebases with ordinary tools: text search, file reads, and a few iterations to trace the logic. So I started with a question: what if I gave an agent a better way to find its starting points?

I knew tools for this existed. I wanted to build one myself, learn retrieval-augmented generation (RAG), experiment with embeddings and static analysis, and understand where the difficult parts actually were. That became [qa_code_scanner_mcp](https://github.com/texnedo/qa_code_scanner_mcp).

Initially, I had no clear target. I would index a repository, try some queries, and judge whether the results looked useful. Once the basic features worked, that stopped being enough. Improving answer quality was difficult against an already capable agent. So I chose a more specific goal: **answer the same code questions with fewer tokens, while preserving correctness and completeness.**

## What I built

The system scans a repository, builds local indexes, and exposes search through a FastAPI service and a Model Context Protocol (MCP) stdio proxy. The agent still investigates the code and writes the answer.

The main pieces are:

- **Source chunks.** Python AST parsing preserves functions, classes, qualified names, and source ranges. Other supported languages use tree-sitter where available. Long definitions are split into smaller windows, retaining their owning symbol. Specialized extractors also capture dependencies, entry points, API schemas, configuration, and I/O signals.
- **Hybrid retrieval.** I initially thought about TF-IDF, then used BM25 for lexical search alongside dense search with `BAAI/bge-m3` and normalized vectors in FAISS. This combines exact terms with semantic matches. Paths, signatures, docstrings, and source give the embeddings context. Code and cards have separate indexes. Early model choices came from inspecting retrieval results; proper benchmarking came later.
- **Precomputed relationships.** Joern Code Property Graphs produce function, call-edge, and bounded multi-hop path cards. Python AST analysis adds import and imported-symbol relationships. The idea is to precompute some navigation the agent would otherwise reconstruct. These are static approximations, with resolution and coverage limits.
- **Optional LLM summaries.** Smaller GPT models hosted on Azure summarize bounded bundles of extracted facts into searchable flow cards. Cards retain source references and fact IDs. I also tested deterministic-only card variants to study the system without generated summaries.

For the Transformers snapshot used in the December 6 run, the two indexes contain **379,043 records: 164,018 code/window records and 215,025 deterministic cards**. The code count includes 158,337 original records plus 5,681 additional dense windows from the [R1-B source-window work][source-windows]. These are indexed units, not distinct functions. Older experiments below used earlier code-index variants.

```mermaid
flowchart TD
    Repo[Repository] --> Scan[Source chunks and static facts]
    Repo --> Relations[AST imports and Joern call relationships]
    Scan --> Summaries[Optional LLM summary cards]
    Scan --> Indexes[Separate code and card indexes]
    Relations --> Indexes
    Summaries --> Indexes
    Indexes --> Search[BGE-M3 / FAISS and BM25 retrieval]
    Query[Agent query and optional subqueries] --> Search
    Search --> Select[Fusion, ranking, and bounded selection]
    Select --> MCP[Compact source pointers through MCP]
    MCP --> Read[Agent reads and verifies source]
    Repo --> Read
    Read --> Answer[Answer]
```

## Where it became a selection problem

Adding more searchable information is easy compared with deciding what to return. A large response may contain the right evidence and still make the agent more expensive by expanding its context and sending it down unnecessary paths.

This started looking familiar from recommendation systems: retrieve a broad candidate pool, rank it, then select what fits the budget. Here, there is another step: the agent must acquire and understand the relevant source.

I implemented a file-oriented *manifest*: the original query and optional focused subqueries retrieve code and cards, then reciprocal-rank fusion combines their rankings into a bounded file list. This selection mode is separate from whether retrieval runs before the agent starts or through a live MCP call.

I experimented with snippets, verbose JSON, and increasingly compact responses. The current development setup returns scored file/function pointers with verified source ranges. Its slim interface exposes just `query`, optional `subqueries`, and a file limit; repository and ranking settings stay in the server profile.

There are several competing limits: candidates admitted per file, symbols displayed per file, and the final response budget. I tried different allocations, graph supplements, source windows, definition deduplication, and ranking approaches, including a separate LLM ranking/handoff stage and local query-code reranking. Returning more files cannot recover an important helper discarded earlier inside an already returned file.

## Making the experiments useful

I used strong models to help draft questions, then checked references and expected behavior against pinned source. Recent work focuses on the [Hugging Face Transformers repository](https://github.com/huggingface/transformers), following earlier experiments with repositories such as RecAI. The concrete example below uses source commit `07338b6c74a578868368e6e549dea83414e4b8cb`.

The questions go beyond “where is this function?” They ask about debugging scenarios and interactions across modules: attention and masking, generation and caching, Trainer callbacks, cancellation, or multimodal inputs. A main Transformers benchmark uses **12 questions × 3 repeats**, with fresh sessions and the same model settings and source snapshot across conditions. A shell/MCP comparison therefore has 72 sessions.

One example from the [recent investigation question bank][questions] concerns custom attention: a registered Llama attention backend runs and passes shape checks, yet changing a future token changes earlier logits. Eager attention preserves the prefix. The task is to trace registration, mask construction, and attention execution, repair the additive-mask integration, and propose padding and cached-decoding checks. The Trainer example below shows another complete debugging task.

I compared ordinary CLI research with preloaded retrieval, one agent-authored query, bounded repeated queries, and optional MCP use. Most recent runs use Luna at low reasoning effort because I wanted to see whether a cheaper model could become cheaper still. Earlier experiments also included stronger models.

One surprise was that making MCP available did not guarantee use. Some optional runs made zero calls. I had to distinguish tool discovery and invocation problems from an agent choosing ordinary search; a running MCP server alone proves very little.

The runner records prompts, configurations, source commits, model usage, tool calls, queries, exact responses, trace IDs, source-reading commands, and answers. Jobs check source access before starting and stop at token/time limits. Failed attempts are kept separate. Frozen retrieval replays let me test selection changes without rerunning answer agents.

Quality is checked through source-backed answer requirements and citation coverage, rather than similarity to reference wording. Those are different measures: citing the right file does not prove the explanation is correct. Later reviews mask condition labels and are sealed before token comparisons, but remain AI-assisted controller reviews, not independent human validation. Reference annotations have also needed corrections.

I track total and uncached tokens separately, alongside estimated cost, commands, and source reads. Fewer total tokens need not mean a lower bill: cached input, uncached input, output, and extra turns have different costs.

## One debugging question, end to end

Here is the original Trainer task given to the agent in the December 6 run:

> A custom WrappedClassifier still trains, but evaluate never invokes compute_metrics. predict returns predictions with label_ids=None. Diagnose the supplied setup rather than assuming the callback is unregistered.
>
> The ordinary torch Dataset yields fixed-length dictionaries with input_ids, attention_mask, integer class target targets, and an integer trace_id used only for logging. The model has the exact signature:
> ```python
> def forward(self, input_ids, attention_mask=None, targets=None):
>     # Returns a dict with scalar loss and [batch, classes] logits.
>     # It computes loss from targets whenever targets is supplied,
>     # in both training and evaluation modes.
>     ...
> ```
> The class is named WrappedClassifier and is not a PEFT model. Use the built-in Trainer and default_data_collator. TrainingArguments has remove_unused_columns=True, label_names=None, prediction_loss_only=False, batch_eval_metrics=False, label_smoothing_factor=0.0. No custom loss function or return_loss input is supplied. compute_metrics is a valid supplied callback.
>
> Both evaluation calls explicitly use ignore_keys=["loss"]:
> ```python
> trainer.evaluate(ignore_keys=["loss"])
> trainer.predict(eval_dataset, ignore_keys=["loss"])
> ```
> This keeps the model's auxiliary scalar loss out of prediction payloads even on an unrecognized-label path. Assume ordinary single-process execution without integration or model-output errors.
>
> Explain why targets can reach the model and training can succeed while evaluation labels are absent. Identify the smallest configuration correction and show why disabling column removal alone would not restore metrics. Specify assertions for a regression that follows the target from the dataset to the metric callback.

The agent then generated the following search query and made a slim MCP request. The keyword list is its retrieval query; the task above supplies the debugging context. The proxy binds the repository and retrieval settings and forwards the request to the HTTP `/query` API:

```json
{
  "query": "Trainer remove_unused_columns label_names default_data_collator evaluation prediction label_ids compute_metrics model forward targets unrecognized label names ignore_keys loss",
  "limit": 8
}
```

Here, `limit` means files, not individual pointers. The saved query's funnel was:

| Stage | Count |
| --- | --- |
| Indexed corpus | 164,018 code/window records + 215,025 cards = **379,043** |
| Dense and BM25 retrieval | Top 200 dense + top 200 BM25 hits **per index**, 800 list entries before overlap removal |
| Distinct candidates within each index | **354 code + 396 cards = 750 records** |
| Hybrid ranking and source admission | **50 code + 50 cards = 100 records**, with per-file caps of 4 code / 2 cards |
| File aggregation and rank fusion | **63 distinct files** |
| Final delivery | **8 files, 18 symbol pointers, 1,726 UTF-8 bytes** |

This is top-K retrieval and bounded selection, not a global cosine-threshold filter. Cosine similarity ranks the dense branch; BM25 supplies separate lexical hits. This run blends their normalized scores at 0.7/0.3 within each index, then uses reciprocal-rank fusion for file selection. The optional graph supplement added no pointers in this call.

The stage counts come from a diagnostic replay of the exact saved request, with its delivered payload verified against the original. They describe finite candidate pools, not 750 independently validated relevant results.

The API returns pointer text, which MCP delivers in this compact V3 format. Below are the **first two files of the eight-file response**, with whitespace added; the status fields describe the full response:

```json
{
  "format": "pointers-v3",
  "files": [
    ["src/transformers/trainer.py", [
      ["Trainer.", {"rrf": [
        ["_remove_unused_columns", "dg", 0.031025, "1182:1215"],
        ["prediction_step", "bd", 0.016393, "3088:3195"],
        ["predict", "bd", 0.016129, "3027:3086"],
        ["__init__", "bd", 0.015625, "371:644"]
      ]}]
    ]],
    ["src/transformers/trainer_utils.py", [
      ["RemoveColumnsCollator.", {"rrf": [
        ["_remove_columns", "dg", 0.031054, "997:1011"],
        ["__init__", "d", 0.013514, "982:995"]
      ]}],
      [null, {"rrf": [["EvalPrediction", "bd", 0.015873, "210:244"]]}]
    ]]
  ],
  "returned_files": 8,
  "more_files": true,
  "response_truncated": false
}
```

Each pointer stores `[name, retrieval origins, score, line range]`; the enclosing group supplies the parent name. `b` means BM25, `d` dense retrieval, and `g` Joern function-card origin. The `rrf` values are rank-fusion scores, not cosine values or confidence probabilities. `more_files=true` means eligible files remain in the admitted pool; it does not imply exhaustive repository coverage.

This example also exposes the selection problem: [11 of the 13 annotated helper names][dec-diagnosis] appeared in raw retrieval, but only three survived admission and reached delivery. The agent could still recover through source reads: its final answer met all five assessed requirements, but the pair's estimated model cost was **14.4% higher than shell**.

## What the results say so far

Some questions do show substantial savings against bare CLI search. In [one deterministic-card Luna evaluation][no-llm-report], the paired median changes were as follows. Negative means fewer tokens.

| Scope | Total tokens | Uncached tokens |
| --- | ---: | ---: |
| Attention/mask dispatch, three repeats | −44.5% | −51.9% |
| Continuous batching, three repeats | −37.0% | −20.6% |
| All 12 questions, 36 matched pairs | +4.2% | +2.5% |

All three attention MCP answers received full correctness scores; both conditions did so for batching. Across the full benchmark, however, some answers lost required details. The savings are task-specific; I cannot yet claim that MCP preserves quality overall.

The [latest live four-question pilot, on December 6][dec-pilot], was also more expensive overall: **7.1% higher aggregate estimated model cost**. That uses fixed benchmark rates, excluding indexing and hosting, rather than an invoice. It is a small pilot, but it captures the current state: promising individual cases, no dependable overall win.

## What I am researching now

The traces helped turn a vague “RAG is not helping” into more specific problems. Useful candidates can disappear under per-file caps. A correct function pointer can lead to a read that misses the decisive branch. Extra turns and cache behavior can outweigh a smaller response.

In the December 23 offline experiments, I delayed admission until matched windows were grouped under verified definitions and compared inherited ranks with a query-code reranker. The tested reranker did not outperform the cheaper approach; expanding top-file allocations could also trim useful pointers from other files. These are selection diagnostics, not measured answer-token savings.

The next step is to assemble pointers against the actual shared response budget, preserve complementary evidence, and measure whether better source acquisition reduces navigation. Fresh tasks and repository holdouts are still needed. The familiar Transformers questions are now development data.

For me, the main outcome has been learning how to approach an AI-assisted project like this. I started without knowing many of the techniques I eventually used. With a few weekend hours, it is easy to keep adding features. Defining a target, building the measurement setup, and keeping bounded automated research loops inspectable made the work much more focused. Now each change has a question to answer: did it make the agent cheaper while keeping the explanation complete?

[no-llm-report]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/research/LUNA_NO_LLM_BASELINE_20261031_REPORT.md
[dec-pilot]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/benchmark_results/code_rag/luna-more-results-20261206/report.md
[source-windows]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/research/R1B_SOURCE_WINDOWS_20261101_REPORT.md
[questions]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/benchmarks/code_rag/transformers_deep_navigation_20261206/questions.jsonl
[dec-diagnosis]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/research/LUNA_MORE_RESULTS_20261206_DIAGNOSIS.md
