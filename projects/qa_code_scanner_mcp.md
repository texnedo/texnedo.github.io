---
title: 'QA MCP: can better code search make an agent cheaper?'
date: '2026-12-27'
summary: An experiment in helping coding agents find relevant code and answer questions with fewer tokens.
tags: [AI agents, Code search, MCP]
---

I started `qa_code_scanner_mcp` to learn how [RAG][rag] works on a codebase and how a coding agent can use that search through [MCP][mcp]. Agents already navigate code well with text search and file reads. Building my own tool gave me a way to see what embeddings and static analysis could add. [Project repository](https://github.com/texnedo/qa_code_scanner_mcp)

At first, it was unclear what to optimize or how to measure progress. The routine was to index a repository, try a few queries, and judge whether the results looked useful. Once the retrieval pipeline worked, ordinary search and file reads still gave the agent a strong baseline for answer quality. I chose **token use per code investigation question** as the primary metric. The goal was to bring it down while keeping answers correct and complete.

In one [Hugging Face Transformers repo](https://github.com/huggingface/transformers) benchmark, the agent used substantially fewer tokens with MCP on some tasks. Across all 36 matched pairs in that benchmark, the median change in total token use was a small increase.

## The retrieval pipeline

The system scans a repository, builds local indexes, and exposes search through a FastAPI service and an MCP stdio proxy. The agent still investigates the code and writes the answer.

The main pieces are:

- **Source chunks.** Python AST parsing preserves functions, classes, qualified names, and source ranges. Other supported languages use tree-sitter where available. Long definitions are split into smaller windows, retaining their owning symbol. Specialized extractors also capture dependencies, entry points, API schemas, configuration, and I/O signals.
- **Hybrid retrieval.** BM25 replaced the initial TF-IDF idea for lexical search, alongside dense search with `BAAI/bge-m3` and normalized vectors in FAISS. Paths, signatures, docstrings, and source provide context for semantic matches, while BM25 preserves exact-term matches. Code and cards have separate indexes. Early model choices came from inspecting retrieval results; proper benchmarking came later.
- **Precomputed relationships.** Joern Code Property Graphs produce function, call-edge, and bounded multi-hop path cards. Python AST analysis adds import and imported-symbol relationships, precomputing some navigation the agent would otherwise reconstruct. These are static approximations, with resolution and coverage limits.
- **Optional LLM summaries.** Smaller GPT models hosted on Azure (Foundry) summarize bounded bundles of extracted facts into searchable flow cards, retaining source references and fact IDs. Deterministic-only card variants provide a comparison without generated summaries.

For the Transformers snapshot used in the December 6 run, the two indexes contain **379,043 records: 164,018 code/window records and 215,025 deterministic cards**. The code count includes 158,337 original records plus 5,681 additional dense windows from the [R1-B source-window work][source-windows]. These are indexed units (code chunks or text blocks etc.), not distinct functions. Older experiments below used earlier code-index variants.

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

The problem started looking familiar from recommendation systems: retrieve a broad candidate pool, rank it, then select what fits the budget. Here, the agent must also read and understand the relevant source.

A file-oriented *manifest* handles this selection: the original query and optional focused subqueries retrieve code and cards, then reciprocal-rank fusion combines their rankings into a bounded file list. The same selection can support preloaded context or a live MCP call.

Experiments with snippets and verbose JSON led to compact, scored file/function pointers with verified source ranges. The current slim interface exposes just `query`, optional `subqueries`, and a file limit; repository and ranking settings stay in the server profile.

Several limits compete: candidates admitted per file, symbols displayed per file, and the final response budget. Experiments have varied these allocations, graph supplements, source windows, and definition deduplication, alongside a separate LLM ranking/handoff stage and local query-code reranking. A larger file limit cannot recover a useful helper discarded earlier within a returned file.

## Making the experiments useful

Strong models helped draft the benchmark questions; references and expected behavior were then checked against pinned source. Recent work focuses on the [Hugging Face Transformers](https://github.com/huggingface/transformers), following earlier experiments with repositories such as RecAI.

The questions go beyond “where is this function?” They ask about debugging scenarios and interactions across modules: attention and masking, generation and caching, Trainer callbacks, cancellation, or multimodal inputs. A main Transformers benchmark uses **12 questions × 3 repeats**, with fresh sessions and the same model settings and source snapshot across conditions. A shell/MCP comparison therefore has 72 sessions.

One task in the [recent investigation bank][questions] concerns a custom Llama attention backend that passes shape checks but lets future tokens affect earlier logits. Eager attention preserves the prefix. The investigation must connect registration, mask construction, and execution, then propose a repair and padding/cache regression checks. The Trainer example below shows another complete debugging task.

The comparison includes ordinary CLI research, preloaded retrieval, one agent-authored query, bounded repeated queries, and optional MCP use. Most recent runs use Luna at low reasoning effort, testing whether a cheaper model can become cheaper still. Earlier experiments also included stronger models.

One surprise was that making MCP available did not guarantee use. Some optional runs made zero calls, which required checking tool discovery and invocation before attributing the choice to the agent. A running MCP server alone proves very little.

The runner records prompts, configurations, source commits, token usage, tool calls, exact responses, trace IDs, source-reading commands, and answers. Jobs check source access before starting and stop at token/time limits; failed attempts are kept separate. Frozen retrieval replays allow selection changes to be studied without rerunning answer agents.

Quality checks cover source-backed answer requirements and citations. Citing the right file does not prove the explanation is correct. Later reviews mask condition labels and are sealed before token comparisons, but remain AI-assisted controller reviews rather than independent human validation. Reference annotations have also needed corrections.

Usage reports separate total tokens (input + output) from uncached tokens (uncached input + output), alongside estimated cost, commands, and source reads. Different rates for cached input, uncached input, and output mean that fewer total tokens need not produce a lower bill.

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

### What a correct answer should establish

The expected answer separates **inputs accepted by the model** from **labels recognized by Trainer**.

1. **Input filtering preserves `targets`.** For this torch Dataset, [`_get_dataloader`][tf-dataloader] wraps the collator. The [forward-signature columns][tf-signature-columns] and [`RemoveColumnsCollator`][tf-remove-columns] retain `targets` and remove `trace_id`. The [default collator][tf-default-collator] keeps `targets` under that name; only `label` and `label_ids` receive special renaming.
2. **Label discovery still returns an empty list.** [Trainer initialization][tf-label-setup] uses [`find_labels`][tf-find-labels], which looks for parameters containing `label` in this model's signature. `targets` does not qualify, so `trainer.label_names == []`.
3. **Successful training does not imply evaluation labels exist.** [`compute_loss`][tf-compute-loss] can use the model-returned loss. In [`prediction_step`][tf-prediction-step], empty `label_names` makes `has_labels` false. The separate [`can_return_loss`][tf-can-return-loss] check is also false for this signature. Labels remain `None`; `ignore_keys=["loss"]` keeps the auxiliary loss out of the prediction payload.
4. **The metrics gate explains the symptom.** The [evaluation loop][tf-metrics-gate] requires both accumulated predictions and labels before calling `compute_metrics`. Predictions alone are insufficient.
5. **The correction and regression must follow the same contract.** Set `TrainingArguments(label_names=["targets"])` before constructing Trainer. Disabling column removal alone cannot repair label discovery. Check that collation retains `targets`, removes `trace_id`, and that prediction returns the dataset targets as `label_ids` and passes them to the metric callback. These are expected assertions, not claims of executed tests.

### The query and response

To investigate that task, the agent generated this search query. The MCP proxy binds the repository and retrieval settings and forwards the request to the HTTP `/query` API:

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

Cosine similarity ranks the dense branch; BM25 supplies separate lexical hits. This path retrieves the top K from each branch, without a global cosine cutoff. The run blends their normalized scores at 0.7/0.3 within each index, then uses reciprocal-rank fusion for file selection. The optional graph supplement added no pointers in this call.

These stage counts come from a diagnostic replay of the exact saved request, with the delivered payload verified against the original. The 750 candidates are retrieved hits; their relevance has not been individually established.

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

Each pointer stores `[name, retrieval origins, score, line range]`; the enclosing group supplies the parent name. `b` means BM25, `d` dense retrieval, and `g` Joern function-card origin. The `rrf` values are rank-fusion scores. `more_files=true` signals eligible files left in the admitted pool, whose coverage remains bounded by retrieval and admission.

### What MCP covered

The full response included **two of the four annotated source files and three of the thirteen annotated helper names**:

| Pinned source | Delivered pointers matching the annotated helpers |
| --- | --- |
| [`trainer.py`][tf-trainer] | `Trainer.__init__`, `Trainer.prediction_step` |
| [`trainer_utils.py`][tf-remove-columns] | `RemoveColumnsCollator._remove_columns` |
| [`utils/generic.py`][tf-find-labels] | None: no pointers to `find_labels` or `can_return_loss` |
| [`data/data_collator.py`][tf-default-collator] | None |

The other six returned files were test/example files and `modeling_utils.py`. [Eleven of the thirteen annotated helpers][dec-diagnosis] were present in raw retrieval, but only three survived admission; the two label-discovery helpers were absent from the finite raw pools. Those counts measure coverage of known annotations, not complete semantic recall or precision.

MCP supplied useful entry points, but an agent still had to connect input filtering, label discovery, and callback gating. A pointer to the right file did not necessarily expose the required helper within it.

### How the agent used it

1. **One optional MCP call came first.** The agent requested eight files, received the response above, and made no follow-up MCP query despite `more_files=true`.
2. **The first source command used returned locations.** It printed ranges for Trainer initialization, `_remove_unused_columns`, [`prediction_step`][tf-prediction-step], `predict`, and `RemoveColumnsCollator`. This was a concrete use of the pointers, although the torch Dataset route needed the collator wrapper rather than the separate datasets.Dataset column-removal branch.
3. **Ordinary search filled the gaps.** A later command included `rg -n "def find_labels" src/transformers`; subsequent reads opened [`utils/generic.py`][tf-find-labels] and the [default collator][tf-default-collator], neither of which appeared in the MCP file list. Other reads inspected signature columns and the metrics gate.
4. **Some reads needed correction.** The agent printed `data_collator.py:700–770` before reading the relevant `122–158` range. A search found `compute_loss` at line 2077, but the accompanying read targeted `3770–3855`; the next command corrected that location. Even then, its `2077–2145` slice stopped before the [model-returned-loss assignment at line 2150][tf-compute-loss].

These commands show source acquisition, not proof that every printed line informed the answer. They do show where a useful initial pointer response coexisted with extra navigation.

### Final answer, quality, and cost

The final answer opened with the right distinction:

> `targets` is preserved and reaches `forward`, but it is not recognized as a label by Trainer.

It then explained empty `label_names`, the prediction/metrics gates, the explicit `label_names=["targets"]` correction, and proposed regression assertions. The saved source-assisted controller review marked **all five requirements met, correctness 3/3, and no critical error**. The shell answer also met all five requirements. This was not independent validation, and the agent did not execute the proposed regression tests.

For this single matched pair, the [recorded comparison][dec-pilot] was:

| Measure | Shell | MCP plus shell |
| --- | ---: | ---: |
| Source commands | 3 | 6 |
| Session model requests | 4 | 8 |
| Total tokens | 70,349 | 165,875 |
| Uncached tokens | 34,893 | 29,811 |
| Estimated model cost | $0.00911 | $0.01042 |

MCP reached a complete answer, but estimated cost was **14.4% higher**. Lower uncached usage did not offset the additional cached history and output. This case separates three questions that are easy to conflate: did retrieval expose useful evidence, did the agent produce a correct answer, and did the overall workflow become cheaper?

## A workflow question that used fewer tokens

Continuous batching provides a contrasting case from an [earlier Luna benchmark][no-llm-report]. The original [workflow question][workflow-questions], with the shared answer-format instructions omitted, was:

> Trace one request through synchronous continuous batching with the FIFO scheduler and no tensor parallelism, from ContinuousBatchingManager.add_request to delivered outputs and released request cache ownership. Explain RequestState, input/waiting/active queues, admission and capacity checks, batch tensors, model execution/sampling, token/state updates and OutputRouter delivery. Compare normal completion and cancellation, and distinguish block ownership release from reusable prefix-cache retention. Async double-buffering and other scheduler policies are outside scope.

A complete answer connects [request ingress][tf-batching-api], [FIFO scheduling][tf-batching-scheduler], batch/model execution and output routing, then explains [cache ownership release][tf-batching-cache] on completion or cancellation. Released request ownership does not mean every block immediately becomes free: completed prefix blocks can remain cached for reuse.

This experiment used the older C3 pointer format and one required agent-authored MCP call before source reads. It is a different setup from the later optional-MCP Trainer case. All six answers across three matched pairs met the five assessed requirements and received **3/3 correctness** in the saved source-assisted review.

| Repeat | Shell total tokens | MCP total tokens | Total change | Uncached change |
| --- | ---: | ---: | ---: | ---: |
| 1 | 278,277 | 175,272 | −37.0% | −18.5% |
| 2 | 316,433 | 188,387 | −40.5% | −20.6% |
| 3 | 168,021 | 214,194 | +27.5% | −21.8% |
| **Paired median** | — | — | **−37.0%** | **−20.6%** |

In the first two pairs, source commands fell from seven to four and five respectively; the third pair used five in each condition. That is consistent with less navigation, although command count alone cannot explain token usage. The third repeat still spent more total tokens despite a correct answer and lower uncached usage. Three repeats of a familiar question show a task-specific opportunity, not a dependable general saving.

## What the results say so far

Some questions show substantial savings against bare CLI search. In [one deterministic-card Luna evaluation][no-llm-report], the paired median changes were as follows. Negative means fewer tokens.

| Scope | Total tokens | Uncached tokens |
| --- | ---: | ---: |
| Attention/mask dispatch, three repeats | −44.5% | −51.9% |
| Continuous batching, three repeats | −37.0% | −20.6% |
| All 12 questions, 36 matched pairs | +4.2% | +2.5% |

All three attention MCP answers received full correctness scores; both conditions did so for batching. Across the full benchmark, some MCP answers lost details present in their shell counterparts. Those task-specific savings have not established consistent gains at preserved quality.

The [latest live four-question pilot, on December 6][dec-pilot], was also more expensive overall: **7.1% higher aggregate estimated model cost**. That uses fixed benchmark rates, excluding indexing and hosting, rather than an invoice. It is a small pilot, but it captures the current state: promising individual cases, no dependable overall win.

## Development setup

Development started on a `Standard_D16ds_v5` compute instance in [Azure ML][azure-ml]. The built-in VS Code integration made it a convenient place to get going, but the cost became hard to justify for routine development.

The planned setup separates coding and agent work onto a customized `Standard_B4as_v2` dev VM, with a GPU-enabled VM started on demand for embedding models. Azure ML would be reserved for training jobs.

VS Code Remote SSH with the Codex CLI running on the remote box has already proved convenient: the editor stays local, while the project, tools, and agents run together on the VM.

## What comes next

The traces helped turn a vague “RAG is not helping” into more specific problems. Useful candidates can disappear under per-file caps. A correct function pointer can lead to a read that misses the decisive branch. Extra turns and cache behavior can outweigh a smaller response.

The December 23 offline experiments delayed admission until matched windows were grouped under verified definitions, then compared inherited ranks with a small general-purpose query-code cross-encoder. That reranker did not outperform the cheaper approach. Expanding top-file allocations could also trim useful pointers from other files. These are selection diagnostics; their impact on answer-token usage remains unmeasured.

The next step is to assemble pointers against the actual shared response budget, preserve complementary evidence, and measure whether better source acquisition reduces navigation. Fresh tasks and repository holdouts are still needed. The familiar Transformers questions are now development data.

For me, the main outcome has been learning how to approach an AI-assisted project like this. Many of these techniques were unfamiliar at the start. With a few weekend hours available, adding another feature was often easier than deciding what to measure. Defining a target, building the benchmark, and keeping automated research loops bounded and inspectable gave those sessions a clearer purpose. The question for each change is now concrete: does it make the agent cheaper while keeping the explanation complete?

[no-llm-report]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/research/LUNA_NO_LLM_BASELINE_20261031_REPORT.md
[dec-pilot]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/benchmark_results/code_rag/luna-more-results-20261206/report.md
[source-windows]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/research/R1B_SOURCE_WINDOWS_20261101_REPORT.md
[questions]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/benchmarks/code_rag/transformers_deep_navigation_20261206/questions.jsonl
[dec-diagnosis]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/research/LUNA_MORE_RESULTS_20261206_DIAGNOSIS.md
[rag]: https://en.wikipedia.org/wiki/Retrieval-augmented_generation
[mcp]: https://en.wikipedia.org/wiki/Model_Context_Protocol
[azure-ml]: https://en.wikipedia.org/wiki/Microsoft_Azure#Azure_AI
[tf-trainer]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/trainer.py
[tf-dataloader]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/trainer.py#L1003-L1007
[tf-signature-columns]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/trainer.py#L1166-L1180
[tf-remove-columns]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/trainer_utils.py#L997-L1015
[tf-default-collator]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/data/data_collator.py#L122-L155
[tf-label-setup]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/trainer.py#L518-L521
[tf-find-labels]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/utils/generic.py#L635-L648
[tf-compute-loss]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/trainer.py#L2108-L2150
[tf-prediction-step]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/trainer.py#L3118-L3195
[tf-can-return-loss]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/utils/generic.py#L619-L632
[tf-metrics-gate]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/trainer.py#L2976-L2987
[workflow-questions]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/benchmarks/code_rag/transformers_v2/questions.jsonl
[tf-batching-api]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/generation/continuous_batching/continuous_api.py
[tf-batching-scheduler]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/generation/continuous_batching/scheduler.py
[tf-batching-cache]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/generation/continuous_batching/cache.py
