---
title: 'QA MCP: can better code search make an agent cheaper?'
date: '2026-12-27'
summary: An experiment in helping coding agents find relevant code and answer questions with fewer tokens.
tags: [AI agents, Code search, MCP]
---

I started `qa_code_scanner_mcp` as a learning project to experiment with [RAG][rag], embeddings, and static analysis for code search. The tool exposes that search to coding agents through the [MCP][mcp]. Agents already navigate code well with text search and file reads. Building my own tool gave me a way to see what precomputed indexes and relationships could add. [Project repository](https://github.com/texnedo/qa_code_scanner_mcp) (*will be published soon*).

At first, progress meant indexing a repository, trying queries, and judging whether the results looked useful. Once the pipeline worked, that stopped being enough and I thought what should be the right metric to optimize for this task. The target became **lower token use per code investigation, while keeping the answer correct and complete**.

So far, results are mixed. Some investigations use fewer tokens with MCP; others show little change or become more expensive. The interesting part is understanding when retrieval replaces navigation and when it simply adds another step.

## The retrieval pipeline

The system scans a repository, builds local indexes, and exposes search through a FastAPI service and an MCP stdio proxy. Its main pieces are:

- **Source chunks.** Python [AST](https://docs.python.org/3/library/ast.html) and [tree-sitter](https://github.com/tree-sitter/py-tree-sitter) parsing preserve code structure and source ranges. Long definitions become smaller windows. Specialized extractors also capture configuration, dependencies, entry points, and I/O signals.
- **Hybrid search.** [BM25](https://www.geeksforgeeks.org/nlp/what-is-bm25-best-matching-25-algorithm/) handles lexical matches alongside [`BAAI/bge-m3` embeddings](https://huggingface.co/BAAI/bge-m3) in [FAISS](https://github.com/facebookresearch/faiss). Paths, signatures, docstrings, and source provide retrieval context. Code and cards have separate indexes.
- **Precomputed relationships.** [Joern](https://python-joern.readthedocs.io/en/dev/) produces function, call-edge, and bounded call-path cards; Python analysis adds import and symbol relationships. These static approximations help navigation but have coverage limits.
- **Optional LLM summaries.** Smaller GPT models hosted on [Azure Foundry](https://ai.azure.com/) turn extracted facts into searchable flow cards with source references. Deterministic-only variants allow experiments without generated summaries.

The [Transformers](https://github.com/huggingface/transformers) index used in the example below contains **379,043 records: 164,018 code/window records and 215,025 deterministic cards**. These are indexed units, not distinct functions.

```mermaid
flowchart TD
    Repo[Repository] --> Scan[Source chunks and static facts]
    Repo --> Relations[AST imports and Joern relationships]
    Scan --> Summaries[Optional LLM cards]
    Scan --> Indexes[Code and card indexes]
    Relations --> Indexes
    Summaries --> Indexes
    Indexes --> Search[Dense and BM25 retrieval]
    Agent[Agent query] --> Search
    Search --> Select[Ranking and budgeted selection]
    Select --> MCP[File and symbol pointers through MCP]
    MCP --> Read[Agent reads source and answers]
    Repo --> Read
```

## Selecting useful context

Adding searchable information is easier than deciding what to return. This started looking familiar from recommendation systems: retrieve candidates broadly, rank them, and select what fits the budget.

Experiments with snippets and verbose JSON led to compact file/function pointers with source ranges. The agent supplies a query, optional subqueries, and a file limit. Candidate depth, per-file caps, and response size determine what reaches its context.

Different source windows, graph supplements, definition grouping, and rerankers have all been tried. More candidates do not automatically help: a useful helper can disappear during selection, or extra pointers can send the agent through unnecessary files.

Also tested multiple ranking approaches including some simple model, but so far complicated approaches it didn't bring more promising results against ranking based on fused [RRF](https://www.elastic.co/what-is/reciprocal-rank-fusion) scores coming from BM25, [embedding similarity](https://en.wikipedia.org/wiki/Cosine_similarity) etc. 

## The agent setup mattered too

A working tool did not guarantee use. In some [optional runs][unused-mcp], agents answered entirely through shell commands and never called MCP. Those runs could not tell us whether the retrieved context would have helped.

The experiments explored several [interaction setups][agent-setups]:

- **Preloaded retrieval.** Query the index before starting the agent and inject selected context, including file/symbol manifests. This removes tool adoption as a prerequisite for testing the supplied context.
- **A required live call.** Let the agent write its query, but require a call to exercise the retrieval workflow.
- **Optional live calls.** Let the agent choose whether and when MCP is useful, alongside ordinary CLI research. This is the intended usage.

A manifest describes the selected retrieval packet; it can be preloaded or returned by a live call. The call policy is a separate choice.

The [guidance evolved][tool-guidance] to connect accurate, complete answers and lower token use with the tool's capabilities, when it might replace broad search, and its actual invocation syntax. Later optional runs did use MCP, including the example below. That shows adoption, without establishing that prompting alone caused savings. The optional live MCP call is obviously is most natural way for agents to interact with RAG and this what I am planning to use for the further experiments. 

Follow-ups needed care too. The [`more_files` signal][result-widening] indicates additional admitted files; the agent can refine the query or raise the file limit. This is widening, not cursor pagination: it reruns selection within the response budget and may repeat or change earlier results. No agent made a follow-up call in the optional-call pilot used below, so it did not measure the efficiency benefit of widening.

## Making the experiments useful

Questions drafted with strong models are checked against repository source. Recent work focuses on [Hugging Face Transformers](https://github.com/huggingface/transformers), following earlier experiments with repositories such as [RecAI](https://github.com/microsoft/recai). The tasks ask about debugging scenarios and interactions across modules, beyond locating a named function. This is in general where I think RAGs and other tools for agents could bring the most value.

The workflow of interest lets the agent decide whether and when to use MCP. In the example below, it could make **zero to three live calls**, with no preloaded retrieval context. Recent comparisons use **Luna at low reasoning effort**, with fresh sessions and the same task, source, and model settings in both conditions.

The runner records queries, responses, source reads, token usage, and answers. Total tokens include input and output; uncached tokens exclude cached input. Fewer total tokens or source commands do not always mean a lower bill: cache reuse, output pricing, and additional turns matter. These session comparisons exclude index construction, hosting, and research-controller costs.

The [experiment supervisor][experiment-runner] can halt an expensive experiment before the full benchmark finishes. Once enough complete matched comparisons are audited, configured guards can automatically pause or stop the job if the candidate's median token-use ratio is too high relative to the control. Thresholds are set before the run, alongside absolute token budgets and time limits. These checks stop further scheduling at worker/audit checkpoints; an in-flight answer can still overshoot a budget. Partial results and known failed-attempt usage are retained.

With automatic early stopping enabled, the experiment loop looks like this:

```mermaid
flowchart TD
    Plan["Fix benchmark questions, control, candidates and limits"] --> Run["Run next agent session"]
    Run --> Audit["Save token usage and audit result"]
    Audit --> Compare["Update matched control/candidate comparisons"]
    Compare --> Guard{"Configured token guard exceeded?"}
    Guard -- Yes --> Stop["Pause or stop job; retain partial results"]
    Guard -- No --> More{"More sessions?"}
    More -- Yes --> Run
    More -- No --> Review["Review answer quality and compare outcomes"]
```

## An optional-MCP example: custom attention

A shortened version of the [benchmark question][questions] is:

> A custom Llama attention backend runs and passes shape checks, but changing a future token changes logits at earlier positions. The same weights with eager attention preserve the prefix. Explain the missing integration, find the smallest repair for the additive-mask implementation, and propose padding and cached-decoding regressions.

The supplied attention function adds `attention_mask` when present, but its custom name was registered only through `AttentionInterface`. A causal mask prevents earlier positions from attending to future tokens.

The expected answer connects two separate registrations. [Callable registration][tf-attention-interface] registers the attention function, while [mask preprocessing][tf-mask-contract] needs a matching mask implementation. Without that registration, the custom backend receives no causal mask. The [Llama forward path][tf-llama-forward] connects mask construction to attention execution. The minimal repair uses the built-in [eager mask builder][tf-eager-mask]: `AttentionMaskInterface.register("review_attention", eager_mask)`. Prefix invariance, padding, and cached-versus-full decoding need regression checks.

The agent chose one MCP call:

```json
{
  "query": "custom AttentionInterface backend attention_mask causal mask construction Llama eager attention use_cache padding cached decoding",
  "limit": 10
}
```

The response returned ten files. Two entries from its file list, shown without scores or transport metadata, were:

```text
src/transformers/masking_utils.py
  create_chunked_causal_mask 1344:1471
docs/source/en/attention_interface.md
```

The [masking pointer][tf-returned-mask] names a neighboring helper, not the decisive Llama causal-mask helper. The [attention integration guide][tf-attention-doc] was another useful starting point. The agent then used ordinary search and focused source reads to locate the missing pieces. It did not make a second MCP call; the session used five source commands versus six in the shell baseline.

For this matched pair, the [recorded result][optional-results] was:

| Metric | Shell | Optional MCP | Change |
| --- | ---: | ---: | ---: |
| Total tokens | 178,916 | 167,069 | **−6.6%** |
| Uncached tokens | 39,652 | 36,637 | **−7.6%** |

Both answers met **all six assessed requirements**. The final diagnosis and repair were correct, and the answers proposed regression checks; those checks were not executed in the investigation. This is one pair on a familiar task, so it is a useful observation rather than a stable savings estimate.

## Why the broader results remain mixed

On other questions, useful pointers are sometimes lost before delivery, leaving the agent to rediscover them through CLI search. Returned ranges may also miss a decisive branch. Extra source reads and model turns can then outweigh the initial guidance and consume more tokens than a bare session.

That makes retrieval coverage, answer quality, and overall spend separate things to measure. A correct final answer does not prove retrieval was complete, and a smaller MCP response does not guarantee a cheaper investigation.

## Development setup

Development started on a `Standard_D16ds_v5` compute instance in [Azure ML][azure-ml]. Its built-in VS Code integration was convenient, but the cost became hard to justify for routine development.

The planned setup is a customized `Standard_B4as_v2` dev VM for coding and agent work, plus a GPU-enabled VM started on demand for embedding models. Azure ML would be reserved for training jobs.

VS Code Remote SSH with the Codex CLI running on the remote box has already proved convenient: the editor stays local while the project, tools, and agents share the remote environment.

## What comes next

The next steps are to preserve complementary pointers within the shared response budget and help the agent reach the decisive source with less navigation. Testing also needs fresh questions, other repositories, and stronger models alongside Luna. The familiar Transformers questions are now development data; the [research reports][research] retain what each experiment showed and where its evidence stops.

The runner is also the foundation for automated research loops being prepared under a fixed budget: propose a small change, check retrieval offline, run selected candidates against the control, review answer quality and token use, then choose the next experiment. The existing limits and early stopping constrain benchmark spending. The full loop should also account for the cost of proposing changes and reviewing results.

For me, the main learning is how to approach an AI-assisted project with a few weekend hours available. Adding features was often easier than deciding what to measure. A concrete target and inspectable experiments make the next change easier to judge: does it help the agent answer completely while spending less?

[rag]: https://en.wikipedia.org/wiki/Retrieval-augmented_generation
[mcp]: https://en.wikipedia.org/wiki/Model_Context_Protocol
[azure-ml]: https://en.wikipedia.org/wiki/Microsoft_Azure#Azure_AI
[questions]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/benchmarks/code_rag/transformers_deep_navigation_20261206/questions.jsonl
[optional-results]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/benchmark_results/code_rag/luna-more-results-20261206/report.md
[research]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/research/README.md
[experiment-runner]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/features/UNATTENDED_EVAL_JOBS.md
[unused-mcp]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/research/LUNA_SMART_GREP_20261129_RESULTS.md
[agent-setups]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/research/CODE_RAG_RESEARCH_SO_FAR.md
[tool-guidance]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/features/SLIM_SEMANTIC_GREP.md
[result-widening]: https://github.com/texnedo/qa_code_scanner_mcp/blob/main/docs/features/MANIFEST_RESULT_STATUS.md
[tf-attention-interface]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/modeling_utils.py#L5100-L5134
[tf-mask-contract]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/masking_utils.py#L817-L834
[tf-llama-forward]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/models/llama/modeling_llama.py#L264-L411
[tf-eager-mask]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/masking_utils.py#L589-L610
[tf-returned-mask]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/src/transformers/masking_utils.py#L1344-L1471
[tf-attention-doc]: https://github.com/huggingface/transformers/blob/07338b6c74a578868368e6e549dea83414e4b8cb/docs/source/en/attention_interface.md
