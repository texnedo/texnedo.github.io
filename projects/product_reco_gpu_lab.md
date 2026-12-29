---
title: 'Building a Qwen reranking lab on a single T4'
date: '2026-12-27'
summary: Fine-tuning Qwen on Amazon shopping queries and measuring how batching and KV caching affect inference on a T4.
tags: [GPU inference, Azure ML, Ranking]
wide_figures: true
---

Started this lab to get hands-on experience optimizing language-model inference. A small model gave me something I could serve myself, so I could work through what happens during a request, change how the server runs it, and measure where the time goes.

Product ranking was a natural fit given my background in ads. Amazon's ESCI dataset supplied real shopping queries, candidate products, and relevance judgments, and Qwen3-Reranker-0.6B was small enough to run on a single T4. Getting it ready for that workload became a learning project of its own. It gave me a reason to work through LoRA and run GPU fine-tuning jobs in Azure ML before getting to the serving experiments. Batching appeared to be more nuanced then I thought initially, but with later KV caching optimizations allowed to boost QPS even on the same T4 setup.

A coding agent helped build the lab and was used as a tutor along the way as this is a primary goal here. Part of the exercise was being able to read, modify, and debug the code as if I'd written it myself. The experiments gave me a way to check my understanding against what actually happened on the GPU. [Project repository][repo]

## Teaching the reranker what relevance means

ESCI labels each product as **Exact**, **Substitute**, **Complement**, or **Irrelevant** for a given query. Training uses the order `E > S > C > I`. An exact match should rank above a substitute, and a substitute should rank above an accessory. Products with the same label have no specified order. All training comparisons are between products judged for the same query.

Qwen's prompt combines an instruction, a query, and the product text. The ranking score is `yes_logit - no_logit`, the difference between the next-token logits for `yes` and `no`. Larger scores rank higher. The runtime projects the last non-padding hidden state onto just those two rows of Qwen's language-model head. Each scoring forward returns a score per candidate, with no token generation loop. [Prompt][prompt] · [Scoring code][runtime]

The original weights stay frozen during training. Rank-16 LoRA adapters on the attention and feed-forward projections are the trainable parameters. For two products with different grades, RankNet takes the higher-grade product's score minus the lower-grade product's score and applies `softplus(-margin)`. This gives reversed pairs a larger penalty. The model scores the query and product text. The ESCI labels determine the training pair order and provide the evaluation judgments. [Training code][trainer]

## Six training runs on Azure ML

Before the inference experiments could start, there was a model to fine-tune. Getting a job running meant requesting T4 quota, registering versioned model and dataset assets in Azure ML, and submitting a YAML config. The configs made it easy to revisit the choices about query count, pair sampling, and learning rate. Checkpointing went from setup detail to necessity when the final run was interrupted four times. It resumed each time and kept the best development checkpoint for export.

Once the first jobs were running, I wanted to see what happened if the same training budget covered more queries. The fifth run sampled **119,959 pairs from 10,000 queries**. The sixth sampled **120,000 pairs from 20,000 queries**, with the per-query cap reduced from twelve pairs to six. They took 3,749 and 3,750 optimizer steps respectively and used the same learning rate. The broader sample improved held-out ranking even as full-epoch RankNet loss rose from **0.4434** to **0.4944**.

Checkpoint selection used 250 development queries, with final evaluation on a separate 750-query holdout. The final run's development NDCG@10 peaked at **0.8705 at step 2,500**, and that checkpoint supplied the exported model. NDCG@10 gives more credit for putting higher-grade products near the top of the first ten results. Direct precision and recall count Exact and Substitute products as relevant.

| Model on the 750-query holdout | NDCG@10 | Direct precision@10 | Direct recall@10 |
| --- | ---: | ---: | ---: |
| Original Qwen baseline | 0.8251 | 83.96% | 61.20% |
| LoRA v5 · 10,000 training queries | 0.8544 | 85.70% | 62.97% |
| LoRA v6 · 20,000 training queries | **0.8616** | **86.23%** | **63.51%** |

The baseline comparison includes the text cleanup added in later runs. The v5 and v6 comparison holds that preprocessing fixed. Their NDCG@10 difference was **+0.0072**, with a paired 95% bootstrap interval of **+0.0017 to +0.0125** across the holdout queries. [Training report and configurations][training]

## The serving lab and experiment loop

With a checkpoint ready to serve, I wanted a setup that could stay available for development without keeping a GPU running all day. An inexpensive Linux VM handles editing, agent sessions, and analysis, with SSH and VS Code Remote access from my laptop. A separate Azure VM with a Tesla T4 starts when there is an experiment to run. The CLI agent uses scoped SSH access and a repo runbook to update the staging checkout and launch benchmarks.

The FastAPI service loads the merged checkpoint and labeled ESCI candidate pools at startup. `GET /queries` lists the loaded queries. On `POST /rank`, the service looks up the query's candidates, encodes the instruction, query, and product fields for each candidate, then runs length-aware batches through Qwen. It maps scores back to products, computes quality against the ESCI judgments, and returns the top ten with timings. The saved candidate pool stands in for the retrieval stage of a shopping system. [Serving code][server]

```mermaid
flowchart TB
    subgraph TRAIN["Azure ML training"]
        Assets["US ESCI data and base Qwen"]
        Job["T4 training · LoRA and RankNet"]
        Assets --> Job
    end

    subgraph DEV["Linux dev VM"]
        Agent["VS Code Remote and CLI coding agent"]
        Scenario["YAML scenario and saved query order"]
        Agent --> Scenario
    end

    subgraph GPU["On-demand Tesla T4 VM"]
        Runner["Experiment runner · one server per arm"]
        Client["Sequential replay client"]
        API["FastAPI · query bank and rank endpoint"]
        Encode["Encode candidates and group by length"]
        Model["Qwen on CUDA · optional shared-prefix KV cache"]
        TopK["Sort scores and return top ten"]
        Logs["Client and server JSONL"]
        Report["Paired experiment report"]
        Exporters["DCGM and node exporter"]
        Prom["Prometheus"]
        Grafana["Grafana"]

        Runner -->|starts| Client
        Runner -->|starts| API
        Client -->|"GET /queries and POST /rank"| API
        API --> Encode --> Model --> TopK
        TopK -->|ranked response| Client
        Client --> Logs
        API --> Logs
        Logs --> Report
        API -->|"/metrics"| Prom
        Exporters --> Prom
        Prom --> Grafana
    end

    Job -->|merged checkpoint| Model
    Scenario -->|scoped SSH| Runner
    Report -->|review results| Agent
    Grafana -->|SSH tunnel| Agent
```

The early benchmarks were two panes in tmux on the GPU box, with Grafana open to watch the run. That worked for the first baseline. Once there were several configurations to compare, I needed to be able to replay the same workload a few days later and know it was the same experiment.

The runner treats each YAML configuration as an arm. It starts a fresh server, checks readiness and effective settings, warms up the model, then replays the same saved queries in the same order. The runs below use candidate seed 10 and exclude ten warm-up requests per arm. The checkpoint and prompt stay fixed for serving comparisons. Server diagnostics fingerprint the candidate sets, their order, and the encoded prompts to verify that both arms scored the same inputs.

Each run gets an ID, a manifest, and client and server JSONL files. The report pairs requests and summarizes completed requests per second, products scored per second, client p50 and p95, server timings, padding, and top-ten agreement. Prometheus and Grafana show how application metrics and host and GPU counters move during a run. The numbers below come from the saved replay reports. Peak VRAM figures are device samples, and client p95 is calculated from individual request timings. [Runner contract][contract] · [Grafana dashboard][dashboard]

## Why the smallest batches won at first

I expected a cap of 32 candidates per forward to help keep the GPU busy. In the first uncached 128-query sweep, cap 32 delivered **1.082 requests/s** with a client p95 of **1.824 s**. Cap 1 delivered **1.388 requests/s** at **1.480 s**. The same 2,707 query–product pairs went through both arms. At cap 32, **22.0% of allocated token slots were padding**. It took fewer forward passes to get through the query, and each batch had to accommodate its longest sequence.

The padding numbers gave me something concrete to change. Length-aware batching groups similarly sized prompts when that reduces padding, then maps scores back to the original products. At cap 2 in a matched replay, length ordering reduced padding from **11.0% to 1.8%** and raised throughput from **1.252 to 1.385 requests/s**. With prefix caching enabled, **cap 4** gave the highest throughput in the sweep, at **1.745 requests/s**. Cap 8 had a slightly lower p95 and used more memory. The follow-up throughput experiments used a cap of four. [Uncached, length-aware, and cached sweeps][benchmarks]

<figure class="my-4 article-figure article-figure-wide">
  <a href="./images/gpu_lab_batch_size.png"><img src="./images/gpu_lab_batch_size.png" alt="Grafana panels comparing prompt encoding time, model forward time, actual batch size, and model concurrency." loading="lazy" decoding="async"></a>
  <figcaption class="small text-body-secondary">In the later matched comparison, the earlier run around 17:45 used a cap of four candidates per forward. The run around 18:15 used a cap of 32. Prompt encoding times were similar, and each replay had one request in flight at a time.</figcaption>
</figure>

## Reusing KV state across products

When I went back through transformer attention, I was thinking of KV caching in its usual role during token generation. Each layer can keep the keys and values it computed for the tokens so far. On the next decoding step, the new token can attend to those cached tensors, and the model adds the new token's keys and values to the cache. The reranker finishes as soon as it reads the `yes` and `no` logits at the last input position. A cache saved for subsequent decoding would go unused. [How KV caching works][kv-theory]

The reason to cache showed up when I looked at the inputs for a single shopping query. Each candidate prompt starts with the same instructions and query, then branches into its own product text. In a causal transformer, a prefix token can only attend to itself and earlier tokens. A different product later in the prompt therefore leaves the prefix's keys and values reusable at each layer. The server checks the leading token IDs after encoding, then runs that shared prefix through the model once. Each candidate's remaining tokens still attend to the prefix through its cached keys and values. The saving comes from skipping the repeated computation for the prefix. [Prefix cache implementation][prefix-impl]

<figure class="my-4 article-figure">
  <a href="./images/gpu_lab_kv_cache.png"><img src="./images/gpu_lab_kv_cache.png" alt="Grafana shows about 38% of logical input token positions reused in the earlier run and zero reuse in the later run." loading="lazy" decoding="async"></a>
  <figcaption class="small text-body-secondary">In the later comparison with the original settings, the dynamic cache reused about 38% of logical input positions. The fixed-prefix series stays at zero because this mode builds the shared prefix per request.</figcaption>
</figure>

In two paired passes over 128 queries, dynamic request-prefix caching raised throughput **24.8–27.4%** and cut client p95 by **295–319 ms**. Both arms used a cap of four and length ordering. A broader comparison used the same settings and replayed a seeded sample of 512 from **8,956 loaded queries**. The server had requested 10,000. [Tracked 128-query confirmation][milestone]

| Batch cap 4 · 512 matched queries | Cache off | Dynamic prefix cache |
| --- | ---: | ---: |
| Requests/s | 1.516 | **1.864** |
| Products scored/s | 29.90 | **36.76** |
| Client p95 | 1,494.5 ms | **1,225.9 ms** |
| Sampled peak VRAM | 1,373 MiB | 1,697 MiB |
| Mean NDCG@10 | 0.850922 | 0.850785 |

On that replay, prefix caching skipped **38.0%** of logical input token positions and delivered **22.9% more throughput**. Client p95 fell by **268.6 ms**. The top-ten product set changed on **24 of 512 queries**. Tracking membership alongside mean NDCG@10 makes those per-query changes visible. One client sent requests sequentially. The saved run ID is `t4-prefix-cache-10k-bank-sample-cad89143ffd0`.

The request-level result made me wonder whether the fixed instructions could be reused across queries as well. That gave the cache two levels. The server computes the instruction prefix at startup, then extends it through the shared tokens for the current query. The first implementation cloned the fixed cache before each extension, and the scorer also prepared private KV state for each candidate batch so different products could append their own tokens. Those copies take time and memory. A short prefix or a small candidate set leaves less repeated computation to save.

The 1,000-query replay showed where the extra time went. Copying the fixed cache averaged **4.14 ms per request**, before computing the query extension. Two-level caching with a copy delivered **1.876 requests/s**, compared with **1.924** for dynamic caching. Preallocating storage let the server reset the visible cache length to the instruction prefix and write each query's extension into the same buffer. That brought throughput to **1.949 requests/s** and client p95 to **1,172.4 ms**, down from **1,206.1 ms** for the copying variant. The two versions of the two-level cache returned the same top-ten membership on all 1,000 queries. The saved run ID is `t4-preallocated-prefix-1000-c8b82cab8fc3`.

Reusing KV buffers across candidate batches within a request cut mean batch-cache preparation from about **4.5 ms to 2.0 ms** and reduced sampled peak VRAM from **1,757 to 1,629 MiB**. The benchmark ran two 128-query passes with the arm order reversed. All 128 ranking lists matched in each pass. End-to-end throughput moved **−1.34%** in one pass and **+3.80%** in the other. The memory saving repeated across both passes. [Cache modes and profiling controls][cache]

## Comparing the original and tuned serving settings

To see what the changes added up to, I replayed the same **512 queries and 10,097 query–product pairs** with one sequential client. The original configuration used a batch cap of 32, candidate order, and no KV caching. The tuned configuration used a cap of four, length ordering, and dynamic prefix caching. The candidate sets, their order before batching, and the encoded prompts matched on every request.

From the original settings to the tuned setup, throughput went from **1.227 to 1.923 requests/s**, a **56.7% increase**. Client p95 fell from **1.742 s to 1.222 s**, a **29.8% reduction**. That comparison covers the combined effect of the batch cap, length ordering, and caching.

<figure class="my-4 article-figure article-figure-wide">
  <a href="./images/gpu_lab_qps_latency_diff.png"><img src="./images/gpu_lab_qps_latency_diff.png" alt="Grafana throughput and latency panels show the tuned run near two requests per second and the later baseline near 1.2 requests per second." loading="lazy" decoding="async"></a>
  <figcaption class="small text-body-secondary">The shorter window on the left is the tuned run. The longer window on the right is the batch-32 baseline. Grafana shows rolling server latency estimates. The p95 figures above come from all measured client requests.</figcaption>
</figure>

<figure class="my-4 article-figure article-figure-wide">
  <a href="./images/gpu_lab_batching_candidates_kv_cache.png"><img src="./images/gpu_lab_batching_candidates_kv_cache.png" alt="Grafana compares batches and candidates per request alongside prefix reuse and cache stage latency." loading="lazy" decoding="async"></a>
  <figcaption class="small text-body-secondary">Candidate counts follow a similar pattern in both windows. With the cap of four, most queries span several forwards. Prefix-cache stage timings appear during the tuned run.</figcaption>
</figure>

Overall padding fell from **22.8% to 5.3%**. Mean NDCG@10 was **0.850626** for the original settings and **0.850785** for the tuned run. The top-ten product set changed on **23 queries**.

<figure class="my-4 article-figure article-figure-wide">
  <a href="./images/gpu_lab_quality.png"><img src="./images/gpu_lab_quality.png" alt="Grafana plots ranking quality and shows lower batch padding and overall padding in the tuned run." loading="lazy" decoding="async"></a>
  <figcaption class="small text-body-secondary">Ranking quality is shown as a rolling mean. The padding panels show how length ordering and the smaller batch cap reduced the share of allocated token slots used for padding.</figcaption>
</figure>

## One query from the logs

The query **“ultimate guard french tarot”** had 48 candidates. The table shows six products from the December 20 replay with reusable candidate-batch buffers, with titles shortened for readability. The score columns give the logged **`yes_logit - no_logit`** for each item in the December 14 cache-off control and the December 20 replay. Both used the same checkpoint, candidate order, and encoded prompts for this query. The offline evaluator writes the two original logits separately to `predictions.parquet`. [Scoring code][runtime] · [Offline evaluator][trainer]

| Rank in latest replay | Product | ESCI label | Cache off | Reusable batch KV |
| ---: | --- | --- | ---: | ---: |
| 1 | Ultimate Guard French Tarot XenoSkin deck box | E · Exact | 2.296875 | 2.296875 |
| 2 | Ultimate Guard French Tarot-size sleeves, 10 packs | E · Exact | 1.9453125 | 1.953125 |
| 6 | Ultimate Guard Mini Deck Box, 60 cards | S · Substitute | −0.0703125 | −0.078125 |
| 7 | Ultimate Guard Mini American Flexfolio | I · Irrelevant | −0.343750 | −0.3515625 |
| 8 | Ultimate Guard 8 Pocket Quadrow Zipfolio | C · Complement | −0.4609375 | −0.4609375 |
| 9 | Ultimate Guard 32 Pocket Stand Card Sleeves | E · Exact | −0.625000 | −0.625000 |

The first two products are Exact, and another Exact ended up at rank nine. The Irrelevant item at rank seven also outranked a Complement. NDCG@10 for this query was **0.8223** in both captures.

The same request shows what the cache does. The latest server log records **13,233 input tokens**, **13,740 padded slots** in full-context units, and **12 scoring forwards** of four candidates each. It reused a **152-token request prefix**, including **142 fixed tokens** carried over from startup. The reuse count was **7,286 logical input positions**, or `152 × (48 − 1) + 142`. The client measured **637.2 ms**. The server recorded **15.2 ms** for prompt encoding and **595.3 ms** for inference. These are timings for one request, and the replay summaries above describe the workload as a whole. The source is request 1 from `t4-reusable-batch-kv-128-reverse-9e9fd29b36f3`.

## Next experiments

Today's batches come from one query at a time. The next thing I want to measure is what happens when candidates from concurrent requests can fill the empty slots in a batch. The same experiment can track queue wait, p95, and throughput as load increases. A C++ serving path is also on the list. It was my first programming language, and this would be a chance to revisit it with a workload and baseline already in place. A Rust implementation could run through the same benchmarks.

The runner also provides a starting point for a more automated tuning loop. An agent could propose a small change, run the same replay within a time and compute budget, and report what happened to performance and ranking. I'd still decide what the results mean and which experiment comes next.

[repo]: https://github.com/texnedo/product_reco_gpu_lab
[runtime]: https://github.com/texnedo/product_reco_gpu_lab/blob/4af452183168e701b083eef9c97eb2ac3ad1ea2b/src/reranker_runtime.py
[trainer]: https://github.com/texnedo/product_reco_gpu_lab/blob/4af452183168e701b083eef9c97eb2ac3ad1ea2b/src/train_esci.py
[training]: https://github.com/texnedo/product_reco_gpu_lab/blob/4af452183168e701b083eef9c97eb2ac3ad1ea2b/docs/esci_experiment_report.md
[server]: https://github.com/texnedo/product_reco_gpu_lab/blob/4af452183168e701b083eef9c97eb2ac3ad1ea2b/src/serve_esci.py
[contract]: https://github.com/texnedo/product_reco_gpu_lab/blob/4af452183168e701b083eef9c97eb2ac3ad1ea2b/docs/serving_experiment_contract.md
[dashboard]: https://github.com/texnedo/product_reco_gpu_lab/blob/4af452183168e701b083eef9c97eb2ac3ad1ea2b/config/grafana/esci-serving.json
[benchmarks]: https://github.com/texnedo/product_reco_gpu_lab/tree/4af452183168e701b083eef9c97eb2ac3ad1ea2b/benchmarks/serving/t4
[milestone]: https://github.com/texnedo/product_reco_gpu_lab/blob/4af452183168e701b083eef9c97eb2ac3ad1ea2b/benchmarks/serving/t4/milestone-batch4/results.json
[cache]: https://github.com/texnedo/product_reco_gpu_lab/blob/4af452183168e701b083eef9c97eb2ac3ad1ea2b/README.md#run-the-minimal-serving-prototype
[prompt]: https://github.com/texnedo/product_reco_gpu_lab/blob/4af452183168e701b083eef9c97eb2ac3ad1ea2b/config/prompts/esci_v1.txt
[kv-theory]: https://huggingface.co/docs/transformers/main/en/cache_explanation
[prefix-impl]: https://github.com/texnedo/product_reco_gpu_lab/blob/4af452183168e701b083eef9c97eb2ac3ad1ea2b/src/prefix_cache.py
