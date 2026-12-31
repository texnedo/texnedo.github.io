---
title: 'Building a Qwen reranking lab on a single T4'
date: '2026-12-27'
summary: Fine-tuning Qwen on Amazon shopping queries and measuring how batching and KV caching affect inference on a T4.
tags: [GPU inference, Azure ML, Ranking]
wide_figures: true
---

<figure class="mb-4 article-figure article-figure-wide article-figure-fit">
  <a href="./images/gpu_lab_main_images_qps.png"><img src="./images/gpu_lab_main_images_qps.png" alt="Grafana chart showing ranking throughput rising from about 1.2 to about 1.8 requests per second after tuning on a single T4."></a>
  <figcaption class="small text-body-secondary">Ranking throughput before and after tuning on the same T4.</figcaption>
</figure>

I started this lab to get hands-on experience optimizing language-model inference. A small model gave me something I could serve myself, so I could work through what happens during a request, change how the server runs it, and measure where the time goes.

Product ranking was a natural fit given my background in ads. Amazon's ESCI dataset supplied real shopping queries, candidate products, and relevance judgments, and Qwen3-Reranker-0.6B was small enough to run on a single T4. [ESCI dataset][esci] · [Qwen model card][qwen]

Getting it ready for that workload became a learning project of its own. It gave me a reason to work through LoRA and run GPU fine-tuning jobs in [Azure ML][azure-ml] before getting to the serving experiments. Batching turned out to be more nuanced than I expected. On the same T4, the tuned setup delivered **56.7% higher [QPS][qps]** than the uncached batch-32 baseline on a matched 512-query replay.

A coding agent helped build the lab and doubled as a tutor. Part of the exercise was being able to read, modify, and debug the code as if I'd written it myself. The experiments gave me a way to check my understanding against what actually happened on the GPU. [Project repository][repo]

## Teaching the reranker what relevance means

ESCI labels each product as **Exact**, **Substitute**, **Complement**, or **Irrelevant** for a given query. Training uses the order `E > S > C > I`. An exact match should rank above a substitute, and a substitute should rank above an accessory. Products with the same label have no specified order. All training comparisons are between products judged for the same query.

Qwen's prompt combines an instruction, a query, and the product text. The ranking score is `yes_logit - no_logit`, the difference between the next-token logits for `yes` and `no`. Larger scores rank higher. The runtime projects the last non-padding hidden state onto just those two rows of Qwen's language-model head. Each scoring forward returns a score per candidate, with no token generation loop. [Prompt][prompt] · [Scoring code][runtime]

The original weights stay frozen during training. Rank-16 LoRA adapters on the attention and feed-forward projections are the trainable parameters. For two products with different grades, RankNet takes the higher-grade product's score minus the lower-grade product's score and applies `softplus(-margin)`. This gives reversed pairs a larger penalty. The model scores the query and product text. The ESCI labels determine the training pair order and provide the evaluation judgments. [Training code][trainer]

## Six training runs on Azure ML

Before the inference experiments could start, there was a model to fine-tune. Getting a job running meant requesting T4 quota, registering versioned model and dataset assets in Azure ML, and submitting a YAML config. The configs made it easy to revisit the choices about query count, pair sampling, and learning rate. Checkpointing went from setup detail to necessity when the final run was interrupted four times. It resumed each time and kept the best development checkpoint for export.

Once the first jobs were running, I wanted to see what happened if the same training budget covered more queries. The fifth run sampled **119,959 pairs from 10,000 queries**. The sixth sampled **120,000 pairs from 20,000 queries**, with the per-query cap reduced from twelve pairs to six. They took 3,749 and 3,750 optimizer steps respectively and used the same learning rate. The broader sample improved held-out ranking even as full-epoch RankNet loss rose from **0.4434** to **0.4944**.

Checkpoint selection used 250 development queries, with final evaluation on a separate 750-query holdout. The final run's development [NDCG@10](https://en.wikipedia.org/wiki/Discounted_cumulative_gain) peaked at **0.8705 at step 2,500**, and that checkpoint supplied the exported model. NDCG@10 gives more credit for putting higher-grade products near the top. This project grades Exact, Substitute, Complement, and Irrelevant as 3, 2, 1, and 0, and divides the top-ten score by the score of the ideal top ten for those candidates. Direct precision and recall count Exact and Substitute products as relevant.

| Model on the 750-query holdout | NDCG@10 | Direct precision@10 | Direct recall@10 |
| --- | ---: | ---: | ---: |
| Original Qwen baseline | 0.8251 | 83.96% | 61.20% |
| LoRA v5 · 10,000 training queries | 0.8544 | 85.70% | 62.97% |
| LoRA v6 · 20,000 training queries | **0.8616** | **86.23%** | **63.51%** |

The archived base-model run used uncleaned product text. Later runs added HTML and whitespace cleanup, so the baseline-to-v6 result reflects both the input cleanup and fine-tuning. V5 and v6 use the same preprocessing and evaluation queries. Their NDCG@10 difference was **+0.0072**, with a paired 95% bootstrap interval of **+0.0017 to +0.0125** across the holdout queries. [Training report and configurations][training]

## The serving lab and experiment loop

With a checkpoint ready to serve, I wanted a setup that could stay available for development without keeping a GPU running all day. An inexpensive Linux VM handles editing, agent sessions, and analysis, with SSH and VS Code Remote access from my laptop. A separate Azure VM with a Tesla T4 starts when there is an experiment to run. The CLI agent uses scoped SSH access and a repo runbook to update the staging checkout and launch benchmarks.

The FastAPI service loads the merged checkpoint and labeled ESCI candidate pools at startup. `GET /queries` lists the loaded queries. On `POST /rank`, the service looks up the query's candidates, encodes the instruction, query, and product fields for each candidate, then scores the candidates in batches through Qwen. It maps scores back to products, computes quality against the ESCI judgments, and returns the top ten with timings. The lab reranks the supplied candidate pools for queries in the bank. For the serving runs, those pools come from the US portion of the ESCI Small test split, with the merged model running in FP16 and a 512-token cap per input. [Serving code][server]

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

The runner treats each YAML configuration as an arm. It starts a fresh server, checks readiness and effective settings, warms up the model, then replays the same saved queries in the same order. The runs below use candidate seed 10 and exclude ten warm-up requests per configuration. One sequential client sends requests one at a time on a single T4. The checkpoint and prompt stay fixed across serving configurations. Server diagnostics fingerprint the candidate sets, their order, and the encoded prompts to verify that both arms scored the same inputs.

Each run gets an ID, a manifest, and client and server JSONL files. The report pairs requests and summarizes completed requests per second, products scored per second, client p50 and p95, server timings, padding, and top-ten agreement. Prometheus and Grafana show how application metrics and host and GPU counters move during a run. Replay NDCG@10 describes ranking quality on the served query sample. The training table above measures checkpoint quality on the 750-query holdout. Client p95 comes from the per-request timings in the replay logs, and peak VRAM comes from device samples. [Runner contract][contract] · [Grafana dashboard][dashboard]

## Why the smallest batches won at first

I expected a cap of 32 candidates per forward to help keep the GPU busy. In the first uncached 128-query sweep, cap 32 delivered **1.082 requests/s** with a client p95 of **1.824 s**. Cap 1 delivered **1.388 requests/s** at **1.480 s**. The same 2,707 query–product pairs went through both arms. At cap 32, **22.0% of allocated token slots were padding**. It took fewer forward passes to get through the query, and each batch had to accommodate its longest sequence.

The padding numbers gave me something concrete to change. Length-aware batching groups similarly sized prompts when that reduces padding, then maps scores back to the original products. At cap 2 in a matched replay, length ordering reduced padding from **11.0% to 1.8%** and raised throughput from **1.252 to 1.385 requests/s**. With prefix caching enabled, **cap 4** gave the highest throughput in the sweep, at **1.745 requests/s**. Cap 8 had a slightly lower p95 and used more memory. The follow-up throughput experiments used a cap of four. [Uncached, length-aware, and cached sweeps][benchmarks]

<figure class="my-4 article-figure article-figure-wide">
  <a href="./images/gpu_lab_batch_size.png"><img src="./images/gpu_lab_batch_size.png" alt="Grafana panels comparing prompt encoding time, model forward time, actual batch size, and model concurrency." loading="lazy" decoding="async"></a>
  <figcaption class="small text-body-secondary">The two windows are from the later comparison of the full serving configurations. The tuned run on the left capped batches at four. The original settings on the right allowed up to 32. Prompt encoding times were similar in both windows.</figcaption>
</figure>

## Reusing KV state across products

When I went back through transformer attention, I was thinking of KV caching in its usual role during token generation. Each layer can keep the keys and values it computed for the tokens so far. On the next decoding step, the new token can attend to those cached tensors, and the model adds the new token's keys and values to the cache. The reranker finishes as soon as it reads the `yes` and `no` logits at the last input position. A cache saved for subsequent decoding would go unused. [How KV caching works][kv-theory]

The reason to cache showed up when I looked at the inputs for a single shopping query. Each candidate prompt starts with the same instructions and query, then branches into its own product text. In a causal transformer, a prefix token can only attend to itself and earlier tokens. A different product later in the prompt therefore leaves the prefix's keys and values reusable at each layer. The server checks the leading token IDs after encoding, then runs that shared prefix through the model once. Each candidate's remaining tokens still attend to the prefix through its cached keys and values. The saving comes from skipping the repeated computation for the prefix. [Prefix cache implementation][prefix-impl]

<figure class="my-4 article-figure">
  <a href="./images/gpu_lab_kv_cache.png"><img src="./images/gpu_lab_kv_cache.png" alt="Grafana shows about 38% of logical input token positions reused in the earlier run and zero reuse in the later run." loading="lazy" decoding="async"></a>
  <figcaption class="small text-body-secondary">The tuned run on the left reused about 38% of logical input positions. The original settings on the right used no cache. Fixed-prefix reuse stays at zero in the tuned run because dynamic caching builds the prefix per request.</figcaption>
</figure>

### Cache on and off at batch cap four

In two paired passes over 128 queries, dynamic request-prefix caching raised throughput **24.8–27.4%** and cut client p95 by **295–319 ms**. Both configurations used a cap of four and length ordering. For the 512-query follow-up, the cache-off measurements came from the completed portion of an earlier replay. The cached server scored those exact inputs once, using the same seeded sample from **8,956 loaded queries**. The server had requested 10,000. The benchmark archive includes the YAML and fixed query list for the 128-query runs. [Tracked 128-query confirmation][milestone] · [Benchmark archive][benchmarks]

| Batch cap 4 · 512 matched queries | Cache off | Dynamic prefix cache |
| --- | ---: | ---: |
| Requests/s | 1.516 | **1.864** |
| Products scored/s | 29.90 | **36.76** |
| Client p95 | 1,494.5 ms | **1,225.9 ms** |
| Sampled peak VRAM | 1,373 MiB | 1,697 MiB |
| Mean NDCG@10 | 0.850922 | 0.850785 |

On that replay, prefix caching skipped **38.0%** of logical input token positions and delivered **22.9% more throughput**. Client p95 fell by **268.6 ms**. The top-ten product set changed on **24 of 512 queries**. Tracking membership alongside mean NDCG@10 makes those per-query changes visible. The saved run ID is `t4-prefix-cache-10k-bank-sample-cad89143ffd0`.

### Keeping the instruction prefix across requests

The request-level result made me wonder whether the fixed instructions could be reused across queries as well. That gave the cache two levels. The server computes the instruction prefix at startup, then extends it through the shared tokens for the current query. The first implementation cloned the fixed cache before each extension, and the scorer also prepared private KV state for each candidate batch so different products could append their own tokens. Those copies take time and memory. A short prefix or a small candidate set leaves less repeated computation to save.

The 1,000-query replay showed where the extra time went. Copying the fixed cache averaged **4.14 ms per request**, before computing the query extension. Two-level caching with a copy delivered **1.876 requests/s**, compared with **1.924** for dynamic caching. Preallocating storage let the server reset the visible cache length to the instruction prefix and write each query's extension into the same buffer. That brought throughput to **1.949 requests/s** and client p95 to **1,172.4 ms**, down from **1,206.1 ms** for the copying variant. The two versions of the two-level cache returned the same top-ten membership on all 1,000 queries. The saved run ID is `t4-preallocated-prefix-1000-c8b82cab8fc3`.

Reusing KV buffers across candidate batches within a request cut mean batch-cache preparation from about **4.5 ms to 2.0 ms** and reduced sampled peak VRAM from **1,757 to 1,629 MiB**. The benchmark ran two 128-query passes with the arm order reversed. All 128 ranking lists matched in each pass. End-to-end throughput moved **−1.34%** in one pass and **+3.80%** in the other. The memory saving repeated across both passes. [Cache modes and profiling controls][cache]

## Comparing the original and tuned serving settings

To see what the changes added up to, I ran one warmed replay per configuration on the same T4. Each replay covered **512 queries and 10,097 query–product pairs**. The original lab settings used a batch cap of 32, candidate order, and no KV caching. The tuned configuration used a cap of four, length ordering, and dynamic prefix caching. The candidate sets, their order before batching, and the encoded prompts matched on every request.

From the original settings to the tuned setup, throughput went from **1.227 to 1.923 requests/s**, a **56.7% increase**. Client p95 fell from **1.742 s to 1.222 s**, a **29.8% reduction**. That comparison covers the combined effect of the batch cap, length ordering, and caching.

<figure class="my-4 article-figure article-figure-wide">
  <a href="./images/gpu_lab_qps_latency_diff.png"><img src="./images/gpu_lab_qps_latency_diff.png" alt="Grafana throughput and latency panels show the tuned run near two requests per second and the later baseline near 1.2 requests per second." loading="lazy" decoding="async"></a>
  <figcaption class="small text-body-secondary">The shorter window on the left is the tuned run. The longer window on the right is the batch-32 baseline. Grafana shows rolling server latency estimates. The p95 figures above come from all measured client requests.</figcaption>
</figure>

<figure class="my-4 article-figure article-figure-wide">
  <a href="./images/gpu_lab_batching_candidates_kv_cache.png"><img src="./images/gpu_lab_batching_candidates_kv_cache.png" alt="Grafana compares batches and candidates per request alongside prefix reuse and cache stage latency." loading="lazy" decoding="async"></a>
  <figcaption class="small text-body-secondary">Candidate counts follow a similar pattern in both windows. With the cap of four, most queries span several forwards. Prefix-cache stage timings appear during the tuned run.</figcaption>
</figure>

Overall padding fell from **22.8% to 5.3%**, and sampled peak VRAM fell from **1,904 MiB to 1,696 MiB**. Mean NDCG@10 was **0.850626** for the original settings and **0.850785** for the tuned run. The top-ten product set changed on **23 queries**.

<figure class="my-4 article-figure article-figure-wide">
  <a href="./images/gpu_lab_quality.png"><img src="./images/gpu_lab_quality.png" alt="Grafana plots ranking quality and shows lower batch padding and overall padding in the tuned run." loading="lazy" decoding="async"></a>
  <figcaption class="small text-body-secondary">Ranking quality is shown as a rolling mean. The padding panels show how length ordering and the smaller batch cap reduced the share of allocated token slots used for padding.</figcaption>
</figure>

## Two queries from the logs

### The tarot query

The query **“ultimate guard french tarot”** had 48 candidates. The table shows six products from the December 20 replay with reusable candidate-batch buffers, with titles shortened for readability. The score columns give the logged **`yes_logit - no_logit`** for each item in the December 14 cache-off control and the December 20 replay. Both used the same checkpoint, candidate order, and encoded prompts for this query. The offline evaluator writes the two original logits separately to `predictions.parquet`. [Scoring code][runtime] · [Offline evaluator][trainer]

| Rank in Dec 20 replay | Product | ESCI label | Cache off | Reusable batch KV |
| ---: | --- | --- | ---: | ---: |
| 1 | Ultimate Guard French Tarot XenoSkin deck box | E · Exact | 2.296875 | 2.296875 |
| 2 | Ultimate Guard French Tarot-size sleeves, 10 packs | E · Exact | 1.9453125 | 1.953125 |
| 6 | Ultimate Guard Mini Deck Box, 60 cards | S · Substitute | −0.0703125 | −0.078125 |
| 7 | Ultimate Guard Mini American Flexfolio | I · Irrelevant | −0.343750 | −0.3515625 |
| 8 | Ultimate Guard 8 Pocket Quadrow Zipfolio | C · Complement | −0.4609375 | −0.4609375 |
| 9 | Ultimate Guard 32 Pocket Stand Card Sleeves | E · Exact | −0.625000 | −0.625000 |

The first two products are Exact, and another Exact ended up at rank nine. The Irrelevant item at rank seven also outranked a Complement. NDCG@10 for this query was **0.8223** in both captures.

The December 20 server log records **13,233 input tokens**, **13,740 allocated token slots** including padding, and **12 scoring forwards** of four candidates each. It reused a **152-token request prefix**, including **142 fixed tokens** carried over from startup. The reuse count was **7,286 logical input positions**, or `152 × (48 − 1) + 142`. The client measured **637.2 ms**. The server recorded **15.2 ms** for prompt encoding and **595.3 ms** for inference. These are timings for one request, and the replay summaries above describe the workload as a whole. The source is request 1 from `t4-reusable-batch-kv-128-reverse-9e9fd29b36f3`.

### A cleaner ordering for `ikea drill`

In the 1,000-query replay with preallocated request KV storage, **“ikea drill”** had 16 candidates. The top ten came back in the order **E E S S C C I I I I**, giving this request an **NDCG@10 of 1.0000**. Here is one product from each grade, with shortened titles and the logged `yes_logit - no_logit` scores.

| Rank | Product | ESCI label | Ranking score |
| ---: | --- | --- | ---: |
| 1 | IKEA FIXA cordless screwdriver/drill | E · Exact | 2.734375 |
| 3 | TACKLIFE SDP51DC cordless screwdriver | S · Substitute | −0.5546875 |
| 6 | IKEA FIXA drill template | C · Complement | −1.140625 |
| 7 | IKEA steel kitchen organizer rail | I · Irrelevant | −1.1640625 |

The substitute screwdriver comes ahead of the drill template. The IKEA kitchen organizer lands below both, even though its brand matches the query. The source is request 227 from `t4-preallocated-prefix-1000-c8b82cab8fc3`.

## Next experiments

Today's batches come from one query at a time. The next thing I want to measure is what happens when candidates from concurrent requests can fill the empty slots in a batch. A load test can vary concurrency and measure the effect on throughput, queue wait, and client p95. A C++ serving path is also on the list. It was my first programming language, and this would be a chance to revisit it with a workload and baseline already in place. A Rust implementation could run through the same benchmarks.

The FP16 run also gives me a baseline for weight quantization. I'd start with 8-bit weights from the same checkpoint, then try 4-bit weights if the serving runtime has suitable T4 kernels. With the replay, batch cap, and cache mode fixed, I can compare peak VRAM, QPS, client p95, and NDCG@10. Smaller weights reduce storage, and the effect on latency depends on the kernels and the cost of converting the weights during inference. [Quantization options][quantization]

I also want to improve **NDCG@10 on held-out queries**. One training experiment is to keep the pair budget fixed and sample more within-query comparisons that the current reranker gets wrong.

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
[esci]: https://github.com/amazon-science/esci-data
[qwen]: https://huggingface.co/Qwen/Qwen3-Reranker-0.6B
[quantization]: https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes
[azure-ml]: https://en.wikipedia.org/wiki/Microsoft_Azure#Azure_AI
[qps]: https://en.wikipedia.org/wiki/Queries_per_second
