---
title: Building a personal Telegram agent with PicoClaw
date: '2026-12-26'
summary: How I used PicoClaw and Telegram to save links, read news briefs, and run longer tasks on a small Azure VM.
tags: [AI agents, PicoClaw, Telegram]
---

When I started reading about OpenClaw, I was curious whether I could get the same kind of help from an agent outside of coding. I wanted something I could message from my phone to save an article, sort through the news I follow, or check a few sites for a deal. I also wanted to decide exactly what the agent could do on the machine it ran on.

I put the experiment on a small Azure Linux VM. [PicoClaw](https://github.com/sipeed/picoclaw) is a lightweight agent written in Go, and I connected it to Telegram and tried several Azure-hosted models over API. Telegram became the interface for requests and results. A private GitHub repository held the skills, scripts, and versioned configuration for the setup.

## I started with a bookmark library

The first workflow was simple. I forward a link to the bot, and it saves the URL with a short summary, category, and tags in a SQLite database on the VM. Later I can ask Telegram for that distributed systems article I saved a few weeks ago. A Python helper searches the database, and the model gets a shortlist to work with.

![PicoClaw showing saved links from the bookmark library in Telegram](./images/picoclaw_bot_1.png)

That set the pattern for the rest of the project. I develop and test the tools locally with Codex and a stronger coding model. The deployed agent uses a less expensive model to interpret requests, choose a skill, and call a tool with a narrow interface. The Python code owns the database queries and writes. Giving the runtime model a small set of reliable operations made it easier to use a cheaper model for routine work.

## News briefs exposed the limits of a live chat turn

I wanted a briefing tailored to the sources and topics I actually follow, including AI, machine learning, distributed systems, economics, and politics. The news skill starts with feeds and search results, groups duplicate coverage, then checks the most relevant stories against accessible sources. It passes short source notes to the synthesis step. That keeps the amount of text sent to the model manageable and gives me links I can follow from the Telegram brief. I also experimented with sending the digest as a voice message.

![A personalized news briefing from PicoClaw in Telegram](./images/picoclaw_bot_3.png)

A brief with several articles could take multiple model calls. If I hit an Azure rate limit halfway through, the whole chat turn could fail. I built a small Python queue so that work could continue in the background. The agent submits a JSON task with a list of calls and a model profile. A separate `systemd` service runs the calls one at a time, writes progress and results to JSON files on disk, and picks up pending work after a restart. It paces calls against a rolling requests-per-minute and tokens-per-minute budget and schedules retries when the provider throttles it. A periodic heartbeat checks for finished tasks and delivers the result back to Telegram.

![Telegram conversation showing how the PicoClaw agent uses the LLM task queue](./images/picoclaw_bot_2.png)

The PicoClaw gateway uses GPT-5-mini for the main Telegram session, with DeepSeek V4 Flash and GPT-5.4 Nano as fallbacks.

```json
{
  "model_name": "azure-gpt5-mini",
  "model_fallbacks": ["azure-deepseek-v4-flash", "azure-gpt5.4-nano"],
  "temperature": 1,
  "max_tokens": 32768
}
```

I used DeepSeek and GPT-5 for background jobs. The agent requests a queue profile such as `default` or `deep`, and the worker maps it to a deployment configured in its environment. I use `deep` for demanding synthesis. This setting binds that profile to a specific GPT-5 deployment.

```dotenv
LLM_QUEUE_PROFILE_DEEP_AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-5-2025-08-07
```

I keep source notes compact and cap the requested completion size. The worker estimates token usage before a call and records the provider's reported usage when available. The model and prompt choices help control spend, while the queue's per-minute limits manage throughput.

## From product listings to trip planning

I wanted to spend less time checking retailers and local listings for sports equipment. A mountain-bike search is a good example. A search result can show a promising price even when the retailer only has the wrong size in stock. The bike skill checks the rendered product page for the exact size, compares geometry and components against my requirements, and flags used listings with missing information.

I used the same approach for a trip planner. In one experiment comparing lodging near Schweitzer and Mt. Bachelor, the question was which stay worked for the trip once dates, occupancy, total cost, and cancellation terms were taken into account. Playwright drives Chrome through dynamic search and booking pages. The planner checks finalists against the selected stay, keeps estimates separate from confirmed prices, and returns a shortlist with direct links. I make the purchase or reservation myself.

I also tried the setup for campground availability and stock alerts, where the useful output is often a short message when something changes.

Browser work also exposed a deployment issue. Some sites returned blocks or challenges from the VM's Azure IP. I added a dedicated Proton VPN route for selected browser sessions and HTTP checks through a local SOCKS proxy. Those requests can use a non-Azure IP while Telegram and model API traffic keep their normal route. When a site requires a login, presents a CAPTCHA, or still denies access, I leave that option unverified and use other sources where possible.

## How the VM runs and updates the agent

I edit and test skills locally, then push them with any configuration changes to the private repository. A `systemd` timer on the VM checks for updates, and an on-demand path watcher lets me request an immediate pull and restart through Telegram. The host-side updater uses its own Git deploy key, pulls with a fast-forward-only policy, and restarts the PicoClaw gateway and queue worker. The scheduled path restarts them when the checked-out commit changes.

PicoClaw's tools operate within a restricted `workspace/` directory. The VM keeps the deploy key and service management outside that workspace. The agent can write a structured update request for the host service to handle, and it can read the status the updater writes back. The bookmark database and queue state live on the VM as runtime data. Git tracks the skills and configuration that define the workflows.

```mermaid
flowchart TD
    Dev["Local development with Codex"] -->|Push skills and config| Git["Private GitHub config repo"]
    Chat["Telegram"]

    subgraph VM["Azure Linux VM"]
        Timer["systemd update timer"] --> Updater["Host updater and path watcher"]
        Updater -->|Pull config| Checkout["Local config checkout"]
        Updater -->|Restart| Gateway["PicoClaw gateway service"]
        Updater -->|Restart| Worker["Python queue service"]
        Checkout -->|Load skills| Gateway
        Gateway -->|On-demand update request| Updater
        Gateway -->|Run workspace tools| Tools["Python and browser tools"]
        Tools --> Bookmarks["SQLite bookmark library"]
        Tools --> Proxy["Proton VPN SOCKS proxy"]
        Gateway -->|Submit tasks and check results| Queue["Persistent JSON task state"]
        Worker <-->|Read and persist progress| Queue
    end

    Git -.->|Repository source| Updater
    Chat <-->|Requests and results| Gateway
    Gateway -->|Routine calls| Models["Azure-hosted model APIs"]
    Worker -->|Queued calls by profile| Models
    Proxy -->|Selected traffic| Web["Public websites"]
```

## Why I built my own

In the second half of 2026, Meta introduced Muse, a personal agent that runs in a dedicated cloud VM, and OpenAI introduced dots in ChatGPT, which can work from their own cloud computers. [Meta’s Muse announcement](https://about.fb.com/news/2026/09/introducing-muse-personal-ai-agent/) · [OpenAI’s dots announcement](https://openai.com/index/introducing-dots/)

PicoClaw was my experiment in building a personal agent around my own routines. Running it on a VM I manage let me pick the sources for my news brief, define what counts as a good bike deal, and decide which tasks warrant a stronger model. Building the tools also taught me where ordinary code and persistent state make the system more dependable.

It already saves me time on things I used to check by hand. I’d like to measure how often the cheaper model picks the right tool, how often searches produce verifiable results, and what each completed workflow costs.
