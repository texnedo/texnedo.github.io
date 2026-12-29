---
title: Building a personal Telegram agent with PicoClaw
date: '2026-12-26'
summary: How I used PicoClaw and Telegram to run scheduled market scans, stock checks, and news briefs on a small Azure VM.
tags: [AI agents, PicoClaw, Telegram]
---

Reading about OpenClaw made me wonder how an AI agent might fit into my routine outside work and coding. The idea was to give it workflows it could run on a schedule, from scanning product listings for deals that matched my criteria to monitoring stocks and sending news briefs through Telegram. I could also message it directly to save an article. The challenge was to keep those workflows running on a tight budget while controlling what the agent could do on the machine.

The experiment runs on a small Azure Linux VM. [PicoClaw](https://github.com/sipeed/picoclaw) is a lightweight agent written in Go. Telegram handles requests and results, and a private GitHub repository holds the skills, scripts, and versioned settings. The PicoClaw gateway and queue worker call models deployed in Microsoft Foundry (formerly Azure AI Foundry) over an API. [Microsoft Foundry on Azure](https://azure.microsoft.com/en-us/products/ai-foundry/)

## Starting with a bookmark library

The first workflow was simple. Forward a link in Telegram and the bot saves it with a short summary, category, and tags in a SQLite database on the VM. When I ask for that distributed systems article from a few weeks ago, a Python helper searches the database and gives the model a shortlist.

![PicoClaw showing saved links from the bookmark library in Telegram](./images/picoclaw_bot_1.png)

The bookmark library set the pattern for the other skills. I build and test the tools locally with Codex and a stronger coding model. In Telegram, a cheaper model interprets the request and chooses a tool. Python handles the database queries and writes.

Getting the cheaper model to use the tools consistently took several rounds of refining the skill instructions and trying them in Telegram. The queue skill, for example, spells out when to hand off a job, what the JSON should contain, and which command to run from the workspace. Those details matter when the agent has a small set of permitted operations to work with.

## News briefs exposed the limits of a live chat turn

The briefing follows the topics and sources I care about, from AI and distributed systems to economics and politics. The news skill starts with feeds and search results, groups duplicate coverage, and checks the most relevant stories against accessible sources. Short source notes keep the synthesis prompt manageable, and the Telegram brief includes links to the coverage. The digest can also arrive as a voice message.

![A personalized news briefing from PicoClaw in Telegram](./images/picoclaw_bot_3.png)

An Azure rate limit (since the goal was to keep the project under strict budget control) halfway through a brief could end the entire chat turn. A small Python queue lets that work continue in the background. The agent submits a JSON task with a list of calls and a model profile. A separate `systemd` service runs the calls one at a time, saves progress and results to disk, and picks up pending work after a restart. It paces calls against rolling request and token limits and schedules retries when the provider throttles it. A periodic heartbeat checks for completed jobs and delivers the results back to Telegram.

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

The queue uses DeepSeek and GPT-5 for background jobs. The agent requests a profile such as `default` or `deep`, and the worker maps it to a deployment configured in its environment. The `deep` profile is reserved for demanding synthesis and points to this GPT-5 deployment.

```dotenv
LLM_QUEUE_PROFILE_DEEP_AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-5-2025-08-07
```

Compact source notes and a cap on the requested completion size help control spend. The worker estimates token usage before each call and records the provider’s reported usage when available. The queue’s per-minute limits keep requests within the configured rate.

![Microsoft Foundry dashboard showing GPT-5-mini request counts and prompt and completion token usage](./images/picoclaw_bot_4.png)

*Microsoft Foundry usage for the GPT-5-mini deployment on December 26–27, 2026. The dashboard shows 150 requests and 1.23 million tokens, including 1.19 million prompt tokens.*

## Deal searches and trip planning

For sport equipment or other deals, the agent checks the actual product page for the right size and compares fit and components against my requirements. A trip-planning run used Playwright to compare lodging near Schweitzer and Mt. Bachelor, checking dates, occupancy, total cost, and cancellation terms on booking pages. The agent returns a shortlist, and I handle any purchase or reservation. The setup also checks campground availability and sends stock alerts.

## Where web access breaks down

Web access turned out to be one of the biggest limits. Enough sites challenged or blocked browser requests from the VM’s Azure IP to leave gaps in shopping, travel, and news searches. On accessible sites, a rendered browser can check prices and inventory that only appear after JavaScript runs.

For now, selected browser sessions and HTTP checks go through a local SOCKS proxy backed by Proton VPN. Those requests use a non-Azure IP, while Telegram and model API calls stay on the VM’s normal route. That helps with some sites. When a page requires a login, presents a CAPTCHA, or still denies access, the agent turns to another source where possible and marks the missing details as unverified.

## How the VM runs and updates the agent

After local testing, skill and config changes go into the private Git repository. A `systemd` timer checks for updates, and a path watcher lets me request an immediate pull and restart through Telegram. The host-side updater uses its own deploy key, pulls with a fast-forward-only policy, and restarts the gateway and queue worker. A scheduled check restarts the services when the checked-out commit changes.

The file and shell tools are scoped to a restricted `workspace/` directory. The agent can submit queue jobs through a Python helper or write a structured config-update request and read the result. The host service accepts a specific `pull-config` action and owns the deploy key and restarts. Live model settings and credentials stay in the VM’s service configuration. The bookmark database and queue state stay on the VM as runtime data.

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
    Gateway -->|Routine calls| Models["Microsoft Foundry model APIs"]
    Worker -->|Queued calls by profile| Models
    Proxy -->|Selected traffic| Web["Public websites"]
```

## Why I built my own

In the second half of 2026, Meta introduced Muse, a personal agent that runs in a dedicated cloud VM, and OpenAI introduced dots in ChatGPT, which can work from their own cloud computers. [Meta’s Muse announcement](https://about.fb.com/news/2026/09/introducing-muse-personal-ai-agent/) · [OpenAI’s dots announcement](https://openai.com/index/introducing-dots/)

PicoClaw was my experiment in building an agent around my own routines. Running it on a VM I manage gave me control over the sources in my news brief, the criteria for local deals, and the actions the agent can take. It already saves me time on things I used to check by hand.

Next, I want to try newer, more capable models on the same workflows. The goal is to improve response quality and tool selection while keeping the bot within budget. Tracking how often the agent returns a verifiable result and what each completed workflow costs will give me a way to compare.
