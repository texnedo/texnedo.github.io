---
name: draft-article-from-transcript
description: Turn raw transcripts, spoken notes or text drafts about a technical project into personal, logically structured article drafts for this repository, grounded in accessible source code and experiment artifacts. Use for drafting or substantially revising a project article when transcript fidelity and technical evidence review matter; do not use for ordinary copyediting alone.
---

# Draft an Article From a Transcript

Create two distinct deliverables:

1. A clean article draft that preserves the author's reasoning, voice, and useful detail while giving the story a logical sequence.
2. An editorial review containing evidence limits, questionable or contradictory material, and everything materially removed or compressed.

The transcript is the primary source for the author's experience, intentions, and interpretation. Code and experiment artifacts are the primary sources for implementation and measured-result claims. Do not let one source silently overwrite the other.

## Establish the source set

- Locate the transcript or notes, any existing draft, the relevant project repository, and saved experiment artifacts. Inspect repository guidance and a few current articles before drafting.
- If inputs are not named, search the accessible workspace for likely sources. Ask only when a missing source or competing project choice would materially change the article.
- Record the project commit or experiment snapshot when available. Current code does not prove how an older experiment ran.
- Work from existing artifacts by default. Do not modify project code, rerun costly experiments, access external systems, or manufacture missing results merely to enrich an article. Small read-only or reproducibility checks are appropriate when they are safe and directly resolve a claim.
- Treat transcripts as potentially noisy: transcription errors, repeated passages, unfinished sentences, and out-of-order thoughts are normal.

## Build a coverage ledger before writing

Split the transcript into meaningful idea units rather than editing it sentence by sentence. Track each unit as one of:

- **Included**: represented directly in the draft.
- **Merged**: combined with a repeated or closely related point without losing unique meaning.
- **Deferred**: useful material better suited to a follow-up article or a section outside the requested scope.
- **Omitted**: removed with a specific reason.
- **Flagged**: uncertain, strange, internally inconsistent, or in tension with project evidence.

Capture motivation, expectations, decisions, alternatives, failed attempts, surprises, implementation details, measurements, caveats, and future plans. Exact verbal repetition can be collapsed, but a repeated idea with new nuance is not a duplicate. Every material unit that is not included must appear in the editorial review.

Use this ledger as working analysis; do not insert it into the article.

## Ground technical claims

Classify claims before verifying them:

- **Personal account**: what the author wanted, expected, noticed, chose, or learned. Preserve the transcript's meaning; never invent motivation, emotion, chronology, or certainty.
- **Implementation claim**: what the system or code does. Verify the relevant definition and execution path, configuration, defaults, and edge conditions.
- **Measured result**: what an experiment observed. Trace it to saved outputs, logs, reports, or datasets and retain the conditions that make the number meaningful.
- **Interpretation**: what the evidence may explain or suggest. Present it as interpretation, not as a measured fact.
- **Future work**: what is proposed rather than implemented or measured. Keep tense explicit.

Prefer evidence in this order when sources disagree:

1. Raw saved results, logs, manifests, and immutable experiment outputs.
2. The configuration and code snapshot tied to that run.
3. Project experiment reports and checked analysis derived from those outputs.
4. Current code and current documentation.
5. Transcript recollection for technical facts.

This order does not decide questions about personal intent or experience; the transcript remains authoritative for those.

For measurements, preserve the metric definition, baseline, workload or dataset, sample size, hardware when relevant, units, run or artifact identifier, and uncertainty or failure count when available. Recalculate derived values when practical. Do not report extra decimal precision, causal explanations, or broad generalizations that the artifacts do not support.

Use code and data to deepen points already relevant to the author's story. Add an implementation detail, table, example, or result only when it helps explain a decision, turning point, or conclusion. Include negative and inconclusive findings when they influenced the reasoning; do not select only successful results.

## Handle strange or contradictory material

Check for:

- contradictions within the transcript;
- transcript claims that conflict with code, configuration, or results;
- disagreements between code, documentation, reports, and raw outputs;
- implausible values, unit or denominator mismatches, unexplained outliers, and reversed comparisons;
- chronology that cannot fit the recorded commits or runs;
- current behavior being presented as behavior of a historical experiment;
- claims that cannot be verified from the available project evidence.

Historical drift is not automatically a contradiction. State when the current implementation may simply be newer than the experiment snapshot.

Do not silently choose a side or repair the author's account. In the article, omit or carefully qualify a disputed factual claim. Use an inline `[AUTHOR CHECK: ...]` only when leaving the point out would make the draft misleading or incoherent; otherwise keep the issue solely in the editorial review.

For each flagged issue, provide the transcript location or short excerpt, the conflicting artifact with a file and line range or run identifier when possible, why it matters, and how the draft treated it.

## Shape the narrative without flattening the voice

- Find the article's actual spine from the material. A common shape is motivation or question, approach, decisions and turning points, results, limitations, and what comes next, but do not force that formula when another sequence fits better.
- Reorder whole ideas to make dependencies, chronology, and cause-and-effect clear. Add transitions only when supported; do not invent a causal link to smooth the prose.
- Keep the voice personal and first-party. Use “I” where ownership matters—motivation, choices, expectations, reactions, and lessons—but let technical explanations use direct subjects so every sentence does not begin with “I.”
- Preserve the author's level of confidence, characteristic phrasing when clear, curiosity, and candid uncertainty. Clean speech disfluencies and grammar without turning the prose into marketing copy, a generic tutorial, or an impersonal research paper.
- Retain concrete examples, debugging moments, tradeoffs, controls, failed paths, run identifiers, and caveats when they contribute to the reasoning. Prefer compression over deletion.
- Distinguish what was observed, what is inferred, and what is planned. Avoid retrospective certainty that was not present in the transcript or evidence.
- Explain unfamiliar project mechanics at the level needed for the story. Do not paste documentation into the draft or let code exposition crowd out the author's experience.

## Follow this repository's article conventions

- Articles live in `projects/*.md`; `_config.yml` supplies the `article` layout.
- Use front matter with `title`, quoted `date` in `YYYY-MM-DD` form, `summary`, and `tags`. Use the requested publication date; do not infer an experiment date from file modification times.
- Keep summaries factual and specific rather than promotional.
- Store article images under `projects/images/` and reference them as `./images/<name>`. Add a chart or diagram only when it materially improves the explanation.
- Mermaid diagrams are supported. Keep diagram claims subject to the same verification standard as prose.
- Follow the current articles' Markdown and reference-link style. Prefer links pinned to the relevant commit for code and result evidence when a commit is known.
- Do not mix editorial review notes into a publishable article file. Return them separately or write them to a non-published location explicitly requested by the user.

When revising an existing article, preserve sound material and unrelated user edits. Do not overwrite the file merely to impose a different style.

## Deliver the editorial review

Use these sections after or alongside the draft:

### Questions and inconsistencies

For every flagged item, report:

| ID | Transcript claim/location | Project evidence | Why it matters | Draft treatment / decision needed |
| --- | --- | --- | --- | --- |

Include unverified claims here even when no direct contradiction was found. If there are none, say so.

### Removed, merged, or deferred material

Report every material transcript unit not represented independently in the draft:

| Transcript location | Material | Disposition | Reason |
| --- | --- | --- | --- |

Use concrete reasons such as exact repetition, merged with a named section, outside the article's scope, contradicted by a named artifact, or unverifiable with available evidence. “For brevity” alone is not enough. If nothing material was removed, say so.

### Evidence and limits

List the important code paths, commits, run artifacts, reports, and data used to refine or verify the article. Note missing snapshots, ambiguous metrics, unpinned sources, or claims left dependent on the author's recollection. This is an audit trail, not a dump of every file opened.

## Final quality pass

Before delivery, compare the draft against both the transcript and evidence:

- Every main reasoning step and unique useful detail is included or accounted for in the review.
- Reordering improved logic without changing the author's meaning or inventing transitions.
- The article reads as a first-person technical story without repetitive “I” constructions.
- Numbers, units, comparisons, code behavior, chronology, and links are supported by the cited snapshot or clearly qualified.
- Observations, interpretations, and plans remain distinguishable.
- Suspicious or contradictory material is visible in the review and not asserted as settled fact.
- The article stands on its own without requiring the reader to see the editorial review.
