# DesignerUIX methods for Recall

Apply this checklist to the CLI and integration output. Do not build a GUI to satisfy it. Treat the cases below as acceptance criteria for changed behavior, not as evidence that an existing command or API already provides every label.

## 1. Microinteractions: make each retrieval outcome legible

Adapt [trigger → rule → feedback → repeat/escape](https://github.com/wondelai/skills/blob/main/microinteractions/SKILL.md) to a local query:

| Input or event | What the reader should be able to tell | Next action |
| --- | --- | --- |
| Supported question, relevant sources above cutoff | Answer mode and the provenance of the passages used; distinguish two domains with the same basename. | Locate the cited passage in the local corpus. |
| No relevant results above cutoff | No source supported this answer; a general fallback, if present, is not a citation. | Narrow the question or select another collection. |
| Local model unavailable | Generation error, distinct from a healthy retrieval with zero hits. | Check local runtime, then retry. |
| Repeated query | Cache use, if exposed, must not change how provenance or answer mode is described. | Compare modes and citations rather than exact prose. |

Do not print raw documents, personal paths or a similarity score as if it were confidence. Reproduce with fixed local, synthetic corpora and a stubbed model before a real LM Studio run.

## 2. Trunk Test: read output in isolation

Apply the [orientation test](https://github.com/wondelai/skills/blob/main/ux-heuristics/SKILL.md) to a CLI excerpt or integration response, without showing repository internals. Ask: what was answered, what collection or file supported it, and which claim lacks a source? Can the reader find the evidence starting from the displayed provenance alone? If no answer was grounded, the next action should be apparent without reading a traceback.

## 3. Lean UX: prove provenance and fallback are distinguishable

Adapt [the smallest-experiment approach](https://github.com/wondelai/skills/blob/main/lean-ux/SKILL.md). Hypothesis: the revised output helps a new user identify grounded versus fallback answers and find the correct passage. Use two domains with the same filename but conflicting fixture text; query one known fact and one absent fact. In a CLI regression assert that the known query names only evidence from the intended domain and the absent query has no fabricated citations. In a quick comprehension test, pass if a new reader identifies both modes and locates the grounded passage without coaching. Record the invocation, fixture and observed result on the PR; note separately whether LM Studio was used.
