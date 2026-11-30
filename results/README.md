# LoCoMo results

Pooled output from all ten LoCoMo conversations: 1,986 questions in each mode, 1,540 of them scored. Category 5 (adversarial) is not scored.

| File | Contents |
| --- | --- |
| `locomo/<mode>/hypotheses.jsonl` | Question id, category, model answer, and gold answer |
| `locomo/<mode>/bench-judge.jsonl` | Judge label for each answer |
| `locomo/<mode>/metrics.jsonl` | Rounds, tool calls, tokens, and timing. Full prompts and responses are removed. |

`<mode>` is `react` or `oneshot`. One-shot answers reuse the first search from the matching ReAct run, so their `total_seconds` covers only the answer call. The one-shot latency in the main README adds the median time of one graph search.

Run `python scripts/summarize_results.py` from the repository root to recompute the headline numbers.

Gold answers come from [LoCoMo](https://github.com/snap-research/locomo). They are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use), not this repository's MIT license.
