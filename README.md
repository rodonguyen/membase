# MemBase

**Agent memory on a temporal knowledge graph, with an LLM that decides what to look up next.**

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/membase-still.png">
  <img alt="Line-art animation: an explorer follows a question through a memory graph. Search finds a person, expand_entity leads to a message, and expand_episode reveals a dated fact. Then a lightbulb shows there is enough evidence to answer." src="docs/images/membase.gif" width="800">
</picture>

Most memory systems search once and answer from whatever comes back. MemBase lets the model search again, follow entities, facts, and source messages through the graph, and stop when it has enough evidence. It also has a one-shot mode that uses the same graph, model, and answer step, so the effect of the extra retrieval can be measured directly.

> **Research question:** On the same knowledge graph, does letting an agent retrieve iteratively improve answers over a single search, and at what cost?

## Results

**Iterative retrieval raised accuracy from 76.10% to 78.25% on LoCoMo, using about 18 times the tokens.** The run covers all ten conversations and 1,540 scored questions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/locomo-dark.svg">
  <img alt="LoCoMo judge accuracy: MemCog 92.66, APEX-MEM 86.75, MemBase ReAct 78.25, MemBase one-shot 76.10, Zep updated run 75.14, Mem0g 68.44, Mem0 66.88, Zep as run by Mem0 65.99, A-Mem as run by Mem0 48.38" src="docs/images/locomo-light.svg">
</picture>

Accuracy is `J`, the percentage of answers an LLM judge marks correct using Mem0's judge prompt. Only the two MemBase scores come from this project, and they are a controlled comparison. The other scores are published results from different setups: MemBase uses one judge pass, Mem0 and MemCog average ten, and APEX-MEM averages three and answers with GPT-4o. Treat small gaps to other systems with caution.

Sources: [MemCog](https://arxiv.org/abs/2605.28046) · [APEX-MEM](https://arxiv.org/abs/2604.14362) · [Zep, updated run](https://www.getzep.com/blog/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/) · [Mem0, Mem0g, A-Mem, and Zep as run by Mem0](https://arxiv.org/abs/2504.19413)

### Accuracy by question type

| Question type | Questions | One-shot | ReAct | Gain (points) |
| --- | ---: | ---: | ---: | ---: |
| Temporal | 321 | 62.93 | **67.60** | **+4.67** |
| Open-domain | 96 | 62.50 | **65.62** | +3.12 |
| Single-hop | 841 | 83.47 | **85.14** | +1.67 |
| Multi-hop | 282 | 73.76 | **74.11** | +0.35 |
| **Overall** | **1,540** | **76.10** | **78.25** | **+2.15** |

### What it costs

| Per question | One-shot | ReAct | Ratio |
| --- | ---: | ---: | ---: |
| Mean retrieval rounds | 1 | 8.71 | ×8.7 |
| Mean total tokens | 2,430 | 43,055 | ×17.7 |
| Median latency | ≈ 6 s* | 25.4 s | ≈ ×4 |
| **Estimated LLM cost, all 1,986 questions** | **US$0.58** | **US$10.12** | **×17.4** |

Costs and rounds cover all 1,986 questions, including the adversarial ones that are not scored. Cost covers answering only, at `gpt-4o-mini` list prices with prompt caching.
\* Estimated as median answer time plus the median time of one graph search, because one-shot answers reuse the first ReAct search.

### Key findings

- **Retrieval helps most when the first search misses evidence.** ReAct gains 3.49 points on those questions, but only 0.66 when the first search already found everything, which happens about half the time.
- **Questions about dates gain the most.** The agent can follow a fact back to the dated message it came from.
- **More retrieval can also hurt.** ReAct fixed 69 one-shot answers and broke 36, a net gain of 33.
- **The agent explores more than it searches.** It made 13,668 expansion calls and chose to search again 1,641 times.

### Limitations

- **One benchmark:** each LoCoMo conversation fits in a modern model's context window, so it doesn't fully test retrieval. Whether the gain grows with longer histories is untested.
- **Evaluation:** there is one judge pass, by the same model that writes the answers, and the model version isn't pinned. No ablations were run.
- **Graph quality:** extraction can miss facts or get relative dates wrong.
- **Slow ingestion:** building the graph took about 28 hours for 5,882 messages, or about 17 seconds each.

**Read more:** [presentation slides](docs/MemBase-presentation.pdf) · [result files](results/README.md) · [notes on baseline systems](baselines/zep-mem0-memcog.md)

To recompute the accuracy table, rounds, tokens, and fixed/broken counts without API calls or dependencies:

```bash
python scripts/summarize_results.py
```

## How it works

```mermaid
flowchart LR
    C[Conversation] --> G[Graphiti extraction]
    G --> K[(Temporal graph<br/>in Neo4j)]
    Q[Question] --> S[First search]
    K --> S
    S -->|one-shot| A[Grounded answer]
    S -->|ReAct| D{Enough evidence?}
    D -->|yes| A
    D -->|no| T[Search or expand]
    K --> T
    T --> D
```

1. **Store:** [Graphiti](https://github.com/getzep/graphiti), used unmodified, turns each message into entities and dated facts. The original message is kept and stays searchable. When a fact is contradicted, the old version is marked invalid, not deleted.
2. **Retrieve:** the first search uses the question itself. In ReAct mode, the model then makes one tool call per round.
3. **Answer:** both modes pass the facts they found to the same answer step.

| Tool | What it returns |
| --- | --- |
| `search` | Matching facts, entity summaries, and original messages |
| `expand_entity` | Facts connected to an entity, and messages that mention it |
| `expand_edge` | A fact and the two entities it connects |
| `expand_episode` | Entities and facts extracted from one message |

---

# Technical details

## Quick start

You need Python 3.12, [Neo4j Community 5.26](https://neo4j.com/docs/operations-manual/5/installation/) with JDK 21, and an [OpenRouter](https://openrouter.ai/) API key. Storing and asking make paid API calls.

```bash
git clone https://github.com/rodonguyen/membase.git
cd membase
python3.12 -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env            # add your OpenRouter key and Neo4j login
```

Start Neo4j and make sure the login matches `.env`. The example password is for local use only. Then store a fact and ask about it:

```bash
python -m membase store "I live in Brisbane" --group demo
python -m membase search "Where do I live?" --group demo
python -m membase ask "Where do I live?" --group demo --mode oneshot
python -m membase ask "Where do I live?" --group demo --mode react
```

`--group` keeps each conversation's memory separate.

## Configuration

| Setting | Value used for the results |
| --- | --- |
| Graph engine | `graphiti-core` 0.30.2 on Neo4j Community 5.26 |
| Extraction, retrieval, answer, and judge model | `openai/gpt-4o-mini` via OpenRouter |
| Embeddings | `qwen/qwen3-embedding-8b`, 4,096 dimensions |
| Search results | Up to 10 facts, 10 entity summaries, and 10 messages |
| ReAct limits | 30 rounds, with at most 50 new facts per round |

Model, embedding, and Neo4j settings are in [`.env.example`](.env.example). Set the round limit with `--max-rounds`.

## Run the benchmark

Start with a small limit: a full run takes a long time and costs money. First, download the data using the [LoCoMo instructions](data/locomo/README.md). Then ingest one conversation. This stores all of its messages, 419 for `conv-26`:

```bash
python scripts/ingest_one.py locomo --id conv-26
```

`ingest_one.py` skips messages it has already stored, so you can rerun it after an interruption. Rerunning `python -m membase bench-ingest` stores them again.

Try two questions:

```bash
python -m membase bench-ask locomo --id conv-26 --mode react --limit 2 \
  --log data/runs/trial/hypotheses.jsonl \
  --metrics data/runs/trial/metrics.jsonl
```

Then run the whole conversation in both modes and judge the answers. One-shot answers are generated from each ReAct run's first search:

```bash
python -m membase bench-ask locomo --id conv-26 --workers 20 --judge \
  --derive-oneshot data/runs/locomo/conv-26-oneshot \
  --log data/runs/locomo/conv-26/hypotheses.jsonl \
  --metrics data/runs/locomo/conv-26/metrics.jsonl
```

Repeat for each conversation: `conv-26`, `conv-30`, `conv-41`, `conv-42`, `conv-43`, `conv-44`, `conv-47`, `conv-48`, `conv-49`, and `conv-50`. New runs are saved in `data/runs/`, which git ignores. Completed questions are skipped on a rerun.

To build Markdown and HTML reports from the saved answers and judge labels:

```bash
python -m membase.bench_report \
  --log data/runs/locomo/conv-26/hypotheses.jsonl \
  --metrics data/runs/locomo/conv-26/metrics.jsonl \
  --judge-log data/runs/locomo/conv-26/bench-judge.jsonl
```

**How scoring works:** following Mem0, `J` excludes the 446 adversarial questions (category 5), because 444 of them have no gold answer. Reports also include token F1, which measures word overlap. It barely changes between modes (0.225 for one-shot, 0.226 for ReAct).

**LongMemEval:** the code can also ingest and ask [LongMemEval-S](data/longmemeval/README.md) questions, but this project has no full benchmark result for it.

## Project structure

| Path | Contents |
| --- | --- |
| [`membase/`](membase) | Command-line app, graph access, ReAct loop, benchmark, and judge |
| [`scripts/`](scripts) | Resumable ingestion, one-shot generation, and results summary |
| [`results/`](results) | LoCoMo answers, judge labels, and metrics |
| [`docs/`](docs) | Presentation slides and figures |
| [`baselines/`](baselines) | Notes on Zep, Mem0, and MemCog |
| [`data/`](data) | Dataset download instructions and LongMemEval evaluation scripts |
| [`tests/`](tests) | Unit tests |

Run the tests with `python -m pytest`. They don't need Neo4j or an API key.

## Troubleshooting

- **Connection refused on port 7687:** Neo4j isn't running or hasn't finished starting. Wait for `Started.` in its console.
- **`Target entity not found in nodes for edge relation`:** this is a Graphiti warning. The message is still stored.

## Acknowledgements

MemBase was built by Rodo Nguyen at Griffith University. It uses [Graphiti](https://github.com/getzep/graphiti) and [Neo4j](https://neo4j.com/), and is evaluated on [LoCoMo](https://github.com/snap-research/locomo). The agent loop is based on [ReAct](https://arxiv.org/abs/2210.03629), and the judge prompt comes from [Mem0](https://arxiv.org/abs/2504.19413).

## License

The project's code is available under the [MIT License](LICENSE). It does not cover third-party material:

- **LoCoMo:** the sample in `membase/fixtures/` and the gold answers in `results/` come from [LoCoMo](https://github.com/snap-research/locomo) by Maharana et al., under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use). The sample is an excerpt. The results pair gold answers with MemBase's answers, which may also draw on the conversations.
- **LongMemEval:** the evaluation scripts in `data/longmemeval/` come from [LongMemEval](https://github.com/xiaowu0162/LongMemEval), copyright © 2024 Di Wu, under its [MIT License](data/longmemeval/LICENSE).
