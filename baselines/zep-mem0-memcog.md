# Baselines: Zep, Mem0, MemCog

What these three systems store, how that store is shaped, and the scores they publish. Numbers below are taken from the papers after parsing the arXiv HTML. They are the comparison point for this repo's Graphiti search, which today returns up to 10 fact edges, 10 entity summaries, and 10 raw episodes.

| Paper | arXiv | Store the model is shown |
| --- | --- | --- |
| Zep | [2501.13956](https://arxiv.org/abs/2501.13956) | Fact sentences with date ranges, plus entity summaries. Communities exist. Raw episodes are stored and not put in the published context string. |
| Mem0 | [2504.19413](https://arxiv.org/abs/2504.19413) | Flat natural-language memories. Mem0g adds a directed graph of entity nodes and labeled edges. |
| MemCog | [2605.28046](https://arxiv.org/abs/2605.28046) | A hierarchy of dimensions, pages, and sections, plus an overlay of typed links. The agent walks it. It is not a one-shot top-k list. |

## Zep

Graphiti inside Zep is three layers, not a flat triple store.

- **Episodes.** One raw message, text, or JSON, plus the speaker and the send time. Episodes are the non-lossy source. Episodic edges point from an episode to the entities extracted from it.
- **Semantic graph.** Entity nodes and edges between them. An edge carries a fact sentence, a predicate, and four times: created and expired in the system, and valid and invalid in the world. A new fact can invalidate an old edge. It does not delete it.
- **Communities.** Clusters of entities. Each community node holds a summary and a name used for search. New entities join a neighbour's community. Full rebuilds still happen later.

Entity nodes also store a summary. On extraction, the current message is read with the last `n` messages. The paper sets `n = 4` for two conversation turns. The speaker is always an entity. Names are embedded at 1024 dimensions (BGE-m3 in the experiments).

Search can return three lists: semantic edges, entity nodes, and community nodes. Cosine, BM25, and breadth-first search are all available, then a reranker (RRF, MMR, mention count, node distance, or a cross-encoder). The context string is built as:

- each edge: the fact, plus valid-from and valid-to
- each entity: `ENTITY_NAME: entity summary`
- each community: the summary

The sample template in the paper prints facts and entities. The constructor also defines community summaries. The experiments do not say they retrieved communities or raw episodes. Section 4 says the runs retrieved the 20 most relevant edges and the 20 most relevant entity nodes. The DMR paragraph later says the top 10 nodes and edges. Both sentences are in the paper.

Episodes stay in the graph so a fact can be traced back to the message. The paper says those links were not used in the reported experiments.

**DMR** (500 conversations, about 60 messages each). Judge accuracy:

| Memory | gpt-4-turbo | gpt-4o-mini |
| --- | --- | --- |
| Recursive summarization | 35.3% (reported by MemGPT) | |
| Conversation summaries | 78.6% | 88.0% |
| MemGPT | 93.4% | not reproduced |
| Full conversation | 94.4% | 98.0% |
| Zep | 94.8% | 98.2% |

The paper treats DMR as too easy: the whole chat fits in a modern context window.

**LongMemEval-S** (about 115k tokens per conversation). Judge is GPT-4o with the benchmark prompts. Zep's answer context is about 1.6k tokens.

| Memory | Model | Score | Latency | Context |
| --- | --- | --- | --- | --- |
| Full context | gpt-4o-mini | 55.4% | 31.3 s | 115k |
| Zep | gpt-4o-mini | 63.8% | 3.20 s | 1.6k |
| Full context | gpt-4o | 60.2% | 28.9 s | 115k |
| Zep | gpt-4o | 71.2% | 2.58 s | 1.6k |

gpt-4o-mini gains are largest on single-session-preference (30.0% to 53.3%), temporal reasoning (36.5% to 54.1%), multi-session (40.6% to 47.4%), and single-session-user (81.4% to 92.9%). Single-session-assistant falls (81.8% to 75.0%). Knowledge-update falls slightly for mini (76.9% to 74.4%) and rises for gpt-4o (78.2% to 83.3%). Construction uses `gpt-4o-mini-2024-07-18`. Embeddings and reranking use BGE-m3.

## Mem0

Two systems.

**Mem0** is a flat vector store of natural-language memories. It is not a graph. Each turn, the extractor sees a stored conversation summary, the last `m = 10` messages, and the new user/assistant pair. It writes candidate facts. Those facts are compared with the top `s = 10` similar memories. The model then ADDs, UPDATEs, DELETEs, or does nothing. The summary is a write-time aid. The thing retrieved at question time is the memory text, not the raw utterance and not an entity summary. The paper does not print a query-time top-k. It does report about 1,764 memory tokens in the answer context. The model is `gpt-4o-mini`.

**Mem0g** keeps those natural-language memories and adds a directed labeled graph in Neo4j. A node is an entity with a type (person, location, event, and so on), an embedding, and a creation time. An edge is a triple: source, relation label such as `lives_in`, and target. New triples that contradict an old one are marked invalid. They are not removed. Retrieval is two searches: from the query's entities, walk in-edges and out-edges; and embed the query and rank triple texts. The graph roughly doubles the store from about 7k tokens per conversation to about 14k.

**LoCoMo.** LLM-as-a-Judge (J), mean of 10 runs. Columns are single-hop, multi-hop, open-domain, temporal, then the overall score from their latency table.

| System | Single-hop J | Multi-hop J | Open-domain J | Temporal J | Overall J | Search p50 / p95 | Total p50 / p95 | Context tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mem0 | 67.13 | 51.15 | 72.93 | 55.51 | 66.88 | 0.148 s / 0.200 s | 0.708 s / 1.440 s | 1,764 |
| Mem0g | 65.71 | 47.19 | 75.71 | 58.13 | 68.44 | 0.476 s / 0.657 s | 1.091 s / 2.590 s | 3,616 |
| Zep, as run by Mem0 | 61.70 | 41.35 | 76.60 | 49.31 | 65.99 | 0.513 s / 0.778 s | 1.292 s / 2.926 s | 3,911 |
| OpenAI memory | 63.79 | 42.92 | 62.29 | 21.71 | 52.90 | no search | 0.466 s / 0.889 s | 4,437 |
| LangMem | 62.23 | 47.92 | 71.12 | 23.43 | 58.10 | 17.99 s / 59.82 s | 18.53 s / 60.40 s | 127 |
| A-Mem | | | | | 48.38 | 0.668 s / 1.485 s | 1.410 s / 4.374 s | 2,520 |

Full-context LoCoMo is about 26k tokens and about 72.9 J, with total p95 around 17 s. Mem0's abstract states a 26% relative J gain over OpenAI memory, about 2% higher overall J for Mem0g than Mem0, 91% lower p95 latency than full context, and more than 90% fewer tokens. In the body, Mem0g's overall J is the best retrieval score (68.44). Mem0 wins single-hop and multi-hop. Mem0g wins temporal. Zep wins open-domain in this paper's own run (76.60 J). Mem0 also says Zep's graph was over 600k tokens per conversation because every node stores a summary and every edge stores a fact, and that a search run immediately after ingest often failed until hours later.

## MemCog

MemCog argues that Zep-style and Mem0-style search still return a flat top-k list. Its store is a hierarchy plus a link overlay, and the agent walks it inside a ReAct loop capped at 6 tool calls.

- **Dimension.** A top-level bucket such as work, preferences, or relationships.
- **Page.** One topic inside a dimension.
- **Section.** A block on a page: title, summary, structured facts, related pages, time, and a confidence score.

Construction extracts facts from the conversation, clusters them into dimensions and pages, then writes sections. An update matches new facts to a page or makes a new page, then checks contradictions and confidence. The raw dialogue is the input. The stored unit is the fact inside a section, together with that section's summary. The paper does not describe returning the original utterance.

The overlay is not an entity-relation graph. It is four link types between pages: `related_to`, `temporal_next`, `caused_by`, `contrasts_with`.

Tools, instead of one search: `list_dimensions`, `browse_dimension`, `read_page`, `follow_link`. Each result includes links and where the page sits, so the next step can be chosen from the structure. A system prompt also tells the model to open memory on its own when a person, place, or topic matches, not only when the user asks a question.

Store construction uses GLM-5.1. Answer navigation is compared on GLM-5.1, GPT-4o-mini, and GPT-4.1-mini.

**LoCoMo**, overall LLM-judge accuracy:

| Backbone     | MemCog full | MemCog without the proactive prompt | MemCog without the link overlay |
| ------------ | ----------- | ----------------------------------- | ------------------------------- |
| GLM-5.1      | 89.83       | 89.48                               | 85.90                           |
| GPT-4o-mini  | 92.66       | 91.84                               | 90.32                           |
| GPT-4.1-mini | 92.98       | 92.87                               | 91.39                           |

The 92.98 figure is GPT-4.1-mini. On that row the category scores are single-hop 91.84, temporal 92.81, multi-hop 80.21, open-ended 94.89. The same table's cited baselines on GPT-4.1-mini are mem0 62.47, A-Mem 76.00, Zep 78.94, HyperMem 92.73, full context 89.00. Those Zep and mem0 cells are cited from other papers, not a new Graphiti run.

**LongMemEval**, GPT-4o as judge. MemCog full is 95.80 overall: knowledge-update 91.03, multi-session 92.48, single-assistant 98.21, single-preference 96.67, single-user 100.00, temporal 98.50. The table's cited Zep row is 71.20, matching Zep's own gpt-4o number. mem0 is cited at 67.80. Removing the proactive prompt drops MemCog to 95.00. Removing the link overlay drops it to 93.37.

**ProactiveMemBench** (500 triggers, GLM-5.1). MemCog full: Recall@5 59.51, LLM-judged precision 87.58, human-judged precision 91.02. Without the proactive prompt, Recall@5 falls to 44.90.

## What this repo does today

`search_facts` follows the Zep context shape and then adds the raw episode. One call returns dated fact edges, entity name plus summary, and the episode text when that sentence is not already listed. It does not search community summaries, and it does not walk the graph. `ask --mode react` may issue another search, up to 10 rounds. That loop decides whether the facts are enough. It does not browse dimensions or follow typed links the way MemCog does.

Mem0's LoCoMo table is the published head-to-head of a flat memory, a small graph, and Zep. Zep's own LongMemEval table is the published head-to-head of Graphiti search against full context. MemCog's tables use a different judge setup and a navigation loop, so a score next to Zep's 71.2 is not the same run.
