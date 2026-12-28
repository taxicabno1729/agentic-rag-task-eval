# Agentic RAG Task Evaluation Harness

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Evaluation harness for **agentic retrieval-augmented generation** systems:
retrieval, grounding, refusal, and task-success metrics measured end-to-end.

Built for **AI Engineer (internal tool)** and **Data Scientist** roles requiring:
- Agentic RAG pipelines (embeddings, vector stores, hybrid search, reranking)
- Evaluation harnesses (groundedness, latency, task success, refusals)

## Why this exists

Hiring teams at AI-native companies (e.g. AI Infra teams) routinely ask:

> "Do you have production RAG with agent harnesses, evaluation, benchmarks?"

This project answers with a reproducible harness rather than prose.

## Features

- **Hybrid retrieval** — dense (FAISS / embedding) + sparse (BM25) with
  Reciprocal Rank Fusion (RRF) fusion.
- **Source-grounded retrieval** — citations per chunk (`[AML-01]` style).
- **Agentic loop** — LangGraph state machine: decide → retrieve → ground → answer.
- **Refusal policy** — answers must cite retrieved chunks or the agent refuses.
- **Evaluation metrics**:
  - **Groundedness** — answer statements must overlap with retrieved context.
  - **Task success** — answer must directly address the question.
  - **Latency** — retrieval + generation wall-clock time.
  - **MRR** — mean reciprocal rank of retrieved chunks.
  - **Refusal accuracy** — unanswerable questions correctly refused.

## Quick start

```bash
pip install -r requirements.txt
python -m src.main --benchmark
python -m src.main --questions "What recall rate does the entity resolution system achieve?" "How much manual effort was reduced by LLM automation?"
python -m src.main --interactive
```

## Corpus

Documents cover AML / on-chain compliance research:

- Entity resolution & taint analysis (EVM, UTXO, SVM)
- Multi-hop fund tracing across bridge protocols (Wormhole, Stargate, Hop, CCTP)
- LLM automation of compliance report generation
- A/B testing on alert prioritization
- Tokenomics modeling & governance dashboards

Each chunk is assigned a citation (e.g. `[AML-01]`) used for grounding checks.

## Project structure

```
src/
├── agent.py          # LangGraph agentic loop (decide → retrieve → ground → answer)
├── retriever.py      # FAISS + BM25 + RRF hybrid retrieval
├── evaluator.py      # Groundedness, task success, latency, MRR, refusal metrics
├── data/
│   └── sample_documents.py  # AML/on-chain corpus chunks
└── main.py           # CLI: benchmark, interactive, single-question
tests/
└── test_evaluator.py  # Metric unit tests
```

## Evaluation results (synthetic corpus, deterministic mock LLM/judge)

Committed artifacts (`results_baseline.json`, `results_postrerank_baseline.json`,
`results_postrerank.json`):

| Metric | Value | Artifact |
|---|---|---|
| Groundedness rate | 100% | `results_baseline.json` |
| Task success rate (answerable) | 70% (7/10) | `results_baseline.json` |
| MRR | 1.00 | `results_baseline.json` |
| Refusal rate (unanswerable) | **0/5 — open gap** | `results_baseline.json` |
| Context precision, reranker off (mock judge) | 0.0494 | `results_postrerank_baseline.json` |
| Context precision, reranker on (mock judge) | **0.0568** | `results_postrerank.json` |
| RAGAS mock score, reranker off → on | 0.1003 → **0.1074** | same pair |
| Faithfulness / context recall / answer relevancy | 1.000 / 1.000 / 0.0567 (unchanged) | same pair |

Reranked run: `BAAI/bge-reranker-base` via `sentence-transformers`, 16 s benchmark time (`benchmark_time`) for the
full 15-question run (model load + scoring), deterministic across reruns.

```bash
RERANKER_OFF=1 python3 -m src.main --ragas --output results_postrerank_baseline.json
python3 -m src.main --ragas --output results_postrerank.json
```

Both artifacts include a `retriever` block:

```json
{"reranker_requested": true, "reranker_model": "BAAI/bge-reranker-base",
 "reranker_available": true, "reranker_error": null}
```

**Read honestly:** the judge is a word-overlap mock, not a real LLM; the reranker
lifts mock context precision by 0.7 pp (4.9% → 5.7%) on a corpus where context
recall is saturated at 1.0. A silent model-load failure earlier produced a
baseline-looking "post-rerank" run (`reranker_available: false`); only runs whose
artifact records `reranker_available: true` count as reranked. The class now
records `load_error` instead of swallowing the exception. Refusal (0/5) remains
the bigger open defect.

## Roadmap

- [ ] Integrate real embedding model (e.g. MiniLM, BGE)
- [ ] Integrate real LLM (e.g. GPT-4o, Claude) via OpenAI/Anthropic APIs
- [ ] Add agentic workflow (multi-hop: planner → sub-retrievers → synthesis)
- [ ] Add FAISS persistence / incremental index
- [ ] Add LangSmith / agentic trajectory tracing

## License

MIT
