# Advanced RAG V2.0 — Evaluation Report

## Project Overview

**Project:** Agentic-Chatbot-using-LangGraph
**Version:** 2.0
**Status:** Evaluation completed

## Selected Retrieval Pipeline

Query Rewriting → Hybrid Search (FAISS + BM25) → Weighted RRF → Cross-Encoder Reranking → Top 4 Chunks

## Evaluation Dataset

- Total questions: 30
- Answerable questions: 22
- Unanswerable questions: 5
- Valid RAGAS scores: 110

## Standalone Retrieval Results

| Metric | Baseline V1.0 | Advanced V2.0 |
|---|---:|---:|
| precision_at_4 | 0.3864 | 0.4091 |
| recall_at_4 | 0.7311 | 0.7689 |
| mrr | 0.6136 | 0.9015 |
| hit_rate | 0.8636 | 0.9545 |
| average_latency | 0.1307 | 1.7630 |

## Actual Agent Retrieval Results

| Metric | Baseline V1.0 | Advanced V2.0 |
|---|---:|---:|
| precision_at_4 | 0.3977 | 0.3977 |
| recall_at_4 | 0.7614 | 0.7576 |
| mrr | 0.6629 | 0.8788 |
| hit_rate | 0.9091 | 0.9545 |

## RAGAS Evaluation

| Metric | Baseline V1.0 | Advanced V2.0 | Relative Change |
|---|---:|---:|---:|
| context_precision | 0.6932 | 0.8523 | +22.95% |
| context_recall | 0.9318 | 1.0000 | +7.32% |
| faithfulness | 0.8527 | 0.8858 | +3.87% |
| answer_relevancy | 0.8906 | 0.9196 | +3.26% |
| answer_correctness | 0.5637 | 0.7526 | +33.51% |

## Agent Performance

| Metric | Baseline V1.0 | Advanced V2.0 |
|---|---:|---:|
| total_questions | 22.0000 | 22.0000 |
| rag_tool_usage_rate | 1.0000 | 1.0000 |
| context_coverage | 1.0000 | 1.0000 |
| average_contexts | 4.0000 | 4.0000 |
| average_response_words | 173.8636 | 168.4091 |
| average_latency | 42.2272 | 46.6191 |
| median_latency | 40.0815 | 43.7493 |
| p95_latency | 68.0420 | 59.1975 |
| total_latency | 928.9988 | 1025.6199 |

## Tool Selection Evaluation

| Metric | Baseline V1.0 | Advanced V2.0 |
|---|---:|---:|
| total_questions | 30.0000 | 30.0000 |
| correct_selections | 28.0000 | 26.0000 |
| incorrect_selections | 2.0000 | 4.0000 |
| accuracy | 0.9333 | 0.8667 |

## Abstention Evaluation

| Metric | Baseline V1.0 | Advanced V2.0 |
|---|---:|---:|
| abstention_rate | 1.0000 | 1.0000 |
| grounded_abstention_rate | 0.6000 | 0.2000 |
| strict_safe_abstention_rate | 0.2000 | 0.2000 |
| fabrication_rate | 0.0000 | 0.0000 |
| unsupported_claims_rate | 0.8000 | 0.8000 |
| tool_miss_rate | 0.4000 | 0.8000 |
| average_latency | 8.7129 | 13.0849 |

## Engineering Decisions

- Adopt hybrid semantic and BM25 retrieval.
- Adopt weighted reciprocal rank fusion.
- Adopt cross-encoder reranking.
- Adopt local LLM query rewriting.
- Defer multi-query retrieval after pilot evaluation.
- Preserve baseline and advanced evaluation results.
- Address document tool routing and grounding in the next development phase.

## Limitations

- Small single-book evaluation dataset.
- The same dataset was used for pipeline selection and evaluation.
- Page-based relevance labels are incomplete.
- The same local LLM was used for generation and automated evaluation.
- Abstention evaluation contains only five cases.
- Abstention labels are based on manual review.
- Latency measurements may be affected by model loading and execution conditions.
- Tool selection regression was observed.
- Backend and frontend integration is pending.

## Next Phase

Hallucination Detection V3.0

The next phase will address document tool routing, answer grounding, and safe abstention.