# Baseline RAG Evaluation — V1.0

## Project

Agentic-Chatbot-using-LangGraph

## Configuration

- **architecture:** Agentic RAG
- **framework:** LangGraph
- **generator_model:** qwen3:4b-instruct
- **evaluator_model:** qwen3:4b-instruct
- **provider:** Ollama
- **embedding_model:** nomic-embed-text
- **embedding_dimension:** 768
- **vector_store:** FAISS
- **index_name:** faiss_index
- **search_type:** similarity
- **chunk_size:** 1000
- **chunk_overlap:** 200
- **top_k:** 4
- **generator_temperature:** 0.3
- **generator_context_window:** 8192
- **evaluator_temperature:** 0.0
- **evaluator_max_tokens:** 4096
- **ragas_version:** 0.4.4

## Evaluation Dataset

- Total questions: 30
- Answerable questions: 22
- Unanswerable questions: 5
- General chat questions: 3

## Traditional Retrieval Metrics

| Metric | Score |
|---|---:|
| total_questions | 22 |
| mean_precision_at_k | 0.3864 |
| mean_recall_at_k | 0.7311 |
| mrr | 0.6136 |
| hit_rate | 0.8636 |
| average_latency_seconds | 0.0448 |

## RAGAS Evaluation

| Metric | Mean Score | Coverage |
|---|---:|---:|
| context_precision | 0.6932 | 100.00% |
| context_recall | 0.9318 | 100.00% |
| faithfulness | 0.8527 | 100.00% |
| answer_relevancy | 0.8906 | 100.00% |
| answer_correctness | 0.5637 | 100.00% |

## Agent Tool Selection

| Metric | Value |
|---|---:|
| total_questions | 30 |
| evaluated_questions | 30 |
| correct_selections | 28 |
| tool_selection_accuracy | 0.9333 |
| coverage | 1.0000 |

## Hallucination and Abstention

| Metric | Value |
|---|---:|
| total_questions | 5 |
| abstention_accuracy | 1.0000 |
| grounded_abstention_rate | 0.6000 |
| strict_safe_abstention_rate | 0.2000 |
| fabrication_rate | 0.0000 |
| unsupported_claims_rate | 0.8000 |
| required_tool_miss_rate | 0.4000 |
| average_latency_seconds | 8.7129 |

## Performance Evaluation

| Metric | Agent (seconds) | RAGAS (seconds) |
|---|---:|---:|
| mean | 42.2272 | 259.8382 |
| median | 40.0815 | 222.6585 |
| min | 21.9130 | 136.9068 |
| max | 75.8475 | 522.4355 |
| sum | 928.9988 | 5716.4405 |
| p95 | 68.0420 | 382.6780 |

## Key Findings

- High estimated context recall.
- Comparative questions require retrieval improvements.
- Answer correctness requires further investigation.
- Required tool calls are sometimes skipped.
- Unsupported claims remain an important limitation.
- Local evaluation is computationally expensive.

## Limitations

- Small evaluation dataset from one PDF book.
- Page-based relevance labels are not exhaustive.
- The same local LLM is used for generation and evaluation.
- LLM judge scores may vary across repeated runs.
- Reference answers may be shorter than generated answers.
- Manual abstention evaluation contains only five cases.
- Tool selection is evaluated using a single available tool.
- The evaluation agent is isolated from the full backend.
- Kernel crash occurred after evaluation; saved results were recovered.

## Recommended Improvements

- Hybrid Search
- Cross-Encoder Reranking
- Query Rewriting
- Multi-Query Retrieval
- Hallucination Detection
- Citation Verification
- Conditional Tool Routing
- LLM Optimization
