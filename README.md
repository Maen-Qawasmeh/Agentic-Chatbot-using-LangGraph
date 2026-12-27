# Agentic Chatbot using LangGraph

**An end-to-end single-agent AI assistant with tool calling, persistent conversational memory, advanced retrieval-augmented generation, answer verification, human approval, a streaming Streamlit interface, and a verified Docker-based cloud deployment with CI/CD and automatic rollback.**

Built by **Maen Qawasmeh — AI Engineer**.

![Python](https://img.shields.io/badge/Python-AI%20Engineering-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent%20Orchestration-1C3C3C)
![OpenAI](https://img.shields.io/badge/OpenAI-Cloud%20LLM-412991?logo=openai&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-111111)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Persistence-4169E1?logo=postgresql&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![RAGAS](https://img.shields.io/badge/RAGAS-Evaluation-5C6BC0)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-087EA4)
![Tests](https://img.shields.io/badge/Tests-118%20Passed-brightgreen)
![Coverage](https://img.shields.io/badge/Backend%20Coverage-85%25-brightgreen)
![Pytest](https://img.shields.io/badge/Testing-Pytest-blue)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![AWS EC2](https://img.shields.io/badge/AWS-EC2%20Deployment-FF9900)
[![CI Pipeline](https://github.com/Maen-Qawasmeh/Agentic-Chatbot-using-LangGraph/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Maen-Qawasmeh/Agentic-Chatbot-using-LangGraph/actions/workflows/ci.yml)
![CD](https://img.shields.io/badge/CD-Systemd%20%2B%20Rollback-238636)

**Deployment status:** AWS EC2 deployment, automated image updates, controlled rollback and external-device demo access have been validated. This remains a single-agent engineering demo, not a production-certified multi-user service.

[Docker Hub image](https://hub.docker.com/r/maenqawasmeh/agentic-chatbot) · [CI workflow runs](https://github.com/Maen-Qawasmeh/Agentic-Chatbot-using-LangGraph/actions)

## Table of contents

- [Overview](#overview)
- [Key capabilities](#key-capabilities)
- [System architecture](#system-architecture)
- [LLM providers: OpenAI and Ollama](#llm-providers-openai-and-ollama)
- [Agent tools](#agent-tools)
- [Memory and conversation management](#memory-and-conversation-management)
- [Advanced RAG](#advanced-rag)
- [Hallucination detection](#hallucination-detection)
- [Human-in-the-loop](#human-in-the-loop)
- [Frontend](#frontend)
- [Application Screenshots](#application-screenshots)
- [Evaluation methodology and results](#evaluation-methodology-and-results)
- [Testing and observability](#testing-and-observability)
- [Project structure](#project-structure)
- [Installation and configuration](#installation-and-configuration)
- [Docker deployment](#docker-deployment)
- [AWS cloud deployment and demo access](#aws-cloud-deployment-and-demo-access)
- [Continuous integration and deployment](#continuous-integration-and-deployment)
- [Usage examples](#usage-examples)
- [Development journey](#development-journey)
- [Security, limitations and future work](#security-limitations-and-future-work)
- [Author](#author)

## Overview

This project explores how to engineer an AI assistant that does more than generate conversational text. It can make tool-selection decisions, retrieve evidence from uploaded PDF documents, verify document-grounded answers, persist conversations across application restarts, and pause a simulated action until a human approves or rejects it.

The project evolved from a basic LangGraph workflow into an integrated application through iterative development, retrieval experiments, RAGAS evaluation, error analysis, backend/frontend integration, automated testing, containerization and a verified AWS EC2 deployment. GitHub Actions builds and publishes validated container images, and an EC2-side systemd timer automatically checks for updates and can restore the previous image after a failed deployment check.

Two LLM execution modes are supported:

- **Ollama** for local generation with Qwen3.
- **OpenAI** for API-based generation.

Both modes use local Ollama embeddings for the current document retrieval pipeline.

This is a single-agent engineering and evaluation project, not a multi-agent system or a production-certified service.

## Key capabilities

| Capability               | Implementation                                                                       |
| ------------------------ | ------------------------------------------------------------------------------------ |
| Agent orchestration      | LangGraph stateful graph and conditional tool routing                                |
| LLM provider selection   | OpenAI or Ollama through environment configuration                                   |
| Conversational memory    | Message history with LangGraph checkpointers                                         |
| Persistent storage       | PostgreSQL checkpoints and conversation metadata                                     |
| Chat management          | Automatic titles, rename, delete, activity-based ordering                            |
| External tools           | Web search, calculator, stock quotes, weather, traffic, football                     |
| Document Q&A             | PDF upload, chunking, local embeddings, per-thread FAISS index                       |
| Advanced retrieval       | Dense search, BM25, reciprocal rank fusion, cross-encoder reranking, query rewriting |
| Hallucination mitigation | Evidence-based LLM verification, one correction attempt, safe abstention             |
| Human approval           | Interrupt and resume for simulated stock purchases                                   |
| User interface           | Streamlit, chat history, PDF attachments, Markdown, streaming and retrieved sources  |
| Evaluation               | Page-level retrieval metrics, five RAGAS metrics, routing and abstention analysis    |
| Observability            | Optional LangSmith tracing                                                           |
| Validation               | 118 automated tests, 85% backend statement coverage and manual acceptance testing    |
| Containerized runtime    | Docker Compose with app, PostgreSQL and Ollama services and persistent volumes |
| CI/CD                    | GitHub Actions, Docker Hub, systemd-driven image deployment and automatic rollback |
| Cloud demo               | AWS EC2 with on-demand HTTPS demo access, tested from another device |

## System architecture

```mermaid
flowchart TD
    U["User"] --> UI["Streamlit frontend"]
    UI -->|"Message and optional PDF"| G["LangGraph agent"]
    UI -->|"PDF ingestion"| ING["PDF loader and chunking"]
    ING --> EMB["Ollama embeddings"]
    EMB --> IDX["Per-conversation FAISS index"]
    ING --> BM["BM25 corpus"]

    G <-->|"Checkpoints and chat state"| PG["PostgreSQL"]
    G --> ROUTE{"Document question?"}
    ROUTE -->|No| CHAT["Tool-aware LLM"]
    CHAT --> CHOICE{"Tool needed?"}
    CHOICE -->|Yes| TOOLS["External tools"]
    TOOLS --> CHAT
    CHOICE -->|Simulated purchase| HITL{"Human approval"}
    HITL -->|Approve or reject| CHAT
    CHOICE -->|No| OUT["Final response"]

    ROUTE -->|Yes| DOC{"Document available?"}
    DOC -->|No| ABS["Safe response or abstention"]
    DOC -->|Yes| REWRITE["Query rewriting"]
    REWRITE --> DENSE["Dense retrieval"]
    REWRITE --> SPARSE["BM25 keyword retrieval"]
    IDX --> DENSE
    BM --> SPARSE
    DENSE --> FUSE["Weighted RRF"]
    SPARSE --> FUSE
    FUSE --> CE["Cross-encoder reranking"]
    CE --> TOP["Top 4 evidence chunks"]
    TOP --> GEN["Grounded answer generation"]
    GEN --> VERIFY{"Verification enabled?"}
    VERIFY -->|No| OUT
    VERIFY -->|Yes| GRADE{"Evidence support?"}
    GRADE -->|Supported| OUT
    GRADE -->|Unsupported| FIX["Correct once and reverify"]
    FIX -->|Supported| OUT
    FIX -->|Unsupported or failure| ABS
    GRADE -->|Missing evidence or failure| ABS
    ABS --> OUT
    OUT --> UI
    G -.-> OBS["LangSmith traces (optional)"]
```

The graph is a conceptual overview of the implemented behavior, rather than a literal export of every internal node.

### Technology stack

- **Language:** Python.
- **AI orchestration:** LangChain, LangGraph, LangChain tool interfaces.
- **Generation:** OpenAI via `langchain-openai`; Qwen3 via `langchain-ollama`.
- **Embeddings:** Ollama `nomic-embed-text` (768-dimensional vectors observed in testing).
- **Document processing:** PyPDFLoader / pypdf and recursive text splitting.
- **Retrieval:** FAISS, rank-bm25, reciprocal rank fusion and Sentence Transformers CrossEncoder.
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L6-v2`, loaded from Hugging Face.
- **Persistence:** PostgreSQL, psycopg and LangGraph PostgresSaver.
- **UI:** Streamlit.
- **Evaluation:** RAGAS 0.4.4, pandas, NumPy, custom page-level metrics.
- **Tracing:** LangSmith.
- **Development:** Jupyter notebooks, VS Code, Git and a Python virtual environment.
- **Testing and CI:** Pytest, pytest-cov, PostgreSQL integration tests and GitHub Actions.
- **Containerization:** Docker Engine, Docker Compose, Python 3.12 slim Linux image, CPU PyTorch and non-root application user.
- **Registry and deployment:** Docker Hub, AWS EC2 (Ubuntu 24.04 LTS, Linux amd64), Bash, systemd service and timer.
- **Demo access:** SSH port forwarding for administration and on-demand Cloudflare Quick Tunnel for temporary HTTPS browser access.

## LLM providers: OpenAI and Ollama

The backend supports switching between local and cloud generation through environment variables, without rewriting the agent workflow.

| Component               | Local mode           | Cloud generation mode                                            |
| ----------------------- | -------------------- | ---------------------------------------------------------------- |
| Provider                | Ollama               | OpenAI                                                           |
| Generation model tested | `qwen3:4b-instruct`  | `gpt-6-luna` (the model ID used in the recorded connection test) |
| Authentication          | Local Ollama service | OpenAI API key                                                   |
| Embedding model         | `nomic-embed-text`   | `nomic-embed-text`                                               |
| Vector index            | Local FAISS          | Local FAISS                                                      |
| Reranker                | Local CrossEncoder   | Local CrossEncoder                                               |
| Persistence             | PostgreSQL           | PostgreSQL                                                       |

The initial RAG experiments and RAGAS benchmarks used the local Ollama setup. OpenAI support was integrated later and exercised through connection, query rewriting, hallucination detection, chatbot, HITL and RAG integration tests. The reported RAGAS results should not be interpreted as a new benchmark of the OpenAI configuration.

### Select OpenAI

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=
OPENAI_MODEL=gpt-6-luna
OPENAI_REASONING_EFFORT=none
```

Use a model ID available to your own API account and compatible with the backend's configured capabilities. Availability and billing can differ by account and model. API generation can incur charges.

### Select Ollama

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen3:4b-instruct
OLLAMA_BASE_URL=http://localhost:11434
```

### Local embeddings in both modes

```dotenv
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

Even if OpenAI is selected for answer generation, the current RAG implementation still needs a running Ollama service for embedding documents and queries. Retrieved document text may be sent to OpenAI for generation and verification when cloud generation is enabled.

## Agent tools

The final backend registered eight tools.

| Tool                  | Purpose                                                         | Integration               |
| --------------------- | --------------------------------------------------------------- | ------------------------- |
| `tavily_search`       | Web search for time-sensitive or external information           | Tavily                    |
| `calculator`          | Numeric expression evaluation with restricted functions         | simpleeval                |
| `get_stock_price`     | Latest available stock quote; not necessarily real-time         | Alpha Vantage             |
| `get_current_weather` | Weather lookup via location geocoding                           | OpenWeather               |
| `get_current_traffic` | Nearest verified road-segment traffic information               | TomTom                    |
| `get_football_info`   | Live matches, fixtures, team lookup and standings               | API-Football / API-SPORTS |
| `purchase_stock`      | Simulated stock purchase requiring human approval               | LangGraph interrupt       |
| `rag_tool`            | Retrieve relevant evidence from the conversation's uploaded PDF | Advanced RAG              |

External API credentials are loaded from environment variables. Tool code includes handling for missing credentials, invalid inputs, unavailable results, API failures and timeouts where applicable. The calculator uses a restricted expression evaluator instead of unrestricted Python `eval()`.

Stock-purchase actions are **simulations only**; no brokerage or real order execution is connected.

## Memory and conversation management

The initial workflow used a typed message state and LangGraph's `add_messages` reducer. Persistence development progressed from in-memory checkpoints through database-backed experimentation to the adopted PostgreSQL checkpointer.

- A unique thread ID identifies each chat.
- Messages and graph state are persisted with a PostgreSQL checkpointer.
- Conversation titles are created from the first meaningful message and can be renamed.
- Existing chats can be loaded without changing their last-activity ordering.
- Sending a message updates activity and moves the conversation toward the top of the sidebar.
- Empty chats are not saved as conversation entries.
- Deleting a conversation removes its metadata, checkpoints and associated local vector store (for supported thread IDs).
- Saved messages, titles, ordering and retrieved-source metadata were checked after application restart.
- Pending human approvals can be recovered by returning to the interrupted conversation.

Conversation metadata management is separated from checkpoint operations to avoid the shared-connection contention observed during development. Thread isolation was tested for document retrieval.

PostgreSQL is the selected persistence backend for the integrated application. SQLite remains relevant to earlier learning experiments; it is not the final persistence architecture.

## Advanced RAG

### Document ingestion

1. The user uploads a PDF, optionally together with a question in the chat input.
2. The PDF is parsed and split into text chunks.
3. Ollama generates vector representations of the chunks.
4. FAISS stores the per-conversation vectors and document metadata.
5. BM25 provides complementary keyword-based retrieval over the same corpus.
6. The assistant can answer using the uploaded document without requiring the user to resubmit the initial question.

The evaluation corpus was based on _Hands-On Large Language Models_ by Jay Alammar and Maarten Grootendorst. The existing evaluation index contained **908 chunks**, **768-dimensional vectors**, and a BM25 corpus with **111,535 tokens**. These counts describe the experimental corpus, not every uploaded document.

### Final retrieval pipeline

```mermaid
flowchart LR
    Q["User question"] --> R["Query rewriting"]
    R --> S["FAISS semantic search"]
    R --> B["BM25 keyword search"]
    S --> F["RRF fusion"]
    B --> F
    F --> C["Cross-encoder reranking"]
    C --> K["Top 4 chunks"]
    K --> A["Grounded generation"]
```

The selected retrieval approach was **query_rewritten_reranked**: query rewriting followed by hybrid retrieval and cross-encoder reranking.

- **Dense retrieval:** embeds queries and ranks semantically similar chunks in FAISS.
- **Sparse retrieval:** BM25 scores lexical matches.
- **Fusion:** reciprocal rank fusion combines ranked results without directly mixing incomparable BM25 and FAISS scores. Duplicate candidate chunks are merged at the document/chunk identity level.
- **Reranking:** a cross-encoder evaluates the query and each candidate passage together and reorders the candidate list.
- **Query rewriting:** an LLM reformulates a question into a more retrieval-friendly query; the original query is available as a fallback.
- **Final context:** four retrieved chunks are provided in the grounded-answer workflow.

For a ranked result set, weighted RRF uses the sum of the contributing retrievers' rank-based terms, each of the form `weight / (constant + rank)`. Equal-weight RRF was used in the illustrated hybrid experiment.

The method comparisons below show why the final pipeline includes reranking rather than assuming hybrid search alone is sufficient.

### Multi-query experiment

A multi-query pilot generated the original question plus two reformulations and fused the candidate sets before reranking. On four difficult questions it produced 21–30 unique candidates per question, but the final page recall did not improve relative to the rewritten-and-reranked pipeline. It also increased processing time.

For this benchmark, the single rewritten-query pipeline was retained instead of adding multi-query overhead. Multi-query retrieval remains an experimental technique, not a claimed improvement in the deployed workflow.

## Hallucination detection

The final verification stage was developed after the V2 advanced RAG benchmark highlighted residual unsupported claims and document-routing failures.

```mermaid
flowchart TD
    Q["Document-related question"] --> R["Required document retrieval"]
    R --> E{"Evidence available?"}
    E -->|No| S["Safe abstention"]
    E -->|Yes| D["Generate grounded draft"]
    D --> V["LLM evidence grader"]
    V -->|Supported| A["Accept answer"]
    V -->|Unsupported| C["Correct answer once"]
    C --> V2["Verify corrected answer"]
    V2 -->|Supported| A
    V2 -->|Unsupported or invalid| S
    V -->|Invalid verification| S
```

The grader evaluates an answer against retrieved evidence and returns a verdict, unsupported claims, a reason and validation information. When unsupported claims are detected, the model can regenerate a corrected answer once. A failed correction, invalid verification or insufficient evidence leads to a conservative response rather than unlimited retries.

The system includes a document-routing guardrail to avoid skipping retrieval merely because a requested fact appears unknown to the model. General questions and unrelated external tools do not unnecessarily go through PDF verification.

Two RAG modes were tested:

- **Advanced RAG:** retrieval and generation with verification disabled.
- **Verified RAG:** retrieval, generation, evidence verification and bounded correction.

Retrieved sources are exposed as supporting evidence, not as independently guaranteed citations. Internal verification details, correction counters and used-tool diagnostics can remain in development traces rather than being shown in the ordinary user interface.

Verification is an LLM-based mitigation layer, not a guarantee of factual truth or zero hallucinations.

## Human-in-the-loop

The simulated `purchase_stock` tool demonstrates a human approval boundary for actions.

```mermaid
sequenceDiagram
    participant U as User
    participant A as LangGraph agent
    participant T as Purchase simulation
    participant P as PostgreSQL checkpoint
    U->>A: Simulate buying 10 shares of AAPL
    A->>T: Call purchase_stock
    T->>P: Persist interrupted graph state
    T-->>U: Request human approval
    U->>A: Approve or reject
    A->>T: Resume with decision
    T-->>A: Simulated result
    A-->>U: Confirm approval or cancellation
```

The workflow uses LangGraph `interrupt()` and `Command(resume=...)` with the original thread ID. Approval and rejection were exercised in both CLI and Streamlit, including recovering a pending approval after application restart.

No real trading takes place. Ordinary questions and read-only tool calls do not need this approval.

## Frontend

The Streamlit application integrates document Q&A and the general agent into a single conversational interface.

- Chat input with PDF attachment support and immediate display of the submitted message/file.
- Per-conversation document retrieval; a new chat does not automatically reuse another thread's PDF.
- Streaming assistant responses; the OpenAI integration improved the perceived responsiveness in local testing.
- Markdown rendering and formatted mathematical content.
- Named conversation sidebar with rename and delete controls.
- Most-recent-message activity ordering, preserved after restart.
- Retrieved sources displayed alongside document answers.
- HITL approval and rejection controls.
- Conversation restoration after reopening the application.

Verified RAG may need to finish evidence checking before releasing the final answer. This can add waiting time compared with ordinary token streaming; no claim is made that all internal drafts are streamed to the user.

## Application Screenshots

### Chat Interface

A conversational AI interface supporting Markdown,
structured responses, and streaming output.

![Chat Interface](assets/screenshots/chat-interface.png)

---

### External Tool Calling

Retrieving live weather information through an external API.

![Tool Calling](assets/screenshots/tool-calling.png)

---

### Advanced RAG

Document-grounded question answering using hybrid search,
query rewriting, and cross-encoder reranking.

![Advanced RAG](assets/screenshots/pdf-rag.png)

---

### Retrieved Sources

Displaying retrieved evidence and PDF page references
for transparent document-grounded responses.

![Retrieved Sources](assets/screenshots/retrieved-sources.png)

---

### Hallucination Detection and Safe Abstention

Avoiding unsupported answers when the retrieved
document evidence is insufficient.

![Safe Abstention](assets/screenshots/safe-abstention.png)

---

### Conversation Management

Persistent conversations with automatic titles,
renaming, deletion, and activity-based ordering.

![Conversation Management](assets/screenshots/conversation-management.png)

---

### Human-in-the-Loop

The agent pauses simulated stock purchases and
requires explicit human approval before proceeding.

#### Approval Required

![Approval Required](assets/screenshots/hitl-approval.png)

#### Approved

![Approved](assets/screenshots/hitl-approved.png)

#### Rejected

![Rejected](assets/screenshots/hitl-rejected.png)

> All stock purchases are simulations.
> No real financial transactions are executed.

## Evaluation methodology and results

Evaluation was a central development activity, not simply a post-development demo.

### Golden dataset

| Category                        | Questions |
| ------------------------------- | --------: |
| Direct document questions       |        12 |
| Comparative questions           |         5 |
| Multi-hop questions             |         5 |
| Unanswerable document questions |         5 |
| General questions               |         3 |
| **Total**                       |    **30** |

The 22 answerable document questions are RAG_001–RAG_022. The five unanswerable questions are RAG_023–RAG_027; the remaining three evaluate general routing.

Reference answers, page labels, retrieved contexts, generated responses, tool calls and latency were collected. Page-level retrieval and RAGAS were evaluated on the 22 answerable questions. Tool selection and abstention were evaluated on the broader dataset where appropriate.

### Retrieval metrics

- **Precision@4:** proportion of the four retrieved slots matching reference-page labels under the experiment's page-matching protocol.
- **Recall@4:** proportion of distinct reference pages retrieved.
- **MRR:** mean reciprocal rank of the first reference-page hit.
- **Hit rate:** fraction of questions with at least one reference-page hit.

Reference-page labels are a proxy for relevant evidence. A chunk on another page may still correctly answer a question; duplicate pages and the distinction between chunks and pages must be considered when interpreting the metrics.

### Retrieval development: comparison of six methods

Results below are reported from the standalone retrieval experiments on 22 answerable questions, with final top-k = 4.

| Retrieval method                              | Precision@4 |   Recall@4 |        MRR |   Hit rate | Avg. retrieval latency |
| --------------------------------------------- | ----------: | ---------: | ---------: | ---------: | ---------------------: |
| Semantic (V1)                                 |      0.3864 |     0.7311 |     0.6136 |     0.8636 |               0.1307 s |
| BM25                                          |      0.3182 |     0.5758 |     0.6742 |     0.7727 |               0.0036 s |
| Hybrid (RRF)                                  |      0.3409 |     0.6439 |     0.7727 |     0.8182 |               0.0335 s |
| Semantic + reranking                          |      0.3864 |     0.7462 |     0.8636 |     0.9091 |               0.3620 s |
| Hybrid + reranking                            |      0.3977 |     0.7462 |     0.8864 |     0.9091 |               0.3850 s |
| **Query rewriting + hybrid + reranking (V2)** |  **0.4091** | **0.7689** | **0.9015** | **0.9545** |           **1.7630 s** |

Relative to semantic retrieval:

| Metric      |     V1 |     V2 | Relative change |
| ----------- | -----: | -----: | --------------: |
| Precision@4 | 0.3864 | 0.4091 |           +5.9% |
| Recall@4    | 0.7311 | 0.7689 |           +5.2% |
| MRR         | 0.6136 | 0.9015 |          +46.9% |
| Hit rate    | 0.8636 | 0.9545 |          +10.5% |

Reference-page hits increased from **19/22 to 21/22**. The latency figures were measured in individual experimental runs; warm-up and caching effects mean they should not be treated as a controlled hardware performance comparison.

Hybrid search alone improved MRR but reduced recall and hit rate relative to semantic retrieval. Cross-encoder reranking improved ranking further, and query rewriting recovered one additional failed question with no recall degradation on the 22-question retrieval experiment. The selected method trades extra retrieval latency for better ranking and coverage.

### Retrieval failure analysis

The original three complete reference-page misses were:

| ID      | Question topic                       | Observation                                                                                                             |
| ------- | ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| RAG_008 | How dense retrieval works            | Related pages were retrieved, but reference page 250 was missed. Page 248 contained a relevant explanation.             |
| RAG_015 | Token embeddings vs. text embeddings | Reranking promoted page 83 into the top four.                                                                           |
| RAG_020 | Chatbot memory and query rewriting   | Advanced retrieval recovered query-rewriting evidence on page 277; the full reference-page set was still not recovered. |

RAG_016 (dense retrieval vs. cross-encoder reranking) was also investigated after reranking missed its reference pages. Query rewriting recovered page 250, changing page recall from 0 to 0.5 for that case.

RAG_008 remained the only full page-label miss in the selected standalone V2 experiment. This did not necessarily indicate an absence of answer-supporting evidence: the adjacent and overview pages could contain the requested concept.

### End-to-end retrieval evaluation

A separate agent run measured the pages actually collected during answer generation. Its results are reported separately from the standalone retrieval benchmark.

| Metric             | Baseline V1 | Advanced V2 |
| ------------------ | ----------: | ----------: |
| Precision@4        |      0.3977 |      0.3977 |
| Recall@4           |      0.7614 |      0.7576 |
| MRR                |      0.6629 |      0.8788 |
| Hit rate           |      0.9091 |      0.9545 |
| Mean agent latency |   42.2272 s |   46.6191 s |
| P95 agent latency  |   68.0420 s |   59.1975 s |

Here, recall slightly decreased while ranking quality and hit rate improved. Both agent runs used four contexts on average and called the RAG tool for all 22 answerable document questions. Mean response length decreased from approximately 174 to 168 words.

### RAGAS evaluation: V1 vs. V2

RAGAS was integrated through the local Ollama-based evaluator. A smoke test, judge validation cases, per-metric error handling and checkpoint recovery were used before completing the full evaluation.

| Metric             | Meaning                                                  | Baseline V1 | Advanced V2 | Relative improvement |
| ------------------ | -------------------------------------------------------- | ----------: | ----------: | -------------------: |
| Context Precision  | Relevance and ranking of retrieved evidence              |      0.6932 |      0.8523 |               +23.0% |
| Context Recall     | Reference-answer claims supported by retrieved evidence  |      0.9318 |      1.0000 |                +7.3% |
| Faithfulness       | Generated claims supported by retrieved evidence         |      0.8527 |      0.8858 |                +3.9% |
| Answer Relevancy   | Alignment between the response and user question         |      0.8906 |      0.9196 |                +3.3% |
| Answer Correctness | Factual and semantic agreement with the reference answer |      0.5637 |      0.7526 |               +33.5% |

**Evaluation coverage:** 22/22 answerable questions, five metrics per question, 110/110 valid metric scores for each version. Baseline scores were retained rather than overwritten by later experiments.

RAGAS Context Recall measures answer support and is distinct from page-based Recall@4. Therefore, a RAGAS recall score of 1.0 is not proof that all annotated pages were retrieved.

#### Results by question category

| Category        | Context precision V1 / V2 | Context recall V1 / V2 | Faithfulness V1 / V2 | Answer relevancy V1 / V2 | Answer correctness V1 / V2 |
| --------------- | ------------------------- | ---------------------- | -------------------- | ------------------------ | -------------------------- |
| Direct (12)     | 0.8333 / 0.9236           | 0.9167 / 1.0000        | 0.8658 / 0.9056      | 0.9051 / 0.9284          | 0.5581 / 0.7380            |
| Comparative (5) | 0.3167 / 0.7500           | 1.0000 / 1.0000        | 0.8925 / 0.8622      | 0.9123 / 0.9334          | 0.4521 / 0.8100            |
| Multi-hop (5)   | 0.7333 / 0.7833           | 0.9000 / 1.0000        | 0.7817 / 0.8617      | 0.8340 / 0.8847          | 0.6888 / 0.7302            |

Comparative questions saw the largest improvement in answer correctness, although their average faithfulness decreased. Overall, answer correctness improved on 16 of 22 questions and decreased on six. Faithfulness improved on nine, decreased on seven and was unchanged on six. Four V2 answers were flagged for targeted inspection (RAG_006, RAG_012, RAG_013 and RAG_018).

#### Evaluation reliability and recovery

- Resolved an incompatible RAGAS/LangChain import environment and used RAGAS 0.4.4 for the completed benchmark.
- Tested the five metrics with a smoke sample and confirmed finite values.
- Evaluated the judge on reference, concise, detailed, partial, incorrect, hallucinated and irrelevant answers.
- Detected an invalid Answer Correctness score caused by a maximum-token output limit; a retry produced a valid score.
- Used saved agent responses and per-metric checkpoints to resume evaluation without regenerating completed responses.
- Recovered all 22 saved responses and 22 evaluation records after a notebook kernel crash.

LLM-as-judge scores can vary across repeated runs, prompts and answer detail. The validation set was small and used during development; results are descriptive, not a statistically independent production accuracy guarantee.

### Tool selection and abstention

Tool routing was evaluated on all 30 Golden Dataset questions. The five unanswerable document questions were also reviewed for abstention behavior.

| Metric                                             | Baseline V1 | Advanced V2 |
| -------------------------------------------------- | ----------: | ----------: |
| Correct tool selections                            |       28/30 |       26/30 |
| Tool selection accuracy                            |      93.33% |      86.67% |
| Unanswerable questions using the required RAG tool |         3/5 |         1/5 |
| Abstention rate                                    |        100% |        100% |
| Grounded abstention rate                           |         60% |         20% |
| Strict safe abstention rate                        |         20% |         20% |
| Fabricated requested specifications                |          0% |          0% |
| Unsupported-claim rate                             |         80% |         80% |
| Required-tool miss rate (unanswerable subset)      |         40% |         80% |

The V2 retrieval improvements did not fix tool selection by themselves. V2 skipped the required RAG tool for four unanswerable document questions. Some refusals made unsupported claims about the world or incorrectly said that the attached PDF was unavailable. These observations motivated the V3 document-routing guardrail and evidence verification.

### V3: targeted hallucination detection evaluation

V3 was intentionally evaluated on a smaller, targeted regression set rather than repeating the full RAGAS benchmark.

| Result                                             | Observed value |
| -------------------------------------------------- | -------------: |
| Targeted cases completed                           |          10/10 |
| Document questions routed to RAG                   |            9/9 |
| General question correctly bypassed RAG            |            1/1 |
| Correct targeted routing (V2)                      |           6/10 |
| Correct targeted routing (V3)                      |          10/10 |
| Document responses accepted by the evidence grader |            9/9 |
| Corrections performed                              |              1 |
| Citation mismatches identified                     |              3 |
| Maximum allowed correction attempts per answer     |              1 |

The subset included four previously flagged answerable questions, all five unanswerable document questions and one general question. RAG_018 required a correction; the final version was accepted by the grader. The targeted unanswerable cases all invoked document retrieval and refused to invent the requested model specifications.

There were still **three citation mismatches** in the final report. Grader acceptance is not independently verified factual correctness; V3 was not tested with a fresh full-dataset RAGAS run and must not be compared against the V1/V2 RAGAS averages as though it were.

## Testing and observability

### Automated testing and software quality

The project includes a Pytest-based automated testing suite covering individual backend components and their integration. Tests use controlled substitutes for external models and APIs, while exercising the real LangGraph workflow, PDF processing, FAISS, BM25, rank fusion and an isolated PostgreSQL database where appropriate.

#### Latest local test results

| Metric | Result |
| --- | ---: |
| Unit tests | 101 |
| Integration tests | 17 |
| Total automated tests | 118 |
| Passed tests | 118 |
| Failed tests | 0 |
| Backend statement coverage | 85% |
| Covered statements | 789 / 932 |

The full suite passed locally in 18.90 seconds in the latest reported run, with one warning. Execution time varies by machine and environment. These numerical results reflect the recorded local suite. The automated suite and Docker build also passed in GitHub Actions; the CI workflow enforces a minimum backend statement coverage threshold of 80%.

#### Test architecture

| Layer | Scope |
| --- | --- |
| Unit tests | LLM provider selection, tools, HITL, retrieval functions, verification, memory and agent routing |
| Workflow integration | LangGraph routing, actual tool execution, verified and unverified RAG paths, missing-document handling, state reset |
| RAG integration | Real PDF loading, text chunking, FAISS indexing and reload, dense search, BM25 and rank fusion; deterministic embeddings and mocked model predictions |
| PostgreSQL integration | Real conversation metadata, checkpoint recovery using a new connection, and deletion |
| Streaming integration | Incremental message chunks, node updates, tool execution and HITL interrupt/resume |
| Live checks | Optional real-service checks kept outside automatic Pytest discovery |

Shared fixtures provide mock services, temporary paths, unique thread IDs and in-memory checkpoints where appropriate. PostgreSQL-dependent tests are opt-in and use an isolated temporary database rather than the application's conversation database.

#### Backend statement coverage

| Backend module | Coverage |
| --- | ---: |
| `chatbot.py` | 68% |
| `hallucination.py` | 95% |
| `hitl.py` | 100% |
| `llm.py` | 100% |
| `memory.py` | 97% |
| `rag.py` | 91% |
| `state.py` | 100% |
| `tools.py` | 82% |
| **Total** | **85%** |

| Testing stage | Backend coverage |
| --- | ---: |
| Initial unit testing | 52% |
| Extended unit testing | 70% |
| Unit and integration testing | 85% |

Statement coverage does not measure LLM factual accuracy, frontend coverage or production security. The fake models deliberately make automated checks reproducible rather than assessing model quality.

#### Install development dependencies

```bash
python -m pip install -r requirements-dev.txt
```

#### Run unit tests

```bash
python -m pytest tests/unit/ -v
```

Expected: 101 passed.

#### Run automated tests without PostgreSQL

```bash
python -m pytest tests/ -v
```

Expected: 115 passed, 3 skipped. The three PostgreSQL integration tests require explicit opt-in. The default `python -m pytest` uses the unit test directory configured in `pytest.ini`.

#### Start the isolated PostgreSQL test database

With Docker Desktop or Docker Engine running:

```bash
docker run -d \
  --name agentic-chatbot-test-db \
  --rm \
  -e POSTGRES_DB=agentic_chatbot_test \
  -e POSTGRES_USER=test_user \
  -e POSTGRES_PASSWORD=test_password \
  -p 127.0.0.1:55432:5432 \
  postgres:18
```

```bash
docker exec agentic-chatbot-test-db \
  pg_isready -U test_user -d agentic_chatbot_test
```

The credentials above are disposable, local test credentials only. The container is bound to loopback on port 55432, separate from the normal application database. No modification of the project's `.env` is needed.

#### Run all automated tests

```bash
RUN_POSTGRES_TESTS=1 python -m pytest tests/ -v
```

Expected: 118 passed.

#### Generate coverage reports

```bash
RUN_POSTGRES_TESTS=1 python -m pytest tests/ \
  --cov=backend \
  --cov-report=term-missing \
  --cov-report=html \
  --cov-report=xml
```

Reports include a terminal summary, `htmlcov/index.html` and `coverage.xml`. Generated coverage and cache files are gitignored. The CI workflow uploads test and coverage reports as an artifact.

#### Manual live checks

Live scripts are stored in `tests/live/` using the `check_*.py` naming convention, outside normal Pytest discovery. They can require actual model services, API credentials, model downloads or a locally supplied PDF. They are not included in the 118 automated test results. The reorganized scripts have been syntax-checked; a new full live run has not been reported.

| Script | Purpose |
| --- | --- |
| `check_ollama.py` | Local Ollama connection |
| `check_openai.py` | OpenAI provider connectivity and usage |
| `check_postgres.py` | Test database connectivity |
| `check_conversation_management.py` | Conversation creation, rename and deletion |
| `check_advanced_rag.py` | Real PDF ingestion and retrieval |
| `check_hallucination.py` | Live answer verification and abstention |
| `check_rag_integration.py` | End-to-end RAG workflow with a new test PDF thread |
| `check_streaming.py` | Streaming on a new test thread |

Run these manually from the repository root when the relevant service is available. For example:

```bash
python -m tests.live.check_ollama
```

For the OpenAI check, a valid API key and configured model are required; this may incur API charges:

```bash
LLM_PROVIDER=openai python -m tests.live.check_openai
```

Database-dependent live checks require the isolated database environment before importing the backend. A Bash example for the database connectivity check:

```bash
POSTGRES_HOST=127.0.0.1 POSTGRES_PORT=55432 \
POSTGRES_DB=agentic_chatbot_test POSTGRES_USER=test_user \
POSTGRES_PASSWORD=test_password \
python -m tests.live.check_postgres
```

Use the same isolated environment for the conversation-management, streaming and RAG integration live scripts. PDF-based checks require the locally obtained evaluation PDF. Live RAG checks can create local FAISS indexes under the ignored vector-store directory; test indexes may remain after the run. Do not execute live checks against production data.

When finished, stop the temporary test database:

```bash
docker stop agentic-chatbot-test-db
```

Because it was started with `--rm`, Docker removes the container on stop; this test database is disposable.

#### Earlier live integration results

The final OpenAI-based integration run passed verified document Q&A, RAG with verification disabled, general questions, calculator routing, missing-PDF handling, RAG state reset and PostgreSQL persistence.

The OpenAI connection smoke test returned a valid response and token-usage information. In a CLI regression test, the assistant also recalled which simulated stock purchase had been approved earlier in the conversation.

### Final manual acceptance checks

All 13 of the following checks were reported as passed in the final local acceptance run:

- [x] Human-readable conversation titles instead of UUIDs.
- [x] Rename conversations.
- [x] Delete conversations and associated data.
- [x] Open existing conversations without reordering them.
- [x] Move a conversation upward after a new message.
- [x] Avoid persisting empty conversations.
- [x] Render user messages with distinct styling.
- [x] Stream assistant responses.
- [x] Upload a PDF and answer using RAG.
- [x] Exercise hallucination detection.
- [x] Approve and reject simulated actions through HITL.
- [x] Preserve titles and ordering after restart.
- [x] Preserve messages and retrieved sources after restart.

These are development and local acceptance checks, not a claim of full code coverage or production readiness.

### LangSmith observability

Optional LangSmith integration provides tracing of agent runs, tool calls and diagnostic information. The project uses a named tracing project and thread metadata to correlate interactions.

```dotenv
LANGSMITH_TRACING=false
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=Agentic-Chatbot-using-LangGraph
```

Enable tracing only when appropriate for the data being processed. Traces may contain user messages, document passages and tool outputs.

## Project structure

Key project files and directories:

```text
Agentic-Chatbot-using-LangGraph/
├── backend/
│   ├── chatbot.py                  # Agent graph, routing and CLI
│   ├── state.py                    # Graph state and message handling
│   ├── llm.py                      # Configurable LLM provider
│   ├── memory.py                   # PostgreSQL persistence and chat management
│   ├── tools.py                    # External tools
│   ├── rag.py                      # PDF ingestion and advanced retrieval
│   ├── hallucination.py            # Evidence verification and correction
│   └── hitl.py                     # Human approval workflow
├── frontend/
│   └── app.py                      # Streamlit application
├── notebooks/
│   ├── Chatbot_workflow.ipynb      # LangGraph workflow experiments
│   ├── tools_demo.ipynb            # Tool development
│   ├── rag_demo.ipynb              # RAG foundations
│   ├── rag_evaluation.ipynb        # Baseline retrieval and RAGAS evaluation
│   ├── advanced_rag.ipynb          # Retrieval experiments and V2 evaluation
│   └── hallucination_detection.ipynb # V3 targeted experiments
├── evaluation/
│   ├── datasets/
│   │   └── golden_dataset.json
│   ├── results/                    # Experimental results and checkpoints
│   └── reports/                    # Evaluation documentation
├── tests/
│   ├── conftest.py                 # Shared automated test fixtures
│   ├── unit/                       # 101 unit tests
│   ├── integration/                # 17 integration tests
│   └── live/                       # Optional manual live checks
├── assets/
│   └── screenshots/                # Application screenshots
├── .github/
│   └── workflows/
│       └── ci.yml                   # Automated tests, image build and conditional registry push
├── deploy/
│   ├── deploy.sh                    # Image update, validation and rollback
│   ├── agentic-chatbot-deploy.service # systemd one-shot deployment service
│   └── agentic-chatbot-deploy.timer   # Periodic update check
├── Dockerfile                      # CPU-only, non-root application image
├── compose.yaml                    # App, PostgreSQL and Ollama services
├── .dockerignore                   # Excludes local data and secrets from build context
├── .env.docker.example             # Docker environment template
├── .gitattributes                  # LF line endings for Linux deployment files
├── pytest.ini                      # Pytest discovery and markers
├── requirements-dev.txt            # Development and testing dependencies
├── data/                           # Local source data (gitignored)
├── vector_store/                   # Local conversation indexes (gitignored)
├── .env.example                    # Example configuration; no real keys
├── .gitignore
├── requirements.txt
└── README.md
```

Local PDF files, vector indexes, credentials, database contents and virtual environments are excluded from source control. Some notebooks and result files document earlier versions, so their configuration may differ from that of the current application.

## Installation and configuration

### Prerequisites

- Python and a virtual environment. Use a Python version compatible with the pinned dependencies.
- PostgreSQL running and accessible from the application.
- Ollama running locally (required for embeddings in both LLM modes).
- Internet access for package installation, initial reranker download and enabled cloud APIs.
- API credentials for whichever optional external tools or hosted models you intend to use.
- Sufficient memory and disk space for models, PDF indexes and dependencies.

The application was developed and tested on Windows using VS Code and Git Bash. Its containerized runtime was also validated on Linux amd64 and Ubuntu EC2.

### 1. Clone the repository

```bash
git clone https://github.com/Maen-Qawasmeh/Agentic-Chatbot-using-LangGraph.git
cd Agentic-Chatbot-using-LangGraph
```

For the containerized installation, clone the same repository and follow [Docker deployment](#docker-deployment).

### 2. Create and activate a virtual environment

Windows (Git Bash):

```bash
python -m venv .venv
source .venv/Scripts/activate
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project's pinned packages:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The requirements were prepared from the working development environment. Linux amd64 container builds were validated both in CI and on EC2; native installations on other operating systems and hardware may still require adjustments.

### 3. Configure the environment

```bash
cp .env.example .env
```

Edit the new local `.env` file. Do not commit it.

```dotenv
# LLM provider: openai or ollama
LLM_PROVIDER=openai
TEMPERATURE=0.3

# OpenAI
OPENAI_API_KEY=
OPENAI_MODEL=gpt-6-luna
OPENAI_REASONING_EFFORT=none

# Ollama
OLLAMA_MODEL=qwen3:4b-instruct
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=nomic-embed-text

# PostgreSQL
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=agentic_chatbot_db
POSTGRES_USER=postgres
POSTGRES_PASSWORD=

# LangSmith (optional)
LANGSMITH_TRACING=false
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=Agentic-Chatbot-using-LangGraph

# External tools (configure the services you use)
TAVILY_API_KEY=
ALPHA_VANTAGE_API_KEY=
OPENWEATHER_API_KEY=
TOMTOM_API_KEY=
API_SPORTS_KEY=
```

An external tool may require its credentials at startup depending on the installed integration. Configure the necessary services before running the complete agent.

### 4. Prepare PostgreSQL

Create an application database using your preferred PostgreSQL administration tool, for example in psql:

```sql
CREATE DATABASE agentic_chatbot_db;
```

Use suitable credentials and permissions in `.env`. The application initializes its checkpoint and conversation tables when the persistence module is loaded. A dedicated application database role with appropriate permissions is preferable to a shared superuser in hosted environments.

### 5. Prepare Ollama

Install Ollama if necessary and ensure its service is running. Pull the embedding model in either provider mode:

```bash
ollama pull nomic-embed-text
```

For local generation, also pull the configured chat model:

```bash
ollama pull qwen3:4b-instruct
```

Check the installed models:

```bash
ollama list
```

If the Ollama service is not already running, start it using the appropriate method for your installation. The Hugging Face cross-encoder is downloaded on initial use and may require additional time and disk space.

### 6. Verify the connections

Check Ollama and the configured local models:

```bash
ollama list
```

For local generation, optionally run:

```bash
python -m tests.live.check_ollama
```

For OpenAI generation, optionally use the provider-specific live check (a real API request may incur charges):

```bash
LLM_PROVIDER=openai python -m tests.live.check_openai
```

Verify the application's PostgreSQL host, port, database and credentials using your database administration tool or client. Database-dependent live checks intentionally require the separate test database; see [Testing and observability](#testing-and-observability) for setup and commands.

Ensure both the application database and the Ollama embedding service are reachable before testing the PDF workflow.

### 7. Start the application

From the project root:

```bash
python -m streamlit run frontend/app.py
```

For the terminal-based agent, including HITL:

```bash
python -m backend.chatbot
```

Upload a PDF through the application to create its conversation-specific index. The evaluation book is a separately obtained source; the repository does not need to distribute the original PDF to demonstrate the ingestion workflow.

## Docker deployment

The project provides a Docker Compose setup for the application and its local model and database dependencies. Docker eliminates the need to install the Python application dependencies directly on the host.

### Runtime services and storage

| Service | Runtime | Access |
| --- | --- | --- |
| `app` | Non-root Python 3.12 / Streamlit image with CPU PyTorch | Host loopback `127.0.0.1:8501` |
| `postgres` | PostgreSQL 18 | Internal Compose network, port 5432 |
| `ollama` | Digest-pinned Ollama image | Internal Compose network, port 11434 |

The services share a Compose bridge network. Inside the app container, PostgreSQL is addressed as `postgres` and Ollama as `http://ollama:11434`; `localhost` inside a container is not the host. Database and model ports are not published to the Internet.

The image is built from a Python slim base, installs pinned dependencies and CPU-only PyTorch, runs as a non-root user, and includes a Streamlit HTTP health check. Compose waits for the PostgreSQL and Ollama readiness checks before starting the app. The checks indicate service availability, not complete model or RAG correctness.

| Named volume | Purpose |
| --- | --- |
| `postgres_data` | PostgreSQL data and persistent chat checkpoints |
| `ollama_data` | Downloaded Ollama models |
| `app_data` | Application data and document-related storage |
| `vector_store` | Persisted conversation-specific FAISS indexes |
| `huggingface_cache` | Cached cross-encoder model files |

The named volumes survive ordinary container recreation and `docker compose down`. Do not use `down -v` or remove the volumes unless their contents can be discarded; persistence is not a substitute for backups.

### Run locally with Docker Compose

Prerequisites: Docker Engine or Docker Desktop with Compose, sufficient CPU, memory and disk, and network access for images and model downloads.

```bash
cp .env.docker.example .env.docker
```

Edit the copied file privately: configure `POSTGRES_PASSWORD` with a strong unique password, select `LLM_PROVIDER=ollama`, and supply credentials for any external tools you intend to use. Keep `.env.docker` out of version control. For a local source build retain the template's `APP_IMAGE=agentic-chatbot:local`. On Linux, use restrictive file permissions such as `chmod 600 .env.docker`.

```bash
docker compose --env-file .env.docker config --quiet
docker compose --env-file .env.docker up -d postgres ollama
docker compose --env-file .env.docker exec ollama ollama pull qwen3:4b-instruct
docker compose --env-file .env.docker exec ollama ollama pull nomic-embed-text
docker compose --env-file .env.docker up -d --build app
docker compose --env-file .env.docker ps
```

Open `http://localhost:8501`. Verify the HTTP server with:

```bash
curl -fsS http://127.0.0.1:8501/_stcore/health
```

The model downloads are required on a fresh volume; first-use reranker initialization can also take additional time and disk space.

### Use the prebuilt Docker Hub image

The CI-published Linux amd64 app image is available at [Docker Hub](https://hub.docker.com/r/maenqawasmeh/agentic-chatbot). Instead of building from source, set the following in the private Docker environment:

```dotenv
APP_IMAGE=maenqawasmeh/agentic-chatbot:latest
LLM_PROVIDER=ollama
```

After preparing the dependency services and models as above:

```bash
docker compose --env-file .env.docker pull app
docker compose --env-file .env.docker up -d --no-build app
```

Published images include `latest` and commit-derived `sha-<full-commit-sha>` tags. Deployment uses the resolved image digest for reproducibility rather than relying solely on the mutable `latest` tag.

## AWS cloud deployment and demo access

### Validated cloud environment

| Component | Observed deployment configuration |
| --- | --- |
| Cloud platform | Amazon EC2, Europe (Stockholm), `eu-north-1` |
| Host | Ubuntu Server 24.04 LTS, Linux amd64 |
| Instance | `m7i-flex.large`, 2 vCPUs, 8 GiB RAM |
| Root storage | 30 GiB encrypted gp3 EBS |
| LLM and embeddings | Ollama with Qwen3 4B Instruct and nomic-embed-text |
| Runtime | Docker Engine and Docker Compose |
| Persistence | PostgreSQL and Docker named volumes on the EC2 host |
| Administration | Restricted SSH access; AWS Systems Manager agent and Run Command were also verified |
| Access | Loopback-only app port with SSH forwarding, plus a temporary HTTPS demo tunnel when needed |

The Ollama models run on the EC2 CPU; demo visitors do not need to install Ollama or provide an LLM API key. External tools may still require configured API credentials and have their own usage limits.

```mermaid
flowchart LR
    V["Demo visitor"] -->|"HTTPS (on demand)"| T["Cloudflare Quick Tunnel edge"]
    A["Administrator"] -->|"Restricted SSH forwarding"| H
    subgraph EC2["AWS EC2 — Ubuntu"]
        T --> CF["cloudflared connector (on demand)"]
        CF --> H["127.0.0.1:8501"]
        H --> APP["Streamlit + LangGraph app"]
        subgraph NET["Private Compose bridge"]
            APP <-->|"Checkpoints and metadata"| PG["PostgreSQL"]
            APP <-->|"Generation and embeddings"| O["Ollama: Qwen3 / nomic-embed-text"]
        end
        PG --> PVD["PostgreSQL data"]
        O --> OVD["Ollama model data"]
        APP --> AVD["App data, FAISS, HF cache"]
    end
    APP -.->|"Optional API tools"| APIs["External services"]
```

The host address, private keys, credentials and active demo URL are intentionally omitted. For private administration, use SSH local port forwarding to the host's loopback app port. The temporary HTTPS demo was tested successfully from a separate device. The URL is shared individually by the project owner, not published here. It is not an authenticated access boundary: anyone with the URL can access the demo while it is running, and stored conversations are not isolated by authenticated user. Use non-sensitive test data and close demo access when it is no longer needed.

AWS CloudFront was evaluated as an alternative for a shareable AWS-hosted HTTPS endpoint; distribution creation is pending account verification and is **not** part of the validated deployment. AWS account limits, credits and resource usage vary. A running EC2 instance and retained storage may consume credits or incur charges under the applicable account plan.

### Cloud acceptance checks

| Check | Recorded result |
| --- | --- |
| Container startup | App, PostgreSQL and Ollama reported healthy |
| General conversation and calculator example | Correct introductory and arithmetic responses observed |
| Uploaded PDF retrieval | Retrieved-source display and correct answers to explicitly document-grounded questions |
| Missing document evidence | Agent abstained for a requested phone number absent from the test document |
| Restart persistence | Previously uploaded PDF context remained retrievable after app restart |
| HTTP health endpoint | HTTP 200 observed |
| External demo access | Successfully tested by the project owner from another device |

Cloud tests were targeted smoke and acceptance checks, not an exhaustive accuracy or load benchmark. Some ambiguous follow-up questions without an explicit PDF reference produced unsupported or incorrect values; explicit document-grounded retests succeeded. This remains a routing and grounding limitation worth investigating.

## Continuous integration and deployment

### GitHub Actions — continuous integration

The [CI workflow](.github/workflows/ci.yml) runs on pushes to `main` and feature branches, pull requests targeting `main`, and manual dispatches. The workflow uses least-privilege repository access for the checkout and separates testing from the Docker build.

1. Prepare Python 3.12, dependencies and a disposable PostgreSQL 18 integration-test service.
2. Run Pytest with PostgreSQL-dependent tests enabled, check the dependencies and enforce at least 80% backend statement coverage.
3. Upload test and coverage reports.
4. Build the Linux amd64 Docker image only after automated tests pass.
5. Smoke-test the image, including imports, CPU PyTorch and non-root execution.
6. Authenticate to Docker Hub using repository-configured credentials and publish the commit-derived tag and `latest` only on a successful push to `main`.

Registry authentication uses the repository variable `DOCKERHUB_USERNAME` and the GitHub Actions secret `DOCKERHUB_TOKEN`; the token itself must never be committed. Feature-branch builds validate the code and image without publishing the production `latest` tag.

### Pull-based continuous deployment

```mermaid
flowchart TD
    G["GitHub: push to main"] --> TEST["GitHub Actions: tests + coverage gate"]
    TEST --> BUILD["Build + smoke-test Docker image"]
    BUILD --> HUB["Docker Hub: latest + commit SHA tag"]
    TIMER["EC2: systemd timer"] --> CHECK["Pull latest and compare image IDs"]
    HUB --> CHECK
    CHECK --> SAME{"Image changed?"}
    SAME -->|No| SKIP["Keep running container"]
    SAME -->|Yes| BACKUP["Preserve current image and digest"]
    BACKUP --> DEPLOY["Recreate app only"]
    DEPLOY --> HEALTH{"App health check passes?"}
    HEALTH -->|Yes| PIN["Persist new image digest"]
    HEALTH -->|No| ROLLBACK["Restore previous image and mark failed candidate"]
```

The deployment mechanism is implemented in [deploy/](deploy/). The systemd service executes an administrator-installed copy of `deploy.sh` as a one-shot job. Its timer schedules an initial check after boot and subsequent checks approximately five minutes after the preceding job finishes.

The Bash script locks concurrent deployment runs, checks that the current app is healthy and sufficient disk space remains, pulls the configured registry image, compares the current and downloaded image IDs, and skips recreation when they match. When an update is available, it preserves the currently running image for rollback, recreates only the app service, waits for container readiness and checks the HTTP endpoint. On success it persists the new digest in the private Docker environment. On a handled failed deployment check it attempts to recreate the prior image and records the failed digest to avoid immediately retrying it.

PostgreSQL and Ollama remain running during normal app-only updates, and named volumes are retained. A brief app interruption is possible during recreation. This is not a zero-downtime or high-availability deployment.

AWS Systems Manager was verified for manual administration. GitHub-to-AWS OIDC was evaluated but was unavailable under the account's current features, so the project uses pull-based deployment without long-lived AWS access keys in GitHub Actions. Changes to Compose infrastructure or the administrator-installed deployment script require a separate reviewed update; the automatic flow updates the app image, not arbitrary server files.

### Deployment and rollback verification

| Scenario | Result |
| --- | --- |
| Feature branch CI | Automated tests and image build succeeded |
| Main branch CI | Automated tests, build and image publication succeeded |
| No changed image | Manual service and timer checks completed without recreating the app |
| New image available | Timer pulled and deployed a new image without manual Compose commands |
| Health validation | The updated app reported healthy and HTTP 200 |
| Controlled rollback | A local test copy simulated a failed post-deployment validation; the script restored the prior running image and HTTP health |
| Post-test recovery | Previous rollback tag restored and automatic timer re-enabled |

The rollback test used a controlled failure, not a deliberately broken public registry image. Recovery from an abrupt process interruption, host failure, storage loss or incompatible database migration has not been established. The current check verifies HTTP service health, not full functional readiness or model correctness.

### Operator reference

The deployment files assume the configured EC2 checkout path, Docker Hub repository and local health URL. Before using them on another host, review these settings, establish the Compose services and private environment, and install reviewed copies of the script and systemd units with appropriate root ownership. The installed service executes `/usr/local/sbin/agentic-chatbot-deploy`; the units reside in `/etc/systemd/system/`. Do not run arbitrary unreviewed deployment scripts as root.

For a new host configured with the same project paths and after reviewing the deployment files, an administrator can install the service and timer from the checked-out repository:

```bash
bash -n deploy/deploy.sh
sudo install -o root -g root -m 755 deploy/deploy.sh /usr/local/sbin/agentic-chatbot-deploy
sudo install -o root -g root -m 644 deploy/agentic-chatbot-deploy.service deploy/agentic-chatbot-deploy.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemd-analyze verify /etc/systemd/system/agentic-chatbot-deploy.service /etc/systemd/system/agentic-chatbot-deploy.timer
sudo systemctl start agentic-chatbot-deploy.service
```

Inspect the outcome of the manual check and confirm the running app is healthy before enabling automated deployment:

```bash
sudo systemctl enable --now agentic-chatbot-deploy.timer
```

On the configured host, the administrator can inspect the job and timer:

```bash
sudo systemctl status agentic-chatbot-deploy.timer --no-pager
sudo systemctl list-timers --all agentic-chatbot-deploy.timer
sudo journalctl -u agentic-chatbot-deploy.service -n 60 --no-pager
sudo docker compose --env-file .env.docker ps
curl -fsS http://127.0.0.1:8501/_stcore/health
```

The one-shot service normally returns to an inactive state after a successful check. Pause the timer while intentionally testing or changing the deployment mechanism, and re-enable it only after confirming healthy service state.

## Usage examples

| User request                                                                            | Expected behavior                                                  |
| --------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Hello, introduce yourself briefly.                                                      | General assistant response without unnecessary document retrieval. |
| Calculate 150 \* 40.                                                                    | Calculator tool; returns 6,000.                                    |
| What is the current weather in Amman?                                                   | Weather lookup if API access is configured.                        |
| What is the latest available AAPL stock quote?                                          | Stock quote tool, subject to provider coverage and delay.          |
| What is the traffic like on Oxford Street in London, GB?                                | Road-specific traffic lookup.                                      |
| Show today's football fixtures.                                                         | Football information tool.                                         |
| According to the uploaded PDF, what is query rewriting in RAG?                          | Advanced RAG with retrieved evidence.                              |
| According to the uploaded PDF, how does Word2Vec learn relationships?                   | Document-grounded explanation.                                     |
| According to the PDF, what are the exact specifications of a model not discussed there? | Retrieve first; abstain when evidence is insufficient.             |
| Simulate buying 10 shares of AAPL.                                                      | Pause for human approval; no actual trade.                         |
| Which stock purchase did I approve earlier?                                             | Recall the previous conversation turn within the same thread.      |

## Development journey

| Stage                           | Work completed                                                                                                             |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| 1. Foundations                  | Built a typed-state LangGraph chat workflow and local Ollama integration.                                                  |
| 2. Persistence                  | Explored in-memory and database-backed checkpoints; selected PostgreSQL.                                                   |
| 3. Chat UI                      | Added message streaming, conversation threads and Streamlit history loading.                                               |
| 4. Tool calling                 | Integrated six external/computational tools and explicit tool-aware routing.                                               |
| 5. Basic Agentic RAG (V1)       | Implemented PDF ingestion, embeddings, FAISS retrieval and a RAG tool.                                                     |
| 6. Baseline evaluation          | Built the 30-question Golden Dataset; evaluated retrieval, five RAGAS metrics, routing and abstention.                     |
| 7. Advanced RAG (V2)            | Compared BM25, semantic search, RRF fusion, reranking, query rewriting and multi-query retrieval.                          |
| 8. Hallucination detection (V3) | Added document-routing guardrail, evidence grading, bounded correction and safe abstention; completed targeted evaluation. |
| 9. Backend integration          | Separated core functionality into backend modules; tested document retrieval and verification with existing agent tools.   |
| 10. HITL                        | Added simulated purchases with persistent approval/rejection and interrupt resumption.                                     |
| 11. Dual LLM support            | Added OpenAI alongside the original Ollama mode and retested core workflows.                                               |
| 12. Conversation UX             | Added titles, rename/delete, activity ordering, PDF attachments, source display and restart recovery.                      |
| 13. Release preparation         | Final local acceptance tests, dependency pinning, credential review and GitHub documentation.                              |
| 14. Automated testing | Added unit and integration coverage, an isolated PostgreSQL test database and reproducible validation. |
| 15. Dockerization | Created a CPU-only non-root image and Compose configuration with persistent storage and service health checks. |
| 16. Continuous integration | Added GitHub Actions test and coverage gate, Docker smoke tests and Docker Hub publishing on main. |
| 17. Cloud deployment | Deployed the Compose stack on AWS EC2, verified application behavior and restart persistence. |
| 18. Continuous deployment | Installed systemd-based image polling, digest pinning and rollback; verified a real update and controlled failure recovery. |
| 19. Demo access | Tested an on-demand HTTPS demo from another device; AWS CloudFront remains pending account verification. |

Important engineering lessons:

- Retrieval quality should be measured before optimizing generation.
- Hybrid search is not automatically better than dense search on every metric.
- Cross-encoder reranking can improve first-hit ranking even when recall gains are smaller.
- Query rewriting can recover difficult cases, but extra LLM processing adds latency.
- A high faithfulness score does not automatically imply a high reference-answer correctness score.
- An apparently safe refusal can still be ungrounded if the required document tool was never called.
- Checkpointed evaluation makes expensive model-based experiments recoverable.
- User-facing streaming and answer verification require balancing responsiveness with evidence checking.
- Conversation identity, persistent state and document storage must be coordinated to preserve thread isolation.
- Reproducible tests and image smoke checks provide complementary release gates; HTTP readiness is not equivalent to functional AI readiness.
- Digest pinning and retaining the previous version make app-only rollback more predictable; a deployment test should deliberately exercise the failure path.
- A shareable HTTPS URL is not the same as authenticated access or tenant isolation.

## Security, limitations and future work

### Security practices in the current project

- Keep API keys and database passwords in private `.env` or `.env.docker` files; publish only example configuration. Store registry tokens in GitHub Actions secrets, never in source control.
- Exclude local databases, FAISS data, private documents, cache files and environments from Git.
- Load tool credentials from environment variables rather than hardcoding them.
- Use bounded/restricted calculation logic and HTTP timeouts.
- Use per-thread document storage and a human approval boundary for simulated purchases.
- Review notebook outputs, evaluation records and Git history for secrets before publishing.
- Bind the app to host loopback and keep dependency ports on the internal Compose network.
- Use restricted SSH access, encrypted EBS storage, a non-root app image and reviewed administrator-installed deployment files.
- Share temporary demo URLs individually, use only disposable non-sensitive test data, and stop the tunnel when not needed. This does not authenticate visitors.

Only load FAISS indexes created by the application or from trusted sources when deserialization is enabled. Treat uploaded document text as untrusted input, including potential prompt injection. A thread ID is not authentication.

### Known limitations

- Small, single-book benchmark developed iteratively; results do not establish generalization to unseen documents.
- Page labels are not exhaustive evidence annotations; a page-level miss can coexist with a correct answer.
- LLM grader decisions and reference-based metrics have limitations and can vary across repeated evaluations.
- Three citation mismatches remained in the targeted V3 report.
- Advanced retrieval and verification add latency; local model and hardware performance can affect the user experience.
- The current embedding pipeline requires Ollama even when using OpenAI generation. Local indexing consumes disk space and initial model loading takes time.
- PDFs with insufficient extractable text, including scanned/image-only documents, may require OCR or additional processing not evaluated here.
- Tool results depend on external API access, coverage, rate limits, pricing and data freshness.
- Local and targeted cloud acceptance testing are not equivalent to a security audit, multi-user isolation or load test.
- Ambiguous document follow-ups can still be routed incorrectly and generate unsupported answers; the RAG evaluation and explicit PDF-grounded cloud checks do not guarantee accuracy on every question.
- A single CPU-based EC2 instance serves model inference and retrieval, and concurrent-user capacity has not been benchmarked.
- The temporary demo URL is not a durable or authenticated public service; link holders can access shared application state. AWS CloudFront is not yet deployed.
- App image rollback was tested for a controlled failed validation. Recovery after abrupt termination, storage failure, or incompatible state/schema changes is not guaranteed, and the HTTP health check does not prove end-to-end AI functionality.
- Sample evaluation outputs may contain book excerpts; review the rights and privacy implications before publishing raw passages or document data. Original copyrighted source PDFs are not intended to be distributed as part of the repository.
- The project has not established production-grade authentication, authorization, rate limiting, secret rotation workflows, tenant isolation, backups or error-monitoring guarantees.

### Future work

- Complete AWS CloudFront account verification and evaluate a durable, appropriately protected HTTPS endpoint.
- Add functional model, retrieval and dependency health checks, deployment interruption recovery, backup and restore drills, and safe database migration procedures.
- Monitor CPU, memory, storage and model latency; evaluate resource limits, image retention and deployment observability.
- Authentication, authorization, rate limiting and per-user resource isolation before unrestricted public or multi-user access.
- Automated citation validation and a larger held-out benchmark.
- Wider document format support and OCR.
- More systematic latency, token usage and cost benchmarking across LLM providers.
- Advanced memory, guardrails and production observability.
- Additional agent architectures or integrations in future iterations.

## Author

**Maen Qawasmeh — AI Engineer**

Computer Science graduate based in Amman, Jordan, focused on applied Generative AI, Agentic AI, RAG, LLM application engineering and Machine Learning.

- [GitHub](https://github.com/Maen-Qawasmeh)
- [LinkedIn](https://www.linkedin.com/in/maen-qawasmeh-951ba0211/)

### Acknowledgments

The project was developed while studying end-to-end single-agent AI systems with LangChain and LangGraph, and extended through independent retrieval experiments, evaluation, provider integration and application development.

The RAG evaluation corpus was derived from _Hands-On Large Language Models_. The original book and its contents remain subject to the applicable rights of their authors and publisher.

---

_Built to demonstrate practical AI engineering: orchestration, retrieval, evaluation, verification, tools, persistence, human oversight, automated testing, containerization and cloud CI/CD._
