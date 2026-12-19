
import os
import re
import json
import uuid
import logging
import numpy as np

from pathlib import Path
from functools import lru_cache

from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from langchain_ollama import OllamaEmbeddings
from backend.llm import get_llm

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =========================================================
# 1. Environment & Configuration
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

VECTOR_STORE_PATH = PROJECT_ROOT / "vector_store" / "threads"

VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

LLM_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3:4b-instruct"
)

EMBEDDING_MODEL = os.getenv(
    "OLLAMA_EMBEDDING_MODEL",
    "nomic-embed-text"
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

TOP_K = 4
SEMANTIC_K = 10
BM25_K = 10

SEMANTIC_WEIGHT = 0.5
BM25_WEIGHT = 0.5

RRF_CONSTANT = 60

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_DEVICE = "cpu"
RERANKER_BATCH_SIZE = 8
RERANKER_MAX_LENGTH = 512
RERANKER_CANDIDATES = 20


# =========================================================
# 2. Model Initialization
# =========================================================

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_BASE_URL
)

query_rewriter_llm = get_llm(
    temperature=0.0,
    max_tokens=128,
    num_ctx=2048
)


@lru_cache(maxsize=1)
def get_reranker():

    return CrossEncoder(
        RERANKER_MODEL,
        device=RERANKER_DEVICE,
        max_length=RERANKER_MAX_LENGTH
    )


# =========================================================
# 3. Thread-Based Vector Store
# =========================================================

def get_thread_path(thread_id: str) -> Path:

    # Validate the UUID to prevent unsafe filesystem paths
    safe_thread_id = str(uuid.UUID(str(thread_id)))

    return VECTOR_STORE_PATH / safe_thread_id


def get_index_path(thread_id: str) -> Path:

    thread_path = get_thread_path(thread_id)

    manifest_path = thread_path / "manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(
            "No PDF document has been indexed for this conversation."
        )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    version = str(uuid.UUID(manifest["index_version"]))

    return thread_path / version


def has_rag_document(thread_id: str) -> bool:

    try:

        index_path = get_index_path(thread_id)

        return (
            (index_path / "index.faiss").exists()
            and (index_path / "index.pkl").exists()
        )

    except (ValueError, FileNotFoundError, KeyError):

        return False


def get_document_info(thread_id: str):

    if not has_rag_document(thread_id):
        return None

    manifest_path = (
        get_thread_path(thread_id) / "manifest.json"
    )

    return json.loads(
        manifest_path.read_text(encoding="utf-8")
    )


# =========================================================
# 4. PDF Document Ingestion
# =========================================================

def ingest_rag_document(
    file_path: str,
    thread_id: str,
    original_filename: str = None
):

    thread_path = get_thread_path(thread_id)

    thread_path.mkdir(
        parents=True,
        exist_ok=True
    )

    source_name = Path(
        original_filename or file_path
    ).name

    loader = PyPDFLoader(file_path)

    docs = loader.load()

    for document in docs:

        document.metadata["source"] = source_name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(docs)

    chunks = [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]

    if not chunks:

        raise ValueError(
            "The PDF does not contain extractable text."
        )

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    index_version = str(uuid.uuid4())

    index_path = thread_path / index_version

    vector_store.save_local(str(index_path))

    document_info = {

        "filename": source_name,

        "thread_id": str(thread_id),

        "index_version": index_version,

        "pages": len(docs),

        "chunks": len(chunks),

        "embedding_model": EMBEDDING_MODEL
    }

    manifest_path = thread_path / "manifest.json"

    temporary_manifest = (
        thread_path / f"{index_version}.tmp"
    )

    temporary_manifest.write_text(
        json.dumps(
            document_info,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temporary_manifest.replace(manifest_path)

    return document_info


# =========================================================
# 5. Load Retrieval Components
# =========================================================

def tokenize_text(text: str):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


def document_key(document):

    return (
        document.metadata.get("source"),
        document.metadata.get("page"),
        document.metadata.get("start_index"),
        document.page_content
    )


@lru_cache(maxsize=2)
def load_retrieval_components(index_path: str):

    # Only load locally generated and trusted FAISS indexes
    vector_store = FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True
    )

    documents = []
    document_ids = []

    for index in range(vector_store.index.ntotal):

        document_id = (
            vector_store.index_to_docstore_id[index]
        )

        document = vector_store.docstore.search(
            document_id
        )

        documents.append(document)
        document_ids.append(document_id)

    tokenized_corpus = [
        tokenize_text(document.page_content)
        for document in documents
    ]

    bm25_index = BM25Okapi(
        tokenized_corpus,
        k1=1.5,
        b=0.75
    )

    document_id_lookup = {
        document_key(document): document_id

        for document, document_id
        in zip(documents, document_ids)
    }

    if len(document_id_lookup) != len(documents):

        raise ValueError(
            "Duplicate document keys detected in the index."
        )

    return {
        "vector_store": vector_store,
        "documents": documents,
        "document_ids": document_ids,
        "bm25_index": bm25_index,
        "document_id_lookup": document_id_lookup
    }


# =========================================================
# 6. Query Rewriting
# =========================================================

QUERY_REWRITING_PROMPT = """
You are a search query rewriting assistant
for a Retrieval-Augmented Generation (RAG) system.

Your task is to convert the user's question into
a concise, focused, and effective search query
for retrieving relevant passages from an indexed document.

Rules:
- Preserve the original meaning and intent.
- Preserve important technical terms and acronyms.
- Preserve model names, numbers, and constraints.
- Preserve all parts of comparative and multi-hop questions.
- Remove unnecessary conversational phrases.
- Remove document-reference phrases such as:
  "According to the uploaded PDF",
  "According to the PDF book",
  "Based on the document",
  "In the uploaded file".
- Focus on the actual concept or information being requested.
- Use natural, concise search-oriented language.
- Do not remove meaningful constraints.
- Do not answer the question.
- Do not introduce unsupported information.
- Do not invent technical details.
- Return only one rewritten search query.
- Do not include explanations, prefixes, or markdown.

Examples:

Question:
According to the uploaded PDF, what is
Retrieval-Augmented Generation (RAG)?

Query:
Retrieval-Augmented Generation (RAG) definition

Question:
According to the PDF book, how does dense retrieval
differ from cross-encoder reranking?

Query:
Difference between dense retrieval and
cross-encoder reranking

Question:
According to the uploaded PDF, why might a chatbot
need memory and query rewriting together when users
refer to earlier conversation turns?

Query:
Chatbot memory and query rewriting for
context-dependent follow-up questions
"""

def rewrite_query(query: str):

    try:

        response = query_rewriter_llm.invoke([
            SystemMessage(
                content=QUERY_REWRITING_PROMPT
            ),
            HumanMessage(content=query)
        ])

        rewritten_query = re.sub(
            r"<think>.*?</think>",
            "",
            response.content,
            flags=re.DOTALL
        ).strip().strip("\"' ")

        if (
            not rewritten_query
            or "<think>" in rewritten_query
            or len(rewritten_query.split()) > 60
            or len(rewritten_query) > 500
        ):

            return query

        return rewritten_query

    except Exception:

        logger.warning(
            "Query rewriting failed; using original query."
        )

        return query


# =========================================================
# 7. Semantic Search
# =========================================================

def semantic_search(query, components):

    vector_store = components["vector_store"]

    document_id_lookup = components[
        "document_id_lookup"
    ]

    search_results = (
        vector_store.similarity_search_with_score(
            query,
            k=SEMANTIC_K
        )
    )

    results = []

    for rank, (document, score) in enumerate(
        search_results,
        start=1
    ):

        results.append({

            "document_id": document_id_lookup[
                document_key(document)
            ],

            "document": document,

            "score": float(score),

            "rank": rank
        })

    return results


# =========================================================
# 8. BM25 Keyword Search
# =========================================================

def keyword_search(query, components):

    tokens = tokenize_text(query)

    if not tokens:
        return []

    scores = components["bm25_index"].get_scores(
        tokens
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    results = []

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        results.append({

            "document_id":
                components["document_ids"][index],

            "document":
                components["documents"][index],

            "score": float(scores[index]),

            "rank": len(results) + 1
        })

        if len(results) >= BM25_K:
            break

    return results


# =========================================================
# 9. Reciprocal Rank Fusion
# =========================================================

def reciprocal_rank_fusion(
    semantic_results,
    keyword_results
):

    fused_results = {}

    for results, weight in [

        (semantic_results, SEMANTIC_WEIGHT),

        (keyword_results, BM25_WEIGHT)
    ]:

        seen_ids = set()

        for result in results:

            document_id = result["document_id"]

            if document_id in seen_ids:
                continue

            seen_ids.add(document_id)

            score = weight / (
                RRF_CONSTANT + result["rank"]
            )

            if document_id not in fused_results:

                fused_results[document_id] = {

                    "document_id": document_id,

                    "document": result["document"],

                    "rrf_score": 0.0
                }

            fused_results[document_id][
                "rrf_score"
            ] += score

    ranked_results = sorted(

        fused_results.values(),

        key=lambda item: item["rrf_score"],

        reverse=True
    )

    return ranked_results[:RERANKER_CANDIDATES]


# =========================================================
# 10. Cross-Encoder Reranking
# =========================================================

def rerank_documents(query, candidates, k=TOP_K):

    if not candidates:
        return []

    reranker = get_reranker()

    pairs = [

        (
            query,
            candidate["document"].page_content
        )

        for candidate in candidates
    ]

    scores = np.asarray(

        reranker.predict(
            pairs,
            batch_size=RERANKER_BATCH_SIZE,
            show_progress_bar=False
        )

    ).reshape(-1)

    if (
        len(scores) != len(candidates)
        or not np.isfinite(scores).all()
    ):

        raise ValueError("Invalid reranker scores.")

    reranked_results = []

    for candidate, score in zip(candidates, scores):

        result = candidate.copy()

        result["reranker_score"] = float(score)

        reranked_results.append(result)

    reranked_results.sort(

        key=lambda item: item["reranker_score"],

        reverse=True
    )

    return reranked_results[:k]


# =========================================================
# 11. Advanced Retrieval Pipeline
# =========================================================

def advanced_retrieve(
    query: str,
    thread_id: str,
    k: int = TOP_K
):

    if not query.strip() or k <= 0:
        return []

    index_path = get_index_path(thread_id)

    components = load_retrieval_components(
        str(index_path)
    )

    rewritten_query = rewrite_query(query)

    semantic_results = semantic_search(
        rewritten_query,
        components
    )

    keyword_results = keyword_search(
        rewritten_query,
        components
    )

    candidates = reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )

    results = rerank_documents(
        query,
        candidates,
        k=k
    )

    retrieved_documents = []

    for rank, result in enumerate(results, start=1):

        document = result["document"]

        page = document.metadata.get("page")

        retrieved_documents.append({

            "rank": rank,

            "document_id": result["document_id"],

            "source": document.metadata.get(
                "source",
                "Unknown source"
            ),

            "page": (
                page + 1
                if isinstance(page, int)
                else "Unknown page"
            ),

            "content": document.page_content,

            "original_query": query,

            "rewritten_query": rewritten_query,

            "rrf_score": result["rrf_score"],

            "reranker_score": result["reranker_score"]
        })

    return retrieved_documents


# =========================================================
# 12. Context Formatting
# =========================================================

def format_context(documents):

    return "\n\n".join(

        f"Document {index}\n"
        f"Source: {document['source']}\n"
        f"Page: {document['page']}\n"
        f"Content: {document['content']}"

        for index, document
        in enumerate(documents, start=1)
    )


# =========================================================
# 13. Advanced RAG Tool
# =========================================================

@tool(response_format="content_and_artifact")
def rag_tool(
    query: str,
    config: RunnableConfig
):
    """
    Retrieve relevant information from the uploaded PDF.

    Use this tool for questions about the document
    associated with the current conversation.

    Args:
        query: The question or search query used to
               retrieve relevant document content.
    """

    thread_id = config.get(
        "configurable", {}
    ).get("thread_id")

    if not thread_id:

        return (
            "No conversation thread is available.",
            []
        )

    if not has_rag_document(thread_id):

        return (
            "No PDF has been uploaded for this conversation. "
            "Please upload a PDF first.",
            []
        )

    try:

        documents = advanced_retrieve(
            query,
            thread_id
        )

        if not documents:

            return (
                "No relevant document content was retrieved.",
                []
            )

        return (
            format_context(documents),
            documents
        )

    except Exception:

        logger.exception("Advanced RAG retrieval failed.")

        return (
            "Document retrieval failed. Please try again.",
            []
        )
