
import uuid

from pathlib import Path

from backend.rag import (
    ingest_rag_document,
    advanced_retrieve,
    has_rag_document,
    rag_tool
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "HandsOnLargeLanguageModelsLanguageAlammar.pdf"
)

assert PDF_PATH.exists(), f"PDF not found: {PDF_PATH}"

THREAD_ID = str(uuid.uuid4())

print("Thread ID:", THREAD_ID)


# Test 1 — PDF Ingestion

document_info = ingest_rag_document(
    file_path=str(PDF_PATH),
    thread_id=THREAD_ID,
    original_filename=PDF_PATH.name
)

print("\nDocument Info:")
print(document_info)

assert has_rag_document(THREAD_ID)

print("\nPDF Ingestion Passed!")


# Test 2 — Advanced Retrieval through RAG Tool

question = (
    "According to the PDF book, "
    "what is query rewriting in RAG?"
)

response = rag_tool.invoke(
    {
        "type": "tool_call",
        "id": "test_rag_001",
        "name": "rag_tool",
        "args": {
            "query": question
        }
    },
    config={
        "configurable": {
            "thread_id": THREAD_ID
        }
    }
)

documents = response.artifact

assert len(documents) == 4

print("\nRetrieved Documents:", len(documents))

for document in documents:

    print("\n" + "=" * 60)

    print("Rank:", document["rank"])
    print("Source:", document["source"])
    print("Page:", document["page"])

    print(
        "Rewritten Query:",
        document["rewritten_query"]
    )

    print(
        "Reranker Score:",
        round(document["reranker_score"], 4)
    )

    print(
        "Content:",
        document["content"][:300]
    )

print("\nAdvanced Retrieval Passed!")
print("RAG Tool Passed!")


# Test 3 — Thread Isolation

EMPTY_THREAD_ID = str(uuid.uuid4())

assert not has_rag_document(EMPTY_THREAD_ID)

empty_response = rag_tool.invoke(
    {
        "type": "tool_call",
        "id": "test_empty_thread",
        "name": "rag_tool",
        "args": {
            "query": question
        }
    },
    config={
        "configurable": {
            "thread_id": EMPTY_THREAD_ID
        }
    }
)

assert empty_response.artifact == []

print("\nThread Isolation Passed!")

print("\n" + "=" * 60)
print("ALL ADVANCED RAG TESTS PASSED!")
