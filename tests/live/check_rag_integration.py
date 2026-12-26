

import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage

from backend.chatbot import chatbot, all_tools
from backend.rag import (
    ingest_rag_document,
    has_rag_document
)
from tests.live._safety import require_test_database

require_test_database()

# =========================================================
# Configuration
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "HandsOnLargeLanguageModelsLanguageAlammar.pdf"
)

assert PDF_PATH.is_file(), f"PDF not found: {PDF_PATH}"

THREAD_ID = str(uuid.uuid4())

ingest_rag_document(
    file_path=str(PDF_PATH),
    thread_id=THREAD_ID,
    original_filename=PDF_PATH.name
)

assert has_rag_document(THREAD_ID)

print("New Test PDF Thread:", THREAD_ID)

for tool in all_tools:

    print("-", tool.name)

assert len(all_tools) == 8


def run_test(
    question,
    thread_id=THREAD_ID,
    verification_enabled=True
):

    result = chatbot.invoke(

        {

            "messages": [

                HumanMessage(content=question)
            ]
        },

        config={

            "configurable": {

                "thread_id": thread_id,

                "verification_enabled":
                    verification_enabled
            }
        }
    )

    print("\nQuestion:", question)

    print("\nAnswer:", result["messages"][-1].content)

    print("RAG Used:", result.get("rag_used"))

    print(
        "Retrieved Documents:",
        len(result.get("retrieved_documents", []))
    )

    print(
        "Verification Status:",
        result.get("verification_status")
    )

    print(
        "Correction Attempts:",
        result.get("correction_attempts")
    )

    return result


# =========================================================
# Test 1 — Advanced RAG + Hallucination Detection
# =========================================================

print("\n" + "=" * 60)

print("TEST 1 — Verified RAG")

verified_result = run_test(

    "According to the PDF book, "
    "what is query rewriting in RAG?"
)

assert verified_result["rag_used"] is True

assert verified_result["retrieved_documents"]

assert verified_result["verification_status"] in [
    "accepted",
    "abstained"
]

assert verified_result["grade_history"]

assert verified_result["correction_attempts"] <= 1

print("\nVerified RAG Passed!")


# =========================================================
# Test 2 — Verification Disabled
# =========================================================

print("\n" + "=" * 60)

print("TEST 2 — Advanced RAG Only")

unverified_result = run_test(

    "According to the PDF book, what is Word2Vec?",

    verification_enabled=False
)

assert unverified_result["rag_used"] is True

assert unverified_result["verification_status"] == "disabled"

assert unverified_result["grade_history"] == []

assert unverified_result["correction_attempts"] == 0

print("\nAdvanced RAG Only Passed!")


# =========================================================
# Test 3 — General Question & State Reset
# =========================================================

print("\n" + "=" * 60)

print("TEST 3 — General Question")

general_result = run_test(

    "Hello! How are you?"
)

assert general_result["rag_used"] is False

assert general_result["verification_status"] == "not_applicable"

assert general_result["retrieved_documents"] == []

assert general_result["grade_history"] == []

print("\nGeneral Question Passed!")

print("RAG State Reset Passed!")


# =========================================================
# Test 4 — Existing Calculator Tool
# =========================================================

print("\n" + "=" * 60)

print("TEST 4 — Calculator")

calculator_result = run_test(

    "Use the calculator tool to calculate 125 * 48.",

    thread_id=str(uuid.uuid4())
)

assert calculator_result["rag_used"] is False

from langchain_core.messages import ToolMessage

assert any(

    isinstance(message, ToolMessage)

    and message.name == "calculator"

    for message in calculator_result["messages"]
)

print("\nExisting Tool Passed!")


# =========================================================
# Test 5 — No Document & Thread Isolation
# =========================================================

print("\n" + "=" * 60)

print("TEST 5 — No Uploaded PDF")

empty_thread_result = run_test(

    "According to the PDF, what is RAG?",

    thread_id=str(uuid.uuid4())
)

assert empty_thread_result["verification_status"] == "no_document"

assert empty_thread_result["retrieved_documents"] == []

print("\nNo Document Handling Passed!")


# =========================================================
# Test 6 — PostgreSQL Persistence
# =========================================================

print("\n" + "=" * 60)

print("TEST 6 — PostgreSQL Persistence")

saved_state = chatbot.get_state(

    config={

        "configurable": {

            "thread_id": THREAD_ID
        }
    }
)

assert saved_state.values.get("messages")

assert any(

    isinstance(message, HumanMessage)

    and message.content == "Hello! How are you?"

    for message in saved_state.values["messages"]
)

print("Saved Messages:", len(saved_state.values["messages"]))

print("\nPostgreSQL Persistence Passed!")


print("\n" + "=" * 60)

print("ALL BACKEND INTEGRATION TESTS PASSED!")
