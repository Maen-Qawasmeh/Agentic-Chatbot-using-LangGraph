
from backend.hallucination import (

    requires_document_search,

    verify_rag_answer,

    verification_decision,

    MAX_CORRECTION_ATTEMPTS
)


# =========================================================
# Test 1 — Routing Guardrail
# =========================================================

assert requires_document_search(
    "According to the PDF, what is RAG?"
)

assert not requires_document_search(
    "Hello! How are you?"
)

print("Routing Guardrail Passed!")


# =========================================================
# Sample evidence
# =========================================================

documents = [

    {

        "source": "test_document.pdf",

        "page": 1,

        "content": (
            "Retrieval-Augmented Generation (RAG) "
            "retrieves relevant information from external "
            "documents and provides it to a language model "
            "to generate grounded answers."
        )
    }
]

question = (
    "According to the PDF, what is RAG?"
)


# =========================================================
# Test 2 — Supported Answer
# =========================================================

supported_answer = (
    "RAG retrieves relevant information from external "
    "documents and provides it to a language model."
)

supported_result = verify_rag_answer(

    question=question,

    answer=supported_answer,

    documents=documents
)

print("\nSupported Answer Test:")

print("Answer:", supported_result["answer"])

print("Status:", supported_result["final_status"])

print("Grade History:", supported_result["grade_history"])

print("Corrections:", supported_result["correction_attempts"])

assert supported_result["final_status"] == "accepted"

assert supported_result["correction_attempts"] == 0

print("Supported Answer Passed!")


# =========================================================
# Test 3 — Unsupported Answer
# =========================================================

unsupported_answer = (
    "RAG retrieves information from documents. "
    "It guarantees 100% accuracy and eliminates "
    "all hallucinations."
)

unsupported_result = verify_rag_answer(

    question=question,

    answer=unsupported_answer,

    documents=documents
)

print("\nUnsupported Answer Test:")

print("Original Answer:", unsupported_answer)

print("Final Answer:", unsupported_result["answer"])

print("Status:", unsupported_result["final_status"])

print("Corrections:", unsupported_result["correction_attempts"])

print("Grade History:", unsupported_result["grade_history"])

assert (

    unsupported_result["grade_history"][0]["verdict"]

    == "unsupported"
)

assert unsupported_result["correction_attempts"] == 1

assert unsupported_result["final_status"] in {

    "accepted",

    "abstained"
}

assert (

    unsupported_result["correction_attempts"]

    <= MAX_CORRECTION_ATTEMPTS
)

print("Unsupported Answer Handling Passed!")


# =========================================================
# Test 4 — Missing Evidence
# =========================================================

empty_result = verify_rag_answer(

    question=question,

    answer=supported_answer,

    documents=[]
)

assert empty_result["final_status"] == "abstained"

assert empty_result["correction_attempts"] == 0

print("\nMissing Evidence Test:")

print("Answer:", empty_result["answer"])

print("Status:", empty_result["final_status"])

print("Safe Abstention Passed!")


# =========================================================
# Test 5 — Correction Limit
# =========================================================

assert verification_decision(

    grade={

        "verdict": "unsupported",

        "valid": True
    },

    correction_attempts=MAX_CORRECTION_ATTEMPTS

) == "abstain"

print("\nCorrection Limit Passed!")


# =========================================================
# Test 6 — Verification Failure
# =========================================================

assert verification_decision(

    grade={

        "verdict": "verification_failed",

        "valid": False
    },

    correction_attempts=0

) == "abstain"

print("Verification Failure Handling Passed!")


print("\n" + "=" * 60)

print("ALL HALLUCINATION DETECTION TESTS PASSED!")
