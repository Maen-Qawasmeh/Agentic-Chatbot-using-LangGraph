import importlib
import json
import sys

from types import SimpleNamespace

import pytest


# ========================= Module Fixture =========================

@pytest.fixture
def hallucination_module(mocker):

    module_names = [
        "backend.rag",
        "backend.hallucination"
    ]

    previously_loaded = {
        name for name in module_names
        if name in sys.modules
    }

    # Prevent real model initialization.
    mocker.patch("backend.llm.get_llm")
    mocker.patch("langchain_ollama.OllamaEmbeddings")

    module = importlib.import_module(
        "backend.hallucination"
    )

    mocker.patch.object(
        module,
        "generator_llm"
    )

    mocker.patch.object(
        module,
        "hallucination_grader_llm"
    )

    try:
        yield module

    finally:

        parent = sys.modules["backend"]

        for name in reversed(module_names):

            if name not in previously_loaded:

                loaded_module = sys.modules.pop(
                    name,
                    None
                )

                attribute = name.split(".")[-1]

                if (
                    loaded_module is not None
                    and getattr(parent, attribute, None)
                    is loaded_module
                ):
                    delattr(parent, attribute)


# ========================= Sample Evidence =========================

@pytest.fixture
def sample_documents():

    return [
        {
            "source": "test_document.pdf",
            "page": 1,
            "content": (
                "RAG retrieves relevant information "
                "and provides it to a language model."
            )
        }
    ]


def grade_response(verdict, claims=None):

    return SimpleNamespace(
        content=json.dumps({
            "verdict": verdict,
            "unsupported_claims": claims or [],
            "reason": "Unit test verification"
        })
    )


# ========================= Routing Guardrail =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "question, expected",
    [
        ("According to the PDF, what is RAG?", True),
        ("حسب الكتاب ما هو RAG؟", True),
        ("Hello! How are you?", False),
        ("Calculate 125 * 48", False)
    ]
)
def test_document_routing(
    hallucination_module,
    question,
    expected
):

    result = (
        hallucination_module.requires_document_search(
            question
        )
    )

    assert result is expected


# ========================= Verification Decisions =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "verdict, valid, attempts, expected",
    [
        ("supported", True, 0, "accept"),
        ("unsupported", True, 0, "correct"),
        ("unsupported", True, 1, "abstain"),
        ("insufficient_evidence", True, 0, "abstain"),
        ("verification_failed", False, 0, "abstain")
    ]
)
def test_verification_decision(
    hallucination_module,
    verdict,
    valid,
    attempts,
    expected
):

    result = hallucination_module.verification_decision(
        grade={
            "verdict": verdict,
            "valid": valid
        },
        correction_attempts=attempts
    )

    assert result == expected


# ========================= Supported Answer =========================

@pytest.mark.unit
def test_supported_answer(
    hallucination_module,
    sample_documents
):

    answer = "RAG retrieves relevant information."

    hallucination_module.hallucination_grader_llm.invoke.return_value = (
        grade_response("supported")
    )

    result = hallucination_module.verify_rag_answer(
        question="What is RAG?",
        answer=answer,
        documents=sample_documents
    )

    assert result["final_status"] == "accepted"
    assert result["answer"] == answer
    assert result["correction_attempts"] == 0
    assert len(result["grade_history"]) == 1

    hallucination_module.generator_llm.invoke.assert_not_called()


# ========================= Successful Correction =========================

@pytest.mark.unit
def test_unsupported_answer_corrected(
    hallucination_module,
    sample_documents
):

    original_answer = "RAG guarantees 100% accuracy."

    corrected_answer = "RAG retrieves relevant information."

    hallucination_module.hallucination_grader_llm.invoke.side_effect = [
        grade_response(
            "unsupported",
            ["RAG guarantees 100% accuracy."]
        ),
        grade_response("supported")
    ]

    hallucination_module.generator_llm.invoke.return_value = (
        SimpleNamespace(content=corrected_answer)
    )

    result = hallucination_module.verify_rag_answer(
        question="What is RAG?",
        answer=original_answer,
        documents=sample_documents
    )

    assert result["final_status"] == "accepted"
    assert result["answer"] == corrected_answer
    assert result["correction_attempts"] == 1
    assert len(result["grade_history"]) == 2

    hallucination_module.generator_llm.invoke.assert_called_once()


# ========================= Correction Limit =========================

@pytest.mark.unit
def test_correction_limit_reached(
    hallucination_module,
    sample_documents
):

    hallucination_module.hallucination_grader_llm.invoke.return_value = (
        grade_response(
            "unsupported",
            ["Unsupported factual claim"]
        )
    )

    hallucination_module.generator_llm.invoke.return_value = (
        SimpleNamespace(content="Still unsupported.")
    )

    result = hallucination_module.verify_rag_answer(
        question="What is RAG?",
        answer="Unsupported answer.",
        documents=sample_documents
    )

    assert result["final_status"] == "abstained"

    assert result["correction_attempts"] == (
        hallucination_module.MAX_CORRECTION_ATTEMPTS
    )

    assert result["answer"] == (
        hallucination_module.VERIFICATION_FAILURE
    )

    assert (
        hallucination_module.generator_llm.invoke.call_count
        == hallucination_module.MAX_CORRECTION_ATTEMPTS
    )


# ========================= Missing Evidence =========================

@pytest.mark.unit
def test_missing_evidence(hallucination_module):

    result = hallucination_module.verify_rag_answer(
        question="What is RAG?",
        answer="A generated answer.",
        documents=[]
    )

    assert result["final_status"] == "abstained"
    assert result["correction_attempts"] == 0

    assert result["answer"] == (
        hallucination_module.SAFE_ABSTENTION
    )

    hallucination_module.hallucination_grader_llm.invoke.assert_not_called()

    hallucination_module.generator_llm.invoke.assert_not_called()


# ========================= Invalid Grader Response =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid_response",
    [
        "Invalid JSON response",
        json.dumps({
            "verdict": "supported",
            "unsupported_claims": ["Unsupported claim"],
            "reason": "Inconsistent verdict"
        })
    ]
)
def test_invalid_grader_response(
    hallucination_module,
    sample_documents,
    invalid_response
):

    hallucination_module.hallucination_grader_llm.invoke.return_value = (
        SimpleNamespace(content=invalid_response)
    )

    result = hallucination_module.verify_rag_answer(
        question="What is RAG?",
        answer="A generated answer.",
        documents=sample_documents
    )

    assert result["final_status"] == "abstained"
    assert result["correction_attempts"] == 0

    assert result["grade_history"][0]["valid"] is False

    assert result["grade_history"][0]["verdict"] == (
        "verification_failed"
    )

    assert result["answer"] == (
        hallucination_module.VERIFICATION_FAILURE
    )


# ========================= Correction Failure =========================

@pytest.mark.unit
def test_correction_failure(
    hallucination_module,
    sample_documents
):

    hallucination_module.hallucination_grader_llm.invoke.return_value = (
        grade_response(
            "unsupported",
            ["Unsupported claim"]
        )
    )

    hallucination_module.generator_llm.invoke.side_effect = (
        RuntimeError("Generator unavailable")
    )

    result = hallucination_module.verify_rag_answer(
        question="What is RAG?",
        answer="Unsupported answer.",
        documents=sample_documents
    )

    assert result["final_status"] == "abstained"
    assert result["correction_attempts"] == 1

    assert result["answer"] == (
        hallucination_module.VERIFICATION_FAILURE
    )