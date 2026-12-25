import importlib
import sys
import uuid

import pytest

from langchain_core.documents import Document


# ========================= RAG Fixture =========================

@pytest.fixture
def rag_module(mocker, monkeypatch, tmp_path):

    module_name = "backend.rag"
    already_imported = module_name in sys.modules

    # Prevent real model initialization.
    mocker.patch("backend.llm.get_llm")
    mocker.patch("langchain_ollama.OllamaEmbeddings")

    module = importlib.import_module(module_name)

    # Use temporary storage instead of real conversation data.
    monkeypatch.setattr(
        module,
        "VECTOR_STORE_PATH",
        tmp_path
    )

    mocker.patch.object(
        module,
        "query_rewriter_llm"
    )

    try:
        yield module

    finally:

        if not already_imported:

            sys.modules.pop(module_name, None)

            parent = sys.modules["backend"]

            if getattr(parent, "rag", None) is module:
                delattr(parent, "rag")


# ========================= RRF =========================

@pytest.mark.unit
def test_rrf_merges_results(rag_module):

    semantic_results = [
        {
            "document_id": "A",
            "document": Document(page_content="Document A"),
            "rank": 1
        },
        {
            "document_id": "B",
            "document": Document(page_content="Document B"),
            "rank": 2
        }
    ]

    keyword_results = [
        {
            "document_id": "B",
            "document": Document(page_content="Document B"),
            "rank": 1
        }
    ]

    results = rag_module.reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )

    assert len(results) == 2
    assert results[0]["document_id"] == "B"

    expected_score = (
        rag_module.SEMANTIC_WEIGHT /
        (rag_module.RRF_CONSTANT + 2)
        +
        rag_module.BM25_WEIGHT /
        (rag_module.RRF_CONSTANT + 1)
    )

    assert results[0]["rrf_score"] == pytest.approx(
        expected_score
    )


@pytest.mark.unit
def test_rrf_ignores_duplicate_documents(rag_module):

    document = {
        "document_id": "A",
        "document": Document(page_content="Document A"),
        "rank": 1
    }

    results = rag_module.reciprocal_rank_fusion(
        [document, document],
        []
    )

    assert len(results) == 1

    expected_score = (
        rag_module.SEMANTIC_WEIGHT /
        (rag_module.RRF_CONSTANT + 1)
    )

    assert results[0]["rrf_score"] == pytest.approx(
        expected_score
    )


# ========================= Query Rewriting =========================

@pytest.mark.unit
def test_query_rewriting_success(rag_module):

    original_query = "According to the PDF, what is RAG?"

    rag_module.query_rewriter_llm.invoke.return_value.content = (
        "<think>Rewrite the question</think> "
        "Retrieval-Augmented Generation definition"
    )

    result = rag_module.rewrite_query(original_query)

    assert result == (
        "Retrieval-Augmented Generation definition"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid_response",
    [
        "",
        "<think>Incomplete reasoning",
        "x" * 501
    ]
)
def test_query_rewriting_invalid_response(
    rag_module,
    invalid_response
):

    original_query = "What is RAG?"

    rag_module.query_rewriter_llm.invoke.return_value.content = (
        invalid_response
    )

    result = rag_module.rewrite_query(original_query)

    assert result == original_query


@pytest.mark.unit
def test_query_rewriting_failure(rag_module):

    original_query = "What is semantic search?"

    rag_module.query_rewriter_llm.invoke.side_effect = (
        RuntimeError("Model unavailable")
    )

    result = rag_module.rewrite_query(original_query)

    assert result == original_query


# ========================= Cross-Encoder Reranking =========================

@pytest.mark.unit
def test_reranking_order(rag_module, mocker):

    candidates = [
        {
            "document_id": "A",
            "document": Document(page_content="Document A")
        },
        {
            "document_id": "B",
            "document": Document(page_content="Document B")
        },
        {
            "document_id": "C",
            "document": Document(page_content="Document C")
        }
    ]

    fake_reranker = mocker.Mock()

    fake_reranker.predict.return_value = [
        0.1,
        0.9,
        0.4
    ]

    mocker.patch.object(
        rag_module,
        "get_reranker",
        return_value=fake_reranker
    )

    results = rag_module.rerank_documents(
        query="Test question",
        candidates=candidates,
        k=2
    )

    assert len(results) == 2

    assert [
        item["document_id"]
        for item in results
    ] == ["B", "C"]

    assert results[0]["reranker_score"] == pytest.approx(0.9)


@pytest.mark.unit
def test_reranking_empty_candidates(rag_module, mocker):

    mock_reranker = mocker.patch.object(
        rag_module,
        "get_reranker"
    )

    results = rag_module.rerank_documents(
        query="Test question",
        candidates=[]
    )

    assert results == []

    mock_reranker.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid_scores",
    [
        [0.1, 0.9],
        [float("nan")]
    ]
)
def test_reranking_invalid_scores(
    rag_module,
    mocker,
    invalid_scores
):

    candidates = [
        {
            "document_id": "A",
            "document": Document(page_content="Document A")
        }
    ]

    fake_reranker = mocker.Mock()

    fake_reranker.predict.return_value = invalid_scores

    mocker.patch.object(
        rag_module,
        "get_reranker",
        return_value=fake_reranker
    )

    with pytest.raises(
        ValueError,
        match="Invalid reranker scores"
    ):

        rag_module.rerank_documents(
            query="Test question",
            candidates=candidates
        )


# ========================= Thread Path Validation =========================

@pytest.mark.unit
def test_valid_thread_path(rag_module, tmp_path):

    thread_id = str(uuid.uuid4())

    result = rag_module.get_thread_path(thread_id)

    assert result == tmp_path / thread_id


@pytest.mark.unit
def test_invalid_thread_id(rag_module):

    with pytest.raises(ValueError):

        rag_module.get_thread_path(
            "../../invalid-path"
        )