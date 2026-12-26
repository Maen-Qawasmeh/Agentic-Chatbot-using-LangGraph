import importlib
import uuid

import pytest

from pypdf import PdfWriter

from pypdf.generic import (
    DictionaryObject,
    NameObject,
    DecodedStreamObject
)

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage


# ================= Fake Embeddings =================


class DeterministicEmbeddings(Embeddings):

    @staticmethod
    def _vector(text):

        text = text.lower()

        return [
            float("postgresql" in text),
            float("faiss" in text),
            float("langgraph" in text)
        ]

    def embed_documents(self, texts):

        return [
            self._vector(text)
            for text in texts
        ]

    def embed_query(self, text):

        return self._vector(text)


# ================= PDF Fixture =================


@pytest.fixture
def sample_pdf(tmp_path):

    pdf_path = tmp_path / "sample.pdf"

    writer = PdfWriter()

    pages = [
        "PostgreSQL stores conversation history.",
        "FAISS provides semantic vector search.",
        "LangGraph orchestrates agent workflows."
    ]

    for text in pages:

        page = writer.add_blank_page(
            width=612,
            height=792
        )

        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica")
                })
            })
        })

        stream = DecodedStreamObject()

        stream.set_data(
            f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET"
            .encode("ascii")
        )

        page.replace_contents(stream)

    with pdf_path.open("wb") as file:

        writer.write(file)

    return pdf_path


# ================= RAG Fixture =================


@pytest.fixture
def rag_module(
    chatbot_module,
    monkeypatch,
    mocker,
    tmp_path
):

    rag = importlib.import_module("backend.rag")

    vector_store_path = tmp_path / "rag_indexes"

    vector_store_path.mkdir()

    monkeypatch.setattr(
        rag,
        "VECTOR_STORE_PATH",
        vector_store_path
    )

    monkeypatch.setattr(
        rag,
        "embeddings",
        DeterministicEmbeddings()
    )

    # Mock query rewriting
    rewriter = mocker.Mock()

    rewriter.invoke.return_value = AIMessage(
        content="FAISS"
    )

    monkeypatch.setattr(
        rag,
        "query_rewriter_llm",
        rewriter
    )

    # Mock cross-encoder predictions
    reranker = mocker.Mock()

    reranker.predict.side_effect = (
        lambda pairs, **kwargs: [
            10.0 if "faiss" in document.lower() else 0.0
            for query, document in pairs
        ]
    )

    mocker.patch.object(
        rag,
        "get_reranker",
        return_value=reranker
    )

    rag.load_retrieval_components.cache_clear()

    try:

        yield rag

    finally:

        rag.load_retrieval_components.cache_clear()


# ================= PDF Ingestion & Persistence =================


@pytest.mark.integration
def test_pdf_ingestion_and_persistence(
    rag_module,
    sample_pdf
):

    thread_id = str(uuid.uuid4())

    info = rag_module.ingest_rag_document(
        file_path=str(sample_pdf),
        thread_id=thread_id,
        original_filename="sample.pdf"
    )

    assert info["filename"] == "sample.pdf"
    assert info["thread_id"] == thread_id
    assert info["pages"] == 3
    assert info["chunks"] == 3

    index_path = rag_module.get_index_path(thread_id)

    assert (index_path / "index.faiss").is_file()
    assert (index_path / "index.pkl").is_file()

    assert rag_module.has_rag_document(thread_id)

    assert rag_module.get_document_info(thread_id) == info

    # Clear the cache and reload from disk
    rag_module.load_retrieval_components.cache_clear()

    components = rag_module.load_retrieval_components(
        str(index_path)
    )

    assert components["vector_store"].index.ntotal == 3

    assert len(components["documents"]) == 3

    assert len(components["document_ids"]) == 3


# ================= Advanced Retrieval =================


@pytest.mark.integration
def test_advanced_retrieval_pipeline(
    rag_module,
    sample_pdf
):

    thread_id = str(uuid.uuid4())

    rag_module.ingest_rag_document(
        file_path=str(sample_pdf),
        thread_id=thread_id
    )

    index_path = rag_module.get_index_path(thread_id)

    components = rag_module.load_retrieval_components(
        str(index_path)
    )

    # Test real semantic search
    semantic_results = rag_module.semantic_search(
        "FAISS",
        components
    )

    assert semantic_results

    assert "FAISS" in (
        semantic_results[0]["document"].page_content
    )

    # Test real keyword search
    keyword_results = rag_module.keyword_search(
        "FAISS",
        components
    )

    assert keyword_results

    assert "FAISS" in (
        keyword_results[0]["document"].page_content
    )

    # Test the complete retrieval pipeline
    results = rag_module.advanced_retrieve(
        query="What is FAISS?",
        thread_id=thread_id,
        k=1
    )

    assert len(results) == 1

    document = results[0]

    assert document["rank"] == 1
    assert document["source"] == "sample.pdf"
    assert document["page"] == 2
    assert "FAISS" in document["content"]

    assert document["original_query"] == "What is FAISS?"
    assert document["rewritten_query"] == "FAISS"

    assert document["rrf_score"] > 0
    assert document["reranker_score"] == 10.0

    rag_module.query_rewriter_llm.invoke.assert_called_once()


# ================= Thread Isolation =================


@pytest.mark.integration
def test_rag_thread_isolation(
    rag_module,
    sample_pdf
):

    first_thread = str(uuid.uuid4())
    second_thread = str(uuid.uuid4())

    rag_module.ingest_rag_document(
        file_path=str(sample_pdf),
        thread_id=first_thread
    )

    assert rag_module.has_rag_document(first_thread)

    assert not rag_module.has_rag_document(second_thread)

    assert rag_module.get_document_info(
        second_thread
    ) is None

    with pytest.raises(FileNotFoundError):

        rag_module.advanced_retrieve(
            query="What is FAISS?",
            thread_id=second_thread
        )