import importlib
import sys
import uuid

import pytest

from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver


# =========================================================
# 1. Mock Tavily Tool
# =========================================================

@tool
def tavily_search(query: str) -> str:
    """Mock web search tool for automated testing."""
    return "Mock search result"


# =========================================================
# 2. Shared Chatbot Fixture
# =========================================================

@pytest.fixture
def chatbot_module(mocker, monkeypatch, tmp_path):

    module_names = [
        "backend.memory",
        "backend.tools",
        "backend.rag",
        "backend.hallucination",
        "backend.chatbot"
    ]

    previously_loaded = {
        name for name in module_names
        if name in sys.modules
    }

    # Mock database initialization.
    mocker.patch("psycopg.connect")

    mocker.patch(
        "langgraph.checkpoint.postgres.PostgresSaver"
    )

    # Mock model initialization.
    mocker.patch("backend.llm.get_llm")

    mocker.patch(
        "langchain_ollama.OllamaEmbeddings"
    )

    # Mock external search tool.
    mocker.patch(
        "langchain_tavily.TavilySearch",
        return_value=tavily_search
    )

    memory = importlib.import_module(
        "backend.memory"
    )

    # In-memory checkpoint isolation.
    mocker.patch.object(
        memory,
        "checkpoint",
        new=InMemorySaver()
    )

    module = importlib.import_module(
        "backend.chatbot"
    )

    rag = importlib.import_module(
        "backend.rag"
    )

    # Isolate vector store paths.
    vector_store_path = tmp_path / "vector_store"

    vector_store_path.mkdir(
        parents=True,
        exist_ok=True
    )

    monkeypatch.setattr(
        memory,
        "VECTOR_STORE_PATH",
        vector_store_path
    )

    monkeypatch.setattr(
        rag,
        "VECTOR_STORE_PATH",
        vector_store_path
    )

    # Mock conversation metadata operations.
    mocker.patch.object(
        module,
        "create_conversation"
    )

    mocker.patch.object(
        module,
        "update_conversation_activity"
    )

    # Mock document availability.
    mocker.patch.object(
        module,
        "has_rag_document",
        return_value=False
    )

    mocker.patch.object(
        module,
        "get_document_info",
        return_value=None
    )

    try:

        yield module

    finally:

        # Clean newly imported test modules.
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


# =========================================================
# 3. Shared Thread Configuration
# =========================================================

@pytest.fixture
def config():

    return {
        "configurable": {
            "thread_id": str(uuid.uuid4()),
            "verification_enabled": True
        }
    }