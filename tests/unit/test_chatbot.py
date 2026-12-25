import importlib
import sys
import uuid

import pytest

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages


# ========================= Mock Tavily Tool =========================

@tool
def tavily_search(query: str) -> str:
    """Mock web search tool for automated testing."""
    return "Mock search result"


# ========================= Chatbot Fixture =========================

@pytest.fixture
def chatbot_module(mocker):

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
    mocker.patch("langchain_ollama.OllamaEmbeddings")

    # Provide a valid mock tool for LangGraph ToolNode.
    mocker.patch(
        "langchain_tavily.TavilySearch",
        return_value=tavily_search
    )

    memory = importlib.import_module(
        "backend.memory"
    )

    # Use temporary in-memory checkpointing.
    mocker.patch.object(
        memory,
        "checkpoint",
        new=InMemorySaver()
    )

    module = importlib.import_module(
        "backend.chatbot"
    )

    mocker.patch.object(
        module,
        "create_conversation"
    )

    mocker.patch.object(
        module,
        "update_conversation_activity"
    )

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


# ========================= Thread Configuration =========================

@pytest.fixture
def config():

    return {
        "configurable": {
            "thread_id": str(uuid.uuid4()),
            "verification_enabled": True
        }
    }


# ========================= State Reset =========================

@pytest.mark.unit
def test_initialize_turn_resets_state(
    chatbot_module,
    config
):

    state = {
        "messages": [
            HumanMessage(content="Hello")
        ],
        "rag_used": True,
        "retrieved_documents": [
            {"content": "Old evidence"}
        ],
        "verification_status": "accepted",
        "correction_attempts": 1,
        "grade_history": [
            {"verdict": "supported"}
        ]
    }

    result = chatbot_module.initialize_turn(
        state,
        config
    )

    assert result["rag_used"] is False
    assert result["retrieved_documents"] == []
    assert result["verification_enabled"] is True
    assert result["verification_status"] == "not_applicable"
    assert result["correction_attempts"] == 0
    assert result["grade_history"] == []

    chatbot_module.create_conversation.assert_called_once_with(
        thread_id=config["configurable"]["thread_id"],
        title="Hello"
    )

    chatbot_module.update_conversation_activity.assert_called_once_with(
        config["configurable"]["thread_id"]
    )


@pytest.mark.unit
def test_empty_question_does_not_create_conversation(
    chatbot_module,
    config
):

    state = {
        "messages": [
            HumanMessage(content="   ")
        ]
    }

    chatbot_module.initialize_turn(
        state,
        config
    )

    chatbot_module.create_conversation.assert_not_called()
    chatbot_module.update_conversation_activity.assert_not_called()


# ========================= Question Routing =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "question, expected",
    [
        ("Hello! How are you?", "chat_node"),
        (
            "According to the PDF, what is RAG?",
            "rag_retrieve"
        )
    ]
)
def test_question_routing(
    chatbot_module,
    config,
    question,
    expected
):

    state = {
        "messages": [
            HumanMessage(content=question)
        ]
    }

    result = chatbot_module.route_question(
        state,
        config
    )

    assert result == expected


# ========================= Tool Routing =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "tool_calls, expected",
    [
        (
            [],
            "finalize_response"
        ),
        (
            [
                {
                    "name": "calculator",
                    "args": {
                        "expression": "2 + 2"
                    },
                    "id": "call_1",
                    "type": "tool_call"
                }
            ],
            "tools"
        )
    ]
)
def test_route_after_chat(
    chatbot_module,
    tool_calls,
    expected
):

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=tool_calls
            )
        ]
    }

    assert chatbot_module.route_after_chat(
        state
    ) == expected


# ========================= RAG Tool Routing =========================

@pytest.mark.unit
def test_current_rag_tool_result(chatbot_module):

    state = {
        "messages": [
            HumanMessage(content="What is RAG?"),
            ToolMessage(
                content="Retrieved evidence",
                name="rag_tool",
                tool_call_id="call_1",
                artifact=[
                    {"content": "Current evidence"}
                ]
            )
        ]
    }

    result = chatbot_module.route_after_tools(
        state
    )

    assert result == "collect_rag_context"


@pytest.mark.unit
def test_previous_rag_result_is_ignored(
    chatbot_module
):

    state = {
        "messages": [
            HumanMessage(content="What is RAG?"),
            ToolMessage(
                content="Old evidence",
                name="rag_tool",
                tool_call_id="old_call"
            ),
            AIMessage(content="Previous answer"),
            HumanMessage(content="Calculate 2 + 2"),
            ToolMessage(
                content="4",
                name="calculator",
                tool_call_id="new_call"
            )
        ]
    }

    result = chatbot_module.route_after_tools(
        state
    )

    assert result == "chat_node"


# ========================= RAG Retrieval =========================

@pytest.mark.unit
def test_rag_without_document(
    chatbot_module,
    config,
    mocker
):

    mock_retrieve = mocker.patch.object(
        chatbot_module,
        "advanced_retrieve"
    )

    state = {
        "messages": [
            HumanMessage(
                content="According to the PDF, what is RAG?"
            )
        ]
    }

    result = chatbot_module.rag_retrieve_node(
        state,
        config
    )

    assert result["rag_used"] is False
    assert result["retrieved_documents"] == []
    assert result["verification_status"] == "no_document"

    mock_retrieve.assert_not_called()


@pytest.mark.unit
def test_rag_retrieval_success(
    chatbot_module,
    config,
    mocker
):

    chatbot_module.has_rag_document.return_value = True

    documents = [
        {
            "source": "test.pdf",
            "page": 1,
            "content": "RAG retrieves relevant evidence."
        }
    ]

    mock_retrieve = mocker.patch.object(
        chatbot_module,
        "advanced_retrieve",
        return_value=documents
    )

    question = "According to the PDF, what is RAG?"

    state = {
        "messages": [
            HumanMessage(content=question)
        ]
    }

    result = chatbot_module.rag_retrieve_node(
        state,
        config
    )

    assert result["rag_used"] is True
    assert result["retrieved_documents"] == documents
    assert result["verification_status"] == "pending"

    mock_retrieve.assert_called_once_with(
        query=question,
        thread_id=config["configurable"]["thread_id"]
    )


@pytest.mark.unit
def test_rag_retrieval_failure(
    chatbot_module,
    config,
    mocker
):

    chatbot_module.has_rag_document.return_value = True

    mocker.patch.object(
        chatbot_module,
        "advanced_retrieve",
        side_effect=RuntimeError("Retrieval unavailable")
    )

    state = {
        "messages": [
            HumanMessage(content="According to the PDF, explain RAG")
        ]
    }

    result = chatbot_module.rag_retrieve_node(
        state,
        config
    )

    assert result["rag_used"] is True
    assert result["retrieved_documents"] == []
    assert result["verification_status"] == "retrieval_failed"


# ========================= Preserve Response Metadata =========================

@pytest.mark.unit
def test_finalize_response_preserves_message_id(
    chatbot_module,
    config
):

    original_message = AIMessage(
        id="answer-001",
        content="RAG retrieves information."
    )

    documents = [
        {
            "source": "test.pdf",
            "page": 1,
            "content": "Retrieved evidence"
        }
    ]

    state = {
        "messages": [
            HumanMessage(content="What is RAG?"),
            original_message
        ],
        "rag_used": True,
        "retrieved_documents": documents
    }

    result = chatbot_module.finalize_response(
        state,
        config
    )

    final_message = result["messages"][0]

    assert final_message.id == original_message.id
    assert final_message.content == original_message.content

    details = final_message.response_metadata[
        "answer_details"
    ]

    assert details["rag_used"] is True
    assert details["retrieved_documents"] == documents
    assert details["context_question"] == "What is RAG?"

    # Verify that add_messages updates the existing message.
    updated_messages = add_messages(
        state["messages"],
        result["messages"]
    )

    assert len(updated_messages) == 2
    assert updated_messages[-1].id == "answer-001"