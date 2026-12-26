import os
import uuid
import importlib.util

from pathlib import Path

import pytest

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.checkpoint.postgres import PostgresSaver

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)


pytestmark = [
    pytest.mark.integration,

    pytest.mark.skipif(
        os.getenv("RUN_POSTGRES_TESTS") != "1",
        reason="PostgreSQL integration tests are disabled."
    )
]


# ================= PostgreSQL Fixture =================


@pytest.fixture
def postgres_memory(monkeypatch, tmp_path):

    # Isolated test database configuration
    monkeypatch.setenv("POSTGRES_HOST", "127.0.0.1")
    monkeypatch.setenv("POSTGRES_PORT", "55432")
    monkeypatch.setenv("POSTGRES_DB", "agentic_chatbot_test")
    monkeypatch.setenv("POSTGRES_USER", "test_user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test_password")

    # Load the real memory module independently
    module_path = (
        Path(__file__).resolve().parents[2]
        / "backend"
        / "memory.py"
    )

    spec = importlib.util.spec_from_file_location(
        "backend._postgres_integration_memory",
        module_path
    )

    memory = importlib.util.module_from_spec(spec)

    try:

        spec.loader.exec_module(memory)

        # Verify that the test database is being used
        with memory.conn.cursor() as cursor:

            cursor.execute("SELECT current_database()")

            result = cursor.fetchone()

        assert result["current_database"] == "agentic_chatbot_test"

        # Isolate vector store files
        vector_store_path = tmp_path / "vector_store"

        vector_store_path.mkdir()

        monkeypatch.setattr(
            memory,
            "VECTOR_STORE_PATH",
            vector_store_path
        )

        yield memory

    finally:

        # Close PostgreSQL connections
        for name in ("conn", "metadata_conn"):

            connection = getattr(memory, name, None)

            if connection is not None:

                connection.close()


# ================= Thread Fixture =================


@pytest.fixture
def thread_id(postgres_memory):

    identifier = str(uuid.uuid4())

    yield identifier

    # Remove test data after each test
    postgres_memory.delete_conversation(identifier)


# ================= Test Graph =================


def build_test_graph(checkpointer):

    def response_node(state):

        return {
            "messages": [
                AIMessage(content="Test response")
            ]
        }

    graph = StateGraph(MessagesState)

    graph.add_node("response", response_node)

    graph.add_edge(START, "response")
    graph.add_edge("response", END)

    return graph.compile(
        checkpointer=checkpointer
    )


# ================= Conversation Management =================


def test_conversation_management(
    postgres_memory,
    thread_id
):

    memory = postgres_memory

    # Create conversation
    memory.create_conversation(
        thread_id,
        "Initial Title"
    )

    assert memory.get_conversation_title(
        thread_id
    ) == "Initial Title"

    # Duplicate creation must not overwrite the title
    memory.create_conversation(
        thread_id,
        "Duplicate Title"
    )

    assert memory.get_conversation_title(
        thread_id
    ) == "Initial Title"

    # Rename conversation
    assert memory.rename_conversation(
        thread_id,
        "Updated Title"
    ) is True

    assert memory.get_conversation_title(
        thread_id
    ) == "Updated Title"

    # Update activity timestamp
    memory.update_conversation_activity(
        thread_id
    )

    # Retrieve conversations
    conversations = memory.get_all_conversations()

    conversation = next(
        item
        for item in conversations
        if item["thread_id"] == thread_id
    )

    assert conversation["title"] == "Updated Title"

    assert conversation["created_at"] is not None
    assert conversation["updated_at"] is not None

    assert (
        conversation["updated_at"]
        >= conversation["created_at"]
    )


# ================= Checkpoint Persistence =================


def test_checkpoint_persistence(
    postgres_memory,
    thread_id
):

    memory = postgres_memory

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    chatbot = build_test_graph(
        memory.checkpoint
    )

    # Save conversation state
    result = chatbot.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Remember my name Maen"
                )
            ]
        },
        config=config
    )

    assert len(result["messages"]) == 2

    assert result["messages"][-1].content == "Test response"

    # Verify thread exists in PostgreSQL
    assert thread_id in memory.get_all_threads()

    # Open a completely new database connection
    with memory.create_db_connection() as new_connection:

        new_checkpointer = PostgresSaver(
            new_connection
        )

        restored_graph = build_test_graph(
            new_checkpointer
        )

        restored_state = restored_graph.get_state(
            config
        )

        messages = restored_state.values["messages"]

        assert len(messages) == 2

        assert isinstance(
            messages[0],
            HumanMessage
        )

        assert messages[0].content == "Remember my name Maen"

        assert isinstance(
            messages[1],
            AIMessage
        )

        assert messages[1].content == "Test response"

    # Synchronize conversation metadata
    memory.sync_existing_conversations()

    assert memory.get_conversation_title(
        thread_id
    ) == "Remember my name Maen"


# ================= Conversation Deletion =================


def test_conversation_deletion(
    postgres_memory,
    thread_id
):

    memory = postgres_memory

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Create conversation metadata
    memory.create_conversation(
        thread_id,
        "Temporary Conversation"
    )

    # Create checkpoint history
    chatbot = build_test_graph(
        memory.checkpoint
    )

    chatbot.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Temporary message"
                )
            ]
        },
        config=config
    )

    # Simulate conversation vector store
    thread_path = (
        memory.VECTOR_STORE_PATH / thread_id
    )

    thread_path.mkdir()

    (thread_path / "test-index.txt").write_text(
        "Temporary vector store data",
        encoding="utf-8"
    )

    # Verify everything exists
    assert memory.get_conversation_title(
        thread_id
    ) is not None

    assert memory.checkpoint.get_tuple(
        config
    ) is not None

    assert thread_path.exists()

    # Delete the conversation
    assert memory.delete_conversation(
        thread_id
    ) is True

    # Verify metadata deletion
    assert memory.get_conversation_title(
        thread_id
    ) is None

    # Verify checkpoint deletion
    assert memory.checkpoint.get_tuple(
        config
    ) is None

    assert thread_id not in memory.get_all_threads()

    # Verify vector store deletion
    assert not thread_path.exists()