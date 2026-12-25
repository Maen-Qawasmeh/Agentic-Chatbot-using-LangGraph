import importlib
import sys
import uuid

import pytest


# ========================= Memory Fixture =========================

@pytest.fixture
def memory_module(mocker, monkeypatch, tmp_path):

    module_name = "backend.memory"

    already_imported = module_name in sys.modules

    # Prevent real PostgreSQL connections.
    mocker.patch("psycopg.connect")

    # Prevent real checkpoint initialization.
    mocker.patch(
        "langgraph.checkpoint.postgres.PostgresSaver"
    )

    module = importlib.import_module(module_name)

    mocker.patch.object(
        module,
        "metadata_conn"
    )

    mocker.patch.object(
        module,
        "checkpoint"
    )

    # Isolate filesystem operations.
    monkeypatch.setattr(
        module,
        "VECTOR_STORE_PATH",
        tmp_path
    )

    try:
        yield module

    finally:

        if not already_imported:

            sys.modules.pop(module_name, None)

            parent = sys.modules["backend"]

            if getattr(parent, "memory", None) is module:
                delattr(parent, "memory")


# ========================= Conversation Title =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "question, expected",
    [
        ("", "New Chat"),
        ("   Hello   World   ", "Hello World"),
        (
            "One two three four five six seven eight",
            "One two three four five six seven..."
        ),
        (
            "x" * 80,
            "x" * 57 + "..."
        )
    ]
)
def test_generate_chat_title(
    memory_module,
    question,
    expected
):

    result = memory_module.generate_chat_title(
        question
    )

    assert result == expected


# ========================= Create Conversation =========================

@pytest.mark.unit
def test_create_conversation(memory_module):

    thread_id = str(uuid.uuid4())

    cursor = (
        memory_module.metadata_conn
        .cursor.return_value
        .__enter__.return_value
    )

    memory_module.create_conversation(
        thread_id,
        "  Test Chat  "
    )

    cursor.execute.assert_called_once()

    query, params = cursor.execute.call_args.args

    assert "INSERT INTO conversations" in query

    assert params == (
        thread_id,
        "Test Chat"
    )


# ========================= Rename Conversation =========================

@pytest.mark.unit
def test_rename_conversation(memory_module):

    thread_id = str(uuid.uuid4())

    cursor = (
        memory_module.metadata_conn
        .cursor.return_value
        .__enter__.return_value
    )

    cursor.rowcount = 1

    result = memory_module.rename_conversation(
        thread_id,
        "  Updated Chat  "
    )

    assert result is True

    cursor.execute.assert_called_once()

    query, params = cursor.execute.call_args.args

    assert "UPDATE conversations" in query

    assert params == (
        "Updated Chat",
        thread_id
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid_title",
    [
        "   ",
        "x" * 101
    ]
)
def test_rename_invalid_title(
    memory_module,
    invalid_title
):

    thread_id = str(uuid.uuid4())

    with pytest.raises(ValueError):

        memory_module.rename_conversation(
            thread_id,
            invalid_title
        )

    memory_module.metadata_conn.cursor.assert_not_called()


# ========================= Delete Vector Store =========================

@pytest.mark.unit
def test_delete_conversation_vector_store(
    memory_module,
    tmp_path
):

    thread_id = str(uuid.uuid4())

    thread_path = tmp_path / thread_id
    thread_path.mkdir()

    (thread_path / "index.faiss").write_text(
        "Temporary test index",
        encoding="utf-8"
    )

    # Another conversation must remain untouched.
    other_thread = tmp_path / str(uuid.uuid4())
    other_thread.mkdir()

    memory_module.delete_conversation_vector_store(
        thread_id
    )

    assert not thread_path.exists()
    assert other_thread.exists()


@pytest.mark.unit
def test_delete_invalid_thread_id(
    memory_module,
    tmp_path
):

    protected_path = tmp_path / "keep"
    protected_path.mkdir()

    memory_module.delete_conversation_vector_store(
        "../keep"
    )

    assert protected_path.exists()


# ========================= Delete Conversation =========================

@pytest.mark.unit
def test_delete_conversation(
    memory_module,
    tmp_path
):

    thread_id = str(uuid.uuid4())

    thread_path = tmp_path / thread_id
    thread_path.mkdir()

    cursor = (
        memory_module.metadata_conn
        .cursor.return_value
        .__enter__.return_value
    )

    result = memory_module.delete_conversation(
        thread_id
    )

    assert result is True

    # Vector store removed.
    assert not thread_path.exists()

    # Checkpoint deletion requested.
    memory_module.checkpoint.delete_thread.assert_called_once_with(
        thread_id
    )

    # Conversation metadata deletion requested.
    cursor.execute.assert_called_once()

    query, params = cursor.execute.call_args.args

    assert "DELETE FROM conversations" in query

    assert params == (thread_id,)