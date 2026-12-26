import uuid

from tests.live._safety import require_test_database

require_test_database()

from backend.memory import (
    create_conversation,
    get_conversation_title,
    rename_conversation,
    delete_conversation
)


def test_conversation_management():

    thread_id = str(uuid.uuid4())

    try:
        # Test 1 - Create
        create_conversation(thread_id, "Test Chat")

        assert get_conversation_title(thread_id) == "Test Chat"

        print("Create Conversation Passed!")

        # Test 2 - Rename
        assert rename_conversation(
            thread_id,
            "Updated Test Chat"
        )

        assert (
            get_conversation_title(thread_id)
            == "Updated Test Chat"
        )

        print("Rename Conversation Passed!")

        # Test 3 - Delete
        assert delete_conversation(thread_id)

        assert get_conversation_title(thread_id) is None

        print("Delete Conversation Passed!")

        print("\nALL CONVERSATION MANAGEMENT TESTS PASSED!")

    finally:
        if get_conversation_title(thread_id) is not None:
            delete_conversation(thread_id)


if __name__ == "__main__":
    test_conversation_management()