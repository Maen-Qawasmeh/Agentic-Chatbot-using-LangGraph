from backend.chatbot import chatbot
from langchain_core.messages import HumanMessage
from tests.live._safety import require_test_database

require_test_database()
import uuid

CONFIG = {
    "configurable": {
        "thread_id": str(uuid.uuid4()) }
}


for message_chunk, metadata in chatbot.stream(
    {
        "messages": [
            HumanMessage(
                content="Generate a blog about agentic Ai"
            )
        ]
    },
    config=CONFIG,
    stream_mode="messages"
):

    if message_chunk.content:
        print(message_chunk.content, end="", flush=True)