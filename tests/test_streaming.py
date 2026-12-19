from backend.chatbot import chatbot
from langchain_core.messages import HumanMessage


CONFIG = {
    "configurable": {
        "thread_id": "thread-1"
    }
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