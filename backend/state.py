from typing import TypedDict, Annotated, NotRequired

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]

    # RAG State
    rag_used: NotRequired[bool]

    retrieved_documents: NotRequired[list[dict]]

    # Hallucination Detection State
    verification_enabled: NotRequired[bool]

    verification_status: NotRequired[str]

    correction_attempts: NotRequired[int]

    grade_history: NotRequired[list[dict]]