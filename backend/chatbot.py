
import os
import re
import uuid
import logging

from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage
)

from langchain_core.runnables import RunnableConfig

from backend.llm import get_llm, get_model_info
from backend.state import ChatState
from backend.memory import (
    checkpoint,
    get_all_threads,
    create_conversation,
    generate_chat_title,
    update_conversation_activity
)
from backend.tools import tools

from backend.rag import (
    rag_tool,
    advanced_retrieve,
    has_rag_document,
    get_document_info,
    format_context
)

from backend.hallucination import (
    requires_document_search,
    generate_grounded_answer,
    verify_rag_answer,
    SAFE_ABSTENTION,
    VERIFICATION_FAILURE
)

from langgraph.types import Command

load_dotenv()

logger = logging.getLogger(__name__)


# =========================================================
# 1. LLM Initialization
# =========================================================
# Initialize the active LLM provider
llm = get_llm()

model_info = get_model_info()

# =========================================================
# 2. Tool Registration
# =========================================================

all_tools = [
    *tools,
    rag_tool
]

llm_with_tools = llm.bind_tools(all_tools)

tool_node = ToolNode(all_tools)


# =========================================================
# 3. System Prompt
# =========================================================

SYSTEM_PROMPT = SystemMessage(
    content="""
You are a helpful AI assistant with access to external tools.

Instructions:
- Use the appropriate tool when required.
- Base your answers on actual tool results.
- Do not invent information.
- Format responses using clean Markdown.
- Use plain text for simple mathematical calculations.
- Do not use dollar signs for mathematical expressions.
- Use currency symbols only for monetary values.
- Use LaTeX for complex equations with correct formatting.

Tool instructions:
- Use rag_tool for questions about the uploaded PDF.
- Retrieve document evidence before answering PDF questions.
- Use rag_tool for document-related follow-up questions.
- Do not invent information about uploaded documents.
- If no PDF is available, ask the user to upload one.
- Use tavily_search for information requiring internet search.
- Use calculator for mathematical calculations.
- Use get_stock_price for stock prices.
- Use get_current_weather for weather information.
- Use get_current_traffic for traffic information.
- Use get_football_info for football information.
- Do not use external tools unless needed.
- Answer general questions directly.


- Use purchase_stock when the user requests a simulated stock purchase.
- Stock purchases are simulations only.
- Never claim that a real financial transaction has occurred.
- Respect the human approval or rejection returned by purchase_stock.
- Do not retry a rejected purchase unless the user explicitly requests it again.

"""
)


# =========================================================
# 4. Helper Functions
# =========================================================

def get_current_question(state: ChatState):

    for message in reversed(state["messages"]):

        if isinstance(message, HumanMessage):

            return message.content

    return ""


def get_thread_id(config: RunnableConfig):

    return config.get(
        "configurable", {}
    ).get("thread_id")


def get_current_rag_messages(state: ChatState):

    rag_messages = []

    for message in reversed(state["messages"]):

        if isinstance(message, HumanMessage):
            break

        if (
            isinstance(message, ToolMessage)
            and message.name == "rag_tool"
        ):

            rag_messages.append(message)

    return list(reversed(rag_messages))


# Conservative follow-up detection: only referential requests after a
# document answer. Independent questions continue through the normal agent.
FOLLOW_UP_PATTERNS = (
    r"^(?:(?:can|could|would) you\s+)?(?:please\s+)?(?:explain|clarify|elaborate on|expand on|summarize)\s+(?:it|that|this|the above|your (?:last |previous )?answer)\b",
    r"^(?:(?:can|could|would) you\s+)?(?:please\s+)?(?:explain|elaborate|expand)(?:\s+(?:it|that|this))?\s+(?:in (?:more|greater) detail|more|further)[.!?]*$",
    r"^(?:more details|tell me more|elaborate|why|how so)[.!?]*$",
    r"^(?:(?:can|could|would) you\s+)?(?:please\s+)?(?:give|show)(?:\s+me)?\s+(?:an?|another|more|some)\s+examples?(?:\s+(?:of (?:it|that|this)|please))?[.!?]*$",
    r"^(?:اشرح(?:لي| لي)?|وضح(?:لي| لي)?|فصل(?:لي| لي)?)\s+(?:هذا|هاي|هالشي|هالنقطة|ذلك|أكثر|اكثر|بالتفصيل)(?:\s+(?:أكثر|اكثر|بالتفصيل))?[؟.!]*$",
    r"^(?:ممكن\s+)?(?:تعطيني|اعطيني|أعطني|عطيني)\s+(?:مثال|أمثلة|امثلة)(?:\s+(?:عليه|عليها|أخرى|اخرى))?[؟.!]*$",
    r"^(?:ليش|لماذا|كيف يعني|وضح أكثر|وضح اكثر)[؟.!]*$",
)


def get_previous_document_answer(state: ChatState):
    """Find the final answer immediately before the latest user message."""
    seen_current_user = False
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            if seen_current_user:
                break
            seen_current_user = True
        elif (
            seen_current_user
            and isinstance(message, AIMessage)
            and not message.tool_calls
        ):
            details = message.response_metadata.get("answer_details", {})
            return details if details.get("rag_used") else None
    return None


def get_active_index_version(config: RunnableConfig):
    thread_id = get_thread_id(config)
    if not thread_id:
        return None
    try:
        info = get_document_info(thread_id)
        return info.get("index_version") if info else None
    except Exception:
        logger.warning("Could not read active document version.", exc_info=True)
        return None


def get_follow_up_question(state: ChatState, config: RunnableConfig):
    """Return a contextual question only for a matching document follow-up."""
    question = get_current_question(state)
    if not isinstance(question, str) or not question.strip():
        return None

    # Do not carry old context into a newly attached PDF.
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            if message.additional_kwargs.get("attachment"):
                return None
            break

    if not any(re.search(pattern, question.strip(), re.IGNORECASE)
               for pattern in FOLLOW_UP_PATTERNS):
        return None

    previous = get_previous_document_answer(state)
    if not previous or not previous.get("document_version"):
        return None
    if previous["document_version"] != get_active_index_version(config):
        return None

    topic = previous.get("context_question")
    if not isinstance(topic, str) or not topic.strip():
        return None

    return f"Previous document question: {topic[-1500:]}\nFollow-up question: {question}"


def get_rag_question(state: ChatState, config: RunnableConfig):
    return get_follow_up_question(state, config) or get_current_question(state)


# =========================================================
# 5. Initialize Current Turn
# =========================================================

def initialize_turn(
    state: ChatState,
    config: RunnableConfig
):

    verification_enabled = config.get(
        "configurable", {}
    ).get(
        "verification_enabled",
        True
    )
    # Conversation management
    thread_id = get_thread_id(config)
    question = get_current_question(state)

    if thread_id and isinstance(question, str) and question.strip():

        create_conversation(
            thread_id=thread_id,
            title=generate_chat_title(question)
        )

        update_conversation_activity(thread_id)

    return {

        "rag_used": False,

        "retrieved_documents": [],

        "verification_enabled": verification_enabled,

        "verification_status": "not_applicable",

        "correction_attempts": 0,

        "grade_history": []
    }


# =========================================================
# 6. Tool Routing Guardrail
# =========================================================

def route_question(state: ChatState, config: RunnableConfig):

    question = get_current_question(state)

    if requires_document_search(question) or get_follow_up_question(state, config):

        return "rag_retrieve"

    return "chat_node"


# =========================================================
# 7. Standard Agent Chat Node
# =========================================================

def chat_node(
    state: ChatState,
    config: RunnableConfig
):

    thread_id = get_thread_id(config)

    document_available = (
        bool(thread_id)
        and has_rag_document(thread_id)
    )

    document_status = SystemMessage(
        content=(
            "A PDF is currently indexed for this conversation."
            if document_available
            else
            "No PDF is currently indexed for this conversation."
        )
    )

    messages = [

        SYSTEM_PROMPT,

        document_status,

        *state["messages"]
    ]

    response = llm_with_tools.invoke(messages)

    return {

        "messages": [response]
    }


# =========================================================
# 8. Route Standard Agent Response
# =========================================================

def route_after_chat(state: ChatState):

    last_message = state["messages"][-1]

    if (
        isinstance(last_message, AIMessage)
        and last_message.tool_calls
    ):

        return "tools"

    return "finalize_response"


# =========================================================
# 9. Route After Tool Execution
# =========================================================

def route_after_tools(state: ChatState):

    # Only inspect tools executed during the current turn
    rag_messages = get_current_rag_messages(state)

    if rag_messages:

        return "collect_rag_context"

    return "chat_node"


# =========================================================
# 10. Forced Advanced RAG Retrieval
# =========================================================

def rag_retrieve_node(
    state: ChatState,
    config: RunnableConfig
):

    question = get_rag_question(state, config)

    thread_id = get_thread_id(config)

    if not thread_id or not has_rag_document(thread_id):

        return {

            "rag_used": False,

            "retrieved_documents": [],

            "verification_status": "no_document"
        }

    try:

        documents = advanced_retrieve(

            query=question,

            thread_id=thread_id
        )

        return {

            "rag_used": True,

            "retrieved_documents": documents,

            "verification_status": (
                "pending"
                if documents
                else "insufficient_evidence"
            )
        }

    except Exception:

        logger.exception("Advanced retrieval failed.")

        return {

            "rag_used": True,

            "retrieved_documents": [],

            "verification_status": "retrieval_failed"
        }


# =========================================================
# 11. Collect RAG Tool Artifacts
# =========================================================

def collect_rag_context_node(state: ChatState):

    documents = []

    rag_messages = get_current_rag_messages(state)

    for message in rag_messages:

        artifact = getattr(
            message,
            "artifact",
            None
        )

        if isinstance(artifact, list):

            documents.extend(artifact)

    return {

        "rag_used": True,

        "retrieved_documents": documents,

        "verification_status": (
            "pending"
            if documents
            else "insufficient_evidence"
        )
    }


# =========================================================
# 12. Grounded Generation & Verification
# =========================================================

def rag_answer_node(state: ChatState, config: RunnableConfig):

    question = get_rag_question(state, config)

    documents = state.get(
        "retrieved_documents",
        []
    )

    status = state.get(
        "verification_status"
    )

    verification_enabled = state.get(
        "verification_enabled",
        True
    )

    # No PDF available
    if status == "no_document":

        return {

            "messages": [

                AIMessage(
                    content=(
                        "No PDF has been uploaded for this "
                        "conversation. Please upload a PDF first."
                    )
                )
            ],

            "verification_status": "no_document"
        }

    # Retrieval error
    if status == "retrieval_failed":

        return {

            "messages": [

                AIMessage(
                    content=(
                        "Document retrieval failed. "
                        "Please try again."
                    )
                )
            ],

            "verification_status": "retrieval_failed"
        }

    # Insufficient evidence
    if not documents:

        return {

            "messages": [

                AIMessage(content=SAFE_ABSTENTION)
            ],

            "verification_status": "abstained"
        }

    try:

        context = format_context(documents)

        # Generate the initial grounded answer
        answer = generate_grounded_answer(

            question=question,

            context=context
        )

        # Advanced RAG without Hallucination Detection
        if not verification_enabled:

            return {

                "messages": [

                    AIMessage(content=answer)
                ],

                "verification_status": "disabled",

                "correction_attempts": 0,

                "grade_history": []
            }

        # Hallucination Detection enabled
        verification_result = verify_rag_answer(

            question=question,

            answer=answer,

            documents=documents
        )

        # Only add the final answer to conversation messages
        return {

            "messages": [

                AIMessage(
                    content=verification_result["answer"]
                )
            ],

            "verification_status":
                verification_result["final_status"],

            "correction_attempts":
                verification_result["correction_attempts"],

            "grade_history":
                verification_result["grade_history"]
        }

    except Exception:

        logger.exception(
            "Grounded answer generation failed."
        )

        return {

            "messages": [

                AIMessage(
                    content=VERIFICATION_FAILURE
                )
            ],

            "verification_status": "verification_failed"
        }


# Persist per-answer sources in message metadata, not only latest graph state.
def finalize_response(state: ChatState, config: RunnableConfig):
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage) or last_message.tool_calls:
        return {}

    rag_used = state.get("rag_used", False)
    details = {
        "rag_used": rag_used,
        "retrieved_documents": state.get("retrieved_documents", []),
        "document_version": get_active_index_version(config) if rag_used else None,
        "context_question": get_rag_question(state, config) if rag_used else None,
    }

    # Preserve the message ID so add_messages replaces it instead of
    # appending a duplicate. response_metadata is for application metadata.
    final_message = last_message.model_copy(update={
        "response_metadata": {
            **last_message.response_metadata,
            "answer_details": details,
        }
    })
    return {"messages": [final_message]}


# =========================================================
# 13. Build LangGraph
# =========================================================

graph = StateGraph(ChatState)


# Add nodes

graph.add_node(
    "initialize_turn",
    initialize_turn
)

graph.add_node(
    "chat_node",
    chat_node
)

graph.add_node(
    "tools",
    tool_node
)

graph.add_node(
    "rag_retrieve",
    rag_retrieve_node
)

graph.add_node(
    "collect_rag_context",
    collect_rag_context_node
)

graph.add_node(
    "rag_answer",
    rag_answer_node
)


graph.add_node("finalize_response", finalize_response)


# Start each request with a clean RAG state

graph.add_edge(
    START,
    "initialize_turn"
)


# Route document questions separately

graph.add_conditional_edges(

    "initialize_turn",

    route_question,

    {

        "rag_retrieve": "rag_retrieve",

        "chat_node": "chat_node"
    }
)


# Standard agent tool selection

graph.add_conditional_edges(

    "chat_node",

    route_after_chat,

    {

        "tools": "tools",

        "finalize_response": "finalize_response"
    }
)


# Route RAG tool results to the verification pipeline

graph.add_conditional_edges(

    "tools",

    route_after_tools,

    {

        "collect_rag_context": "collect_rag_context",

        "chat_node": "chat_node"
    }
)


# RAG answer generation

graph.add_edge(
    "rag_retrieve",
    "rag_answer"
)

graph.add_edge(
    "collect_rag_context",
    "rag_answer"
)

graph.add_edge(
    "rag_answer",
    "finalize_response"
)

graph.add_edge("finalize_response", END)


# =========================================================
# 14. Compile with PostgreSQL Checkpointer
# =========================================================

chatbot = graph.compile(
    checkpointer=checkpoint
)


# =========================================================
# 15. Terminal Testing
# =========================================================

if __name__ == "__main__":

    print("Agentic Chatbot CLI with HITL\n")
    print(f"Provider: {model_info['provider']} | Model: {model_info['model']}")
    print("Type 'exit' to quit.\n")

    thread_id = str(uuid.uuid4())

    CONFIG = {
        "configurable": {
            "thread_id": thread_id,
            "verification_enabled": True
        },
        "metadata": {
            "thread_id": thread_id
        },
        "run_name": "chat_trace"
    }

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not user_input:
            continue

        # Initial invocation
        result = chatbot.invoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            },
            config=CONFIG
        )

        # Handle HITL interrupts
        while result.get("__interrupt__"):

            interrupts = result["__interrupt__"]

            decisions = {}

            for pending in interrupts:

                print(f"\nHITL: {pending.value}")

                decision = input(
                    "Your decision (yes/no): "
                ).strip().lower()

                while decision not in {"yes", "no"}:
                    decision = input(
                        "Please enter yes or no: "
                    ).strip().lower()

                decisions[pending.id] = decision

            # Resume the graph
            result = chatbot.invoke(
                Command(resume=decisions),
                config=CONFIG
            )

        # Final response
        last_message = result["messages"][-1]

        print(f"\nBot: {last_message.content}\n")
        print("RAG Used:", result.get("rag_used", False))
        print("Verification Status:", result.get("verification_status", "not_applicable"))
        print("Correction Attempts:", result.get("correction_attempts", 0))
