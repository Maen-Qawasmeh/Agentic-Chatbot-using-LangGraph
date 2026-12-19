import uuid
import re
import os
import tempfile
import time
import logging

import streamlit as st

from backend.chatbot import chatbot
from backend.memory import (
    get_all_conversations,
    rename_conversation,
    delete_conversation,
)
from backend.llm import get_model_info
from langgraph.types import Command

from backend.rag import (
    ingest_rag_document,
    has_rag_document,
    get_document_info
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    AIMessageChunk
)


# =========================================================
# 1. Response Formatting
# =========================================================

def format_response(content):

    if not isinstance(content, str):
        return content

    # Fix malformed inline LaTeX delimiters
    content = re.sub(
        r"(?<!\$)\$[ \t]+([^$\n]+?)[ \t]+\$(?!\$)",
        lambda match: "$" + match.group(1).strip() + "$",
        content
    )

    return content


logger = logging.getLogger(__name__)


def message_sources(message):
    """Read only the sources attached to this particular final answer."""
    details = message.response_metadata.get("answer_details", {})
    if isinstance(details, dict) and details.get("rag_used"):
        return details.get("retrieved_documents", []) or []
    return []


def chunk_text(chunk):
    """Extract visible text only; never render reasoning or tool arguments."""
    content = chunk.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str) or (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
        )
    return ""

def reveal_final_answer(placeholder, text):

    parts = re.findall(r"\S+\s*|\s+", text)

    step = 1

    for end in range(step, len(parts), step):

        placeholder.markdown(
            "".join(parts[:end]) + " ▌"
        )

        time.sleep(0.035)

    placeholder.markdown(text)


def display_attachment(filename):

    if filename:
        with st.container(border=True):
            st.text(f"📄 {filename}")
            st.caption("PDF Document")


# =========================================================
# 2. Conversation Helpers
# =========================================================

def generate_thread_id():

    return str(uuid.uuid4())


def reset_chat():
    # A new thread is only saved by initialize_turn after a message is sent.
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["message_history"] = []


def load_conversation(thread_id):

    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return state.values.get("messages", [])


def convert_messages(messages):

    converted_messages = []

    for message in messages:

        if isinstance(message, HumanMessage):

            role = "user"

        elif isinstance(message, AIMessage):

            # Ignore intermediate tool calls
            if message.tool_calls:
                continue

            role = "assistant"

        else:

            # Ignore internal tool messages
            continue

        attachment = (
            message.additional_kwargs.get("attachment")
            if role == "user" else None
        )

        if not message.content and not attachment:
            continue

        converted_messages.append({

            "role": role,

            "content": message.content,

            "attachment": attachment,
            "sources": message_sources(message) if role == "assistant" else []
        })

    return converted_messages


# =========================================================
# 3. Application Setup
# =========================================================

st.set_page_config(

    page_title="Agentic Chatbot",

    page_icon="🤖",

    layout="wide"
)

# ChatGPT-style user message bubble. Assistant messages remain unchanged.
st.markdown("""
<style>
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: rgba(128, 128, 128, 0.22);
    border-radius: 20px;
    padding: 0.8rem 1rem;
    width: fit-content;
    max-width: 85%;
    margin-left: auto;
    margin-right: 0;
    overflow-wrap: anywhere;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageContent"] {
    min-width: 0;
}
</style>
""", unsafe_allow_html=True)

st.title("Agentic Chatbot with LangGraph")

model_info = get_model_info()
st.caption("AI Assistant | Advanced RAG | Hallucination Detection")


# =========================================================
# 4. Session State
# =========================================================

if "message_history" not in st.session_state:

    st.session_state["message_history"] = []


if "thread_id" not in st.session_state:

    st.session_state["thread_id"] = generate_thread_id()


if "pending_attachments" not in st.session_state:
    st.session_state["pending_attachments"] = {}


if "verification_enabled" not in st.session_state:

    st.session_state["verification_enabled"] = True




# =========================================================
# 5. Sidebar — Conversations
# =========================================================

st.sidebar.title("My Conversations")


if st.sidebar.button(
    "New Chat",
    use_container_width=True
):

    reset_chat()

    st.rerun()


# PostgreSQL is the single source of truth for titles and ordering.
# Opening, renaming, or resuming a chat does not update its activity.
try:
    conversations = get_all_conversations()
except Exception:
    logger.exception("Could not load conversations.")
    st.sidebar.error("Could not load conversations. Please try again.")
    st.stop()

for conversation in conversations:
    thread_id = str(conversation["thread_id"])
    title = conversation["title"]
    is_active = thread_id == st.session_state["thread_id"]

    chat_col, menu_col = st.sidebar.columns([5, 1], gap="small")
    if chat_col.button(
        title,
        key=f"thread_{thread_id}",
        use_container_width=True,
        type="primary" if is_active else "secondary",
    ):
        try:
            messages = load_conversation(thread_id)
        except Exception:
            logger.exception("Could not open conversation.")
            st.sidebar.error("Could not open this conversation.")
        else:
            st.session_state["thread_id"] = thread_id
            st.session_state["message_history"] = convert_messages(messages)
            st.rerun()

    with menu_col.popover("⋯", use_container_width=True):
        st.caption(title)
        with st.form(key=f"rename_form_{thread_id}"):
            new_title = st.text_input(
                "Rename chat", value=title, max_chars=100,
                key=f"rename_title_{thread_id}_{title}",
            )
            save_title = st.form_submit_button("Save name")
        if save_title:
            try:
                if not rename_conversation(thread_id, new_title):
                    st.error("Conversation no longer exists.")
                else:
                    st.rerun()
            except ValueError as error:
                st.warning(str(error))
            except Exception:
                logger.exception("Could not rename conversation.")
                st.error("Could not rename this conversation.")

        st.divider()
        with st.form(key=f"delete_form_{thread_id}"):
            st.caption("Permanently delete this chat, its saved messages and PDF index.")
            confirmed_delete = st.checkbox(
                "I confirm deletion", key=f"confirm_delete_{thread_id}"
            )
            delete_requested = st.form_submit_button("Delete chat")
        if delete_requested:
            if not confirmed_delete:
                st.warning("Please confirm deletion first.")
            else:
                try:
                    delete_conversation(thread_id)
                except Exception:
                    logger.exception("Could not delete conversation.")
                    st.error("Deletion failed or was incomplete. Please check the terminal.")
                else:
                    st.session_state["pending_attachments"].pop(thread_id, None)
                    if is_active:
                        reset_chat()
                    st.rerun()


# =========================================================
# 6. Sidebar — RAG Settings
# =========================================================

st.sidebar.divider()

st.sidebar.subheader("RAG Settings")

st.sidebar.success("Advanced RAG Enabled")


verification_enabled = st.sidebar.toggle(

    "Hallucination Detection",

    key="verification_enabled",

    help=(
        "Verify document-based answers against retrieved "
        "evidence and correct unsupported claims. "
        "This may increase response time."
    )
)


if verification_enabled:

    st.sidebar.caption(
        "Answers are checked against retrieved evidence."
    )

else:

    st.sidebar.caption(
        "Advanced RAG without answer verification."
    )


# =========================================================
# 7. Sidebar — Active Document
# =========================================================

st.sidebar.divider()

st.sidebar.subheader("Active Document")

document_placeholder = st.sidebar.empty()


def display_active_document():

    thread_id = st.session_state["thread_id"]

    with document_placeholder.container():

        try:

            if has_rag_document(thread_id):

                info = get_document_info(thread_id)

                st.text(f"📄 {info['filename']}")

            else:

                st.info("No PDF uploaded.")

        except Exception:

            st.warning(
                "Could not load document information."
            )


display_active_document()


# =========================================================
# 8. Sidebar — System Information
# =========================================================

st.sidebar.divider()

st.sidebar.subheader("System Information")

st.sidebar.caption(f"LLM: {model_info['model']}")

st.sidebar.caption(f"Provider: {model_info['provider'].title()}")

st.sidebar.caption("Memory: PostgreSQL")

st.sidebar.caption("Vector Store: FAISS")

st.sidebar.caption("Retrieval: Hybrid Search + Reranking")


# =========================================================
# HITL — Recover pending approvals from the active checkpoint
# =========================================================

def get_pending_interrupts(snapshot):
    return [
        pending
        for task in snapshot.tasks
        for pending in task.interrupts
    ]


CONFIG = {
    "configurable": {
        "thread_id": st.session_state["thread_id"],
        "verification_enabled": verification_enabled,
    },
    "metadata": {
        "thread_id": st.session_state["thread_id"],
    },
    "run_name": "chat_trace",
}

try:
    active_state = chatbot.get_state(config=CONFIG)
    pending_interrupts = get_pending_interrupts(active_state)
except Exception:
    st.error("Could not load the conversation state. Please try again.")
    st.stop()

# Restore the paused conversation from PostgreSQL, including the user question.
if pending_interrupts:
    st.session_state["message_history"] = convert_messages(
        active_state.values.get("messages", [])
    )


# =========================================================
# 12. Display Retrieved Sources
# =========================================================

def display_retrieved_sources(documents):

    if not documents:
        return


    with st.expander("📚 Retrieved Sources"):

        st.caption(
            "These are the retrieved evidence chunks, "
            "not independently verified citations."
        )

        sources = {}

        for document in documents:

            source = document.get(
                "source",
                "Unknown source"
            )

            page = document.get(
                "page",
                "Unknown page"
            )

            if source not in sources:

                sources[source] = set()

            sources[source].add(page)


        for source, pages in sources.items():

            st.markdown(f"**{source}**")

            ordered_pages = sorted(
                pages,
                key=lambda page: (
                    not isinstance(page, int),
                    page if isinstance(page, int) else str(page)
                )
            )

            page_text = ", ".join(

                str(page)

                for page in ordered_pages
            )

            st.write(
                f"PDF Pages: {page_text}"
            )


        st.divider()

        st.caption("Retrieved Evidence")


        for index, document in enumerate(

            documents,

            start=1
        ):

            st.markdown(

                f"**Document {index} — "
                f"Page {document.get('page', 'Unknown')}**"
            )

            st.caption(

                f"Source: "
                f"{document.get('source', 'Unknown')}"
            )

            st.text(
                document.get("content", "")[:500]
            )

            st.divider()


# =========================================================
# 9. Display Conversation History
# =========================================================

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        if message.get("attachment"):
            display_attachment(message["attachment"])

        if message["content"]:
            st.markdown(
                format_response(message["content"])
            )

        if message["role"] == "assistant":
            display_retrieved_sources(message.get("sources", []))
            st.empty()
# =========================================================
# HITL — Human approval interface
# =========================================================

resume_input = None

if pending_interrupts:
    approval_placeholder = st.empty()
    with approval_placeholder.container():
        st.markdown("**Approval Required**")

        with st.form(
            key=f"hitl_{st.session_state['thread_id']}_{pending_interrupts[0].id}"
        ):
            decisions = {}

            for pending in pending_interrupts:
                st.write(pending.value)
                choice = st.radio(
                    "Your decision",
                    options=["Approve", "Reject"],
                    index=None,
                    horizontal=True,
                    key=f"hitl_choice_{st.session_state['thread_id']}_{pending.id}",
                )
                if choice is not None:
                    decisions[pending.id] = (
                        "yes" if choice == "Approve" else "no"
                    )

            confirmed = st.form_submit_button("Confirm decision")

        if confirmed:
            if len(decisions) != len(pending_interrupts):
                st.warning("Please select a decision for every approval request.")
            else:
                resume_input = Command(resume=decisions)
                approval_placeholder.empty()


# =========================================================
# 10. Chat Input with PDF Attachment
# =========================================================

submission = None

if resume_input is None:
    submission = st.chat_input(

        "Type here",

        key="conversation_input",

        accept_file=True,

        file_type=["pdf"],
        disabled=bool(pending_interrupts)
    )


user_input = None

upload_failed = False
uploaded_filename = None
submission_preview = None


# =========================================================
# 11. PDF Document Processing
# =========================================================

if submission and not pending_interrupts:

    user_input = submission.text.strip()

    uploaded_files = submission.files

    if uploaded_files:

        uploaded_pdf = uploaded_files[0]

        temporary_file_path = None
        submission_preview = st.empty()
        with submission_preview.container():
            with st.chat_message("user"):
                display_attachment(uploaded_pdf.name)
                if user_input:
                    st.markdown(user_input)

        try:

            # Save the uploaded PDF temporarily
            with tempfile.NamedTemporaryFile(

                delete=False,

                suffix=".pdf"

            ) as temporary_file:

                temporary_file.write(
                    uploaded_pdf.getvalue()
                )

                temporary_file_path = temporary_file.name


            # Process PDF using Advanced RAG
            with st.spinner(

                f"Processing {uploaded_pdf.name}..."

            ):

                document_info = ingest_rag_document(

                    file_path=temporary_file_path,

                    thread_id=st.session_state["thread_id"],

                    original_filename=uploaded_pdf.name
                )


            uploaded_filename = uploaded_pdf.name
            st.session_state["pending_attachments"][
                st.session_state["thread_id"]
            ] = uploaded_filename

            display_active_document()


        except Exception as e:
            
            upload_failed = True

            logger.exception("PDF processing failed.")

            st.error(
                "PDF processing failed. "
                "Please check the file and try again."
            )

            st.exception(e)


        finally:

            # Remove the temporary PDF
            if (

                temporary_file_path

                and os.path.exists(temporary_file_path)

            ):

                try:

                    os.remove(temporary_file_path)

                except OSError:

                    st.warning(
                        "Could not remove the temporary file."
                    )


# =========================================================
# 14. Process User Message
# =========================================================

# If a PDF was submitted without a question, keep its name attached
# to the next question in this conversation (within this session).
if not uploaded_filename and not upload_failed:
    uploaded_filename = st.session_state["pending_attachments"].get(
        st.session_state["thread_id"]
    )

if uploaded_filename and not user_input and not upload_failed and not pending_interrupts:
    if submission_preview is None:
        with st.chat_message("user"):
            display_attachment(uploaded_filename)
    st.caption("Ask a question about the attached PDF.")

if user_input and not upload_failed:

    st.session_state["message_history"].append({

        "role": "user",

        "content": user_input,

        "attachment": uploaded_filename
    })

    # initialize_turn updates the persisted activity when the message is sent.


    if submission_preview is None:
        with st.chat_message("user"):
            if uploaded_filename:
                display_attachment(uploaded_filename)
            st.markdown(user_input)


    graph_input = {
        "messages": [
            HumanMessage(
                content=user_input,
                additional_kwargs=(
                    {"attachment": uploaded_filename}
                    if uploaded_filename else {}
                ),
            )
        ]
    }

elif resume_input is not None:
    # Resume the existing turn without adding a duplicate HumanMessage.
    graph_input = resume_input

else:
    graph_input = None


if graph_input is not None:

    # =====================================================
    # 15. Safe Graph Streaming
    # =====================================================

    with st.chat_message("assistant"):

        progress = st.empty()
        answer_placeholder = st.empty()
        progress.caption("Thinking...")

        try:
            # A conversation with a PDF can enter RAG via a later tool call.
            # Buffer ALL model output in that case, even during chat_node.
            # No unverified RAG generation or grader tokens reach the UI.
            allow_live_stream = not has_rag_document(
                st.session_state["thread_id"]
            )
            live_text = ""
            tool_call_seen = False

            for mode, event in chatbot.stream(
                graph_input,
                config=CONFIG,
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":
                    chunk, metadata = event
                    if (
                        not allow_live_stream
                        or metadata.get("langgraph_node") != "chat_node"
                        or not isinstance(chunk, AIMessageChunk)
                    ):
                        continue

                    if chunk.tool_call_chunks or chunk.tool_calls or chunk.invalid_tool_calls:
                        tool_call_seen = True
                        live_text = ""
                        answer_placeholder.empty()
                        progress.caption("Thinking...")
                        continue

                    if not tool_call_seen:
                        text = chunk_text(chunk)
                        if text:
                            live_text += text
                            progress.empty()
                            answer_placeholder.markdown(live_text + " ▌")
                            time.sleep(0.025)

                elif mode == "updates":
                    for node_name, node_output in event.items():
                        if node_name == "__interrupt__":
                            answer_placeholder.empty()
                            progress.caption("Waiting for your approval...")
                            continue
                        if not isinstance(node_output, dict):
                            continue
                        if node_name == "chat_node":
                            for message in node_output.get("messages", []):
                                if isinstance(message, AIMessage) and message.tool_calls:
                                    live_text = ""
                                    tool_call_seen = True
                                    answer_placeholder.empty()
                                    progress.caption("Thinking...")
                        elif node_name == "tools":
                            # A new chat_node invocation may generate the final answer.
                            tool_call_seen = False
                            live_text = ""
                        elif node_name in {"rag_retrieve", "collect_rag_context", "rag_answer"}:
                            allow_live_stream = False
                            live_text = ""
                            answer_placeholder.empty()
                            progress.caption("Thinking...")

            final_state = chatbot.get_state(config=CONFIG)
            result = final_state.values

            # Paused tool execution is not an error or a final response.
            if get_pending_interrupts(final_state):
                st.session_state["message_history"] = convert_messages(
                    result.get("messages", [])
                )
                st.session_state["pending_attachments"].pop(
                    st.session_state["thread_id"], None
                )
                answer_placeholder.empty()
                progress.empty()
                st.rerun()

            messages = result.get("messages", [])
            if not messages:
                raise RuntimeError("No messages returned by the graph.")

            final_message = messages[-1]
            if (
                not isinstance(final_message, AIMessage)
                or final_message.tool_calls
                or not final_message.content
            ):
                raise RuntimeError("No final assistant response was returned.")

            ai_message = format_response(final_message.content)
            sources = message_sources(final_message)
            # For this new answer only, tolerate a missing metadata field.
            # Never assign latest-turn sources to older messages.
            if "answer_details" not in final_message.response_metadata and result.get("rag_used"):
                sources = result.get("retrieved_documents", [])

            progress.empty()
            if isinstance(ai_message, str) and not live_text:
                reveal_final_answer(answer_placeholder, ai_message)
            else:
                answer_placeholder.markdown(ai_message)
            display_retrieved_sources(sources)

            st.session_state["message_history"] = convert_messages(messages)
            if sources and st.session_state["message_history"]:
                st.session_state["message_history"][-1]["sources"] = sources
            st.session_state["pending_attachments"].pop(
                st.session_state["thread_id"], None
            )
            # Refresh the sidebar from PostgreSQL only after the new turn.
            # The completed answer and sources are already in session history.
            if user_input:
                st.rerun()

        except Exception:
            logger.exception("Chat execution failed.")
            progress.empty()
            answer_placeholder.empty()
            st.error(
                "An error occurred while processing your request. "
                "Please check LangSmith or the terminal."
            )


# The original input was not rendered during approval submission.
# Restore it after resume, without discarding the just-rendered final answer.
if resume_input is not None:
    try:
        still_pending = bool(get_pending_interrupts(
            chatbot.get_state(config=CONFIG)
        ))
    except Exception:
        still_pending = True

    if still_pending:
        st.button("Reload approval request")

    st.chat_input(
        "Type here",
        key="conversation_input",
        accept_file=True,
        file_type=["pdf"],
        disabled=still_pending,
    )
