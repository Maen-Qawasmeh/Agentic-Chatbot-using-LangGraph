import os
import uuid
import shutil

from pathlib import Path
from dotenv import load_dotenv
from psycopg.rows import dict_row
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.messages import HumanMessage

import psycopg


# =========================================================
# 1. Environment Variables
# =========================================================

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VECTOR_STORE_PATH = (
    PROJECT_ROOT / "vector_store" / "threads"
)


# =========================================================
# 2. PostgreSQL Connections
# =========================================================

def create_db_connection():

    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row
    )


# Dedicated connection for LangGraph checkpoints
conn = create_db_connection()

# Separate connection for conversation metadata
metadata_conn = create_db_connection()


# =========================================================
# 3. Checkpointer
# =========================================================

checkpoint = PostgresSaver(conn)

checkpoint.setup()


# =========================================================
# 4. Conversation Metadata Table
# =========================================================

def setup_conversations_table():

    with metadata_conn.cursor() as cursor:

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'New Chat',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)


setup_conversations_table()


# =========================================================
# 5. Existing Thread Management
# =========================================================

def get_all_threads():

    threads = {}

    for ckpt in checkpoint.list(None):

        thread_id = str(
            ckpt.config["configurable"]["thread_id"]
        )

        timestamp = ckpt.checkpoint.get("ts", "")

        if (
            thread_id not in threads
            or timestamp > threads[thread_id]
        ):
            threads[thread_id] = timestamp

    return sorted(
        threads,
        key=threads.get,
        reverse=True
    )


# =========================================================
# 6. Automatic Conversation Title
# =========================================================

def generate_chat_title(question: str):

    question = " ".join(question.split())

    if not question:
        return "New Chat"

    words = question.split()

    title = " ".join(words[:7])

    if len(words) > 7:
        title += "..."

    if len(title) > 60:
        title = title[:57].rstrip() + "..."

    return title


# =========================================================
# 7. Create Conversation
# =========================================================

def create_conversation(
    thread_id: str,
    title: str = "New Chat"
):

    title = title.strip()[:100] or "New Chat"

    with metadata_conn.cursor() as cursor:

        cursor.execute("""
            INSERT INTO conversations (
                thread_id,
                title
            )
            VALUES (%s, %s)
            ON CONFLICT (thread_id) DO NOTHING
        """, (str(thread_id), title))


# =========================================================
# 8. Get Conversation Title
# =========================================================

def get_conversation_title(thread_id: str):

    with metadata_conn.cursor() as cursor:

        cursor.execute("""
            SELECT title
            FROM conversations
            WHERE thread_id = %s
        """, (str(thread_id),))

        result = cursor.fetchone()

    return result["title"] if result else None


# =========================================================
# 9. Update Conversation Activity
# =========================================================

def update_conversation_activity(thread_id: str):

    with metadata_conn.cursor() as cursor:

        cursor.execute("""
            UPDATE conversations
            SET updated_at = NOW()
            WHERE thread_id = %s
        """, (str(thread_id),))


# =========================================================
# 10. Migrate Existing Conversations
# =========================================================

def sync_existing_conversations():

    for thread_id in get_all_threads():

        if get_conversation_title(thread_id) is not None:
            continue

        title = "Untitled Chat"

        saved = checkpoint.get_tuple({
            "configurable": {
                "thread_id": thread_id
            }
        })

        timestamp = None

        if saved:

            messages = saved.checkpoint.get(
                "channel_values", {}
            ).get("messages", [])

            timestamp = saved.checkpoint.get("ts")

            for message in messages:

                if (
                    isinstance(message, HumanMessage)
                    and isinstance(message.content, str)
                    and message.content.strip()
                ):

                    title = generate_chat_title(
                        message.content
                    )

                    break

        with metadata_conn.cursor() as cursor:

            cursor.execute("""
                INSERT INTO conversations (
                    thread_id,
                    title,
                    created_at,
                    updated_at
                )
                VALUES (
                    %s,
                    %s,
                    COALESCE(%s::timestamptz, NOW()),
                    COALESCE(%s::timestamptz, NOW())
                )
                ON CONFLICT (thread_id) DO NOTHING
            """, (
                thread_id,
                title,
                timestamp,
                timestamp
            ))


# =========================================================
# 11. Get All Conversations
# =========================================================

def get_all_conversations():

    sync_existing_conversations()

    with metadata_conn.cursor() as cursor:

        cursor.execute("""
            SELECT
                thread_id,
                title,
                created_at,
                updated_at
            FROM conversations
            ORDER BY updated_at DESC, thread_id
        """)

        return cursor.fetchall()


# =========================================================
# 12. Rename Conversation
# =========================================================

def rename_conversation(
    thread_id: str,
    new_title: str
):

    new_title = new_title.strip()

    if not new_title:
        raise ValueError(
            "Conversation title cannot be empty."
        )

    if len(new_title) > 100:
        raise ValueError(
            "Conversation title is too long."
        )

    with metadata_conn.cursor() as cursor:

        cursor.execute("""
            UPDATE conversations
            SET title = %s
            WHERE thread_id = %s
        """, (
            new_title,
            str(thread_id)
        ))

        return cursor.rowcount > 0


# =========================================================
# 13. Delete Conversation Vector Store
# =========================================================

def delete_conversation_vector_store(thread_id: str):

    try:
        safe_thread_id = str(uuid.UUID(str(thread_id)))

    except ValueError:
        # Legacy threads may not have UUID identifiers.
        return

    root = VECTOR_STORE_PATH.resolve()

    thread_path = root / safe_thread_id

    if thread_path.is_symlink():
        raise ValueError("Unsafe vector store path.")

    if thread_path.resolve().parent != root:
        raise ValueError("Unsafe vector store path.")

    if thread_path.exists():
        shutil.rmtree(thread_path)


# =========================================================
# 14. Delete Conversation
# =========================================================

def delete_conversation(thread_id: str):

    thread_id = str(thread_id)

    # Remove the conversation's local vector store.
    delete_conversation_vector_store(thread_id)

    # Remove LangGraph checkpoints and pending writes.
    checkpoint.delete_thread(thread_id)

    # Remove the conversation metadata.
    with metadata_conn.cursor() as cursor:

        cursor.execute("""
            DELETE FROM conversations
            WHERE thread_id = %s
        """, (thread_id,))

    return True