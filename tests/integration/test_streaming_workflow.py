import pytest

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    AIMessageChunk,
    ToolMessage
)

from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel
)

from langgraph.types import Command


pytestmark = pytest.mark.integration


# ================= Message Streaming =================


def test_message_streaming(
    chatbot_module,
    config,
    mocker
):

    expected_answer = "Hello Maen, streaming works."

    fake_model = FakeListChatModel(
        responses=[expected_answer]
    )

    mocker.patch.object(
        chatbot_module,
        "llm_with_tools",
        fake_model
    )

    chatbot = chatbot_module.chatbot

    chunks = []
    completed_nodes = []

    for mode, event in chatbot.stream(
        {
            "messages": [
                HumanMessage(content="Hello")
            ]
        },
        config=config,
        stream_mode=["messages", "updates"]
    ):

        if mode == "messages":

            chunk, metadata = event

            if (
                isinstance(chunk, AIMessageChunk)
                and metadata.get("langgraph_node") == "chat_node"
                and chunk.content
            ):

                chunks.append(chunk.content)

        elif mode == "updates":

            completed_nodes.extend(event.keys())

    # Verify incremental streaming
    assert len(chunks) > 1

    assert "".join(chunks) == expected_answer

    # Verify graph execution
    assert "initialize_turn" in completed_nodes
    assert "chat_node" in completed_nodes
    assert "finalize_response" in completed_nodes

    # Verify final stored state
    state = chatbot.get_state(config).values

    assert state["messages"][-1].content == expected_answer

    assert state["rag_used"] is False


# ================= Tool Streaming =================


def test_tool_streaming(
    chatbot_module,
    config
):

    chatbot = chatbot_module.chatbot

    chatbot_module.llm_with_tools.invoke.side_effect = [

        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculator",
                    "args": {
                        "expression": "125 * 48"
                    },
                    "id": "stream-calculator-001",
                    "type": "tool_call"
                }
            ]
        ),

        AIMessage(content="The result is 6000.")
    ]

    completed_nodes = []

    for mode, event in chatbot.stream(
        {
            "messages": [
                HumanMessage(
                    content="Calculate 125 * 48"
                )
            ]
        },
        config=config,
        stream_mode=["messages", "updates"]
    ):

        if mode == "updates":

            completed_nodes.extend(event.keys())

    # Verify workflow execution order
    assert "initialize_turn" in completed_nodes
    assert "tools" in completed_nodes
    assert "finalize_response" in completed_nodes

    assert completed_nodes.count("chat_node") == 2

    assert (
        completed_nodes.index("chat_node")
        < completed_nodes.index("tools")
        < completed_nodes.index("finalize_response")
    )

    # Verify actual tool response
    state = chatbot.get_state(config).values

    tool_messages = [
        message
        for message in state["messages"]
        if isinstance(message, ToolMessage)
        and message.name == "calculator"
    ]

    assert len(tool_messages) == 1

    assert str(tool_messages[0].content) == "6000"

    assert (
        state["messages"][-1].content
        == "The result is 6000."
    )


# ================= HITL Streaming =================


def test_hitl_streaming_interrupt_and_resume(
    chatbot_module,
    config
):

    chatbot = chatbot_module.chatbot

    final_answer = "The simulated purchase was approved."

    chatbot_module.llm_with_tools.invoke.side_effect = [

        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "purchase_stock",
                    "args": {
                        "symbol": "AAPL",
                        "quantity": 10
                    },
                    "id": "stream-hitl-001",
                    "type": "tool_call"
                }
            ]
        ),

        AIMessage(content=final_answer)
    ]

    interrupts = []

    # Start streaming
    for mode, event in chatbot.stream(
        {
            "messages": [
                HumanMessage(
                    content="Simulate buying 10 shares of AAPL."
                )
            ]
        },
        config=config,
        stream_mode=["messages", "updates"]
    ):

        if mode == "updates":

            if "__interrupt__" in event:

                interrupts.extend(
                    event["__interrupt__"]
                )

    # Verify interrupted execution
    assert len(interrupts) == 1

    pending_interrupt = interrupts[0]

    assert "10 shares of AAPL" in str(
        pending_interrupt.value
    )

    paused_state = chatbot.get_state(config)

    assert not any(
        isinstance(message, ToolMessage)
        and message.name == "purchase_stock"
        for message in paused_state.values["messages"]
    )

    # Resume streaming
    resumed_nodes = []

    for mode, event in chatbot.stream(
        Command(
            resume={
                pending_interrupt.id: "yes"
            }
        ),
        config=config,
        stream_mode=["messages", "updates"]
    ):

        if mode == "updates":

            resumed_nodes.extend(event.keys())

    assert "__interrupt__" not in resumed_nodes

    assert "finalize_response" in resumed_nodes

    # Verify final state
    final_state = chatbot.get_state(config)

    assert not final_state.next

    assert (
        final_state.values["messages"][-1].content
        == final_answer
    )