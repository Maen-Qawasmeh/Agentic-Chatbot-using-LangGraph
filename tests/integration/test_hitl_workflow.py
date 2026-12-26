import json

import pytest

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.types import Command


@pytest.mark.integration
@pytest.mark.parametrize(
    "decision, expected_status, final_answer",
    [
        (
            "yes",
            "success",
            "The simulated purchase was approved."
        ),
        (
            "no",
            "cancelled",
            "The simulated purchase was declined."
        ),
    ]
)
def test_hitl_purchase_workflow(
    chatbot_module,
    config,
    decision,
    expected_status,
    final_answer
):

    chatbot = chatbot_module.chatbot

    # Mock LLM responses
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
                    "id": "purchase-call-001",
                    "type": "tool_call"
                }
            ]
        ),

        AIMessage(content=final_answer)
    ]

    # Step 1: Start the workflow
    result = chatbot.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Simulate buying 10 shares of AAPL."
                )
            ]
        },
        config=config
    )

    # Step 2: Verify that the workflow is interrupted
    assert "__interrupt__" in result

    interrupts = result["__interrupt__"]

    assert len(interrupts) == 1

    pending_interrupt = interrupts[0]

    assert "10 shares of AAPL" in str(
        pending_interrupt.value
    )

    # No completed tool response before approval
    assert not any(
        isinstance(message, ToolMessage)
        and message.name == "purchase_stock"
        for message in result["messages"]
    )

    assert (
        chatbot_module.llm_with_tools.invoke.call_count
        == 1
    )

    # Step 3: Resume with the human decision
    result = chatbot.invoke(
        Command(
            resume={
                pending_interrupt.id: decision
            }
        ),
        config=config
    )

    # Step 4: Verify that the workflow completed
    assert not result.get("__interrupt__")

    tool_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
        and message.name == "purchase_stock"
    ]

    assert len(tool_messages) == 1

    # Step 5: Validate the tool result
    tool_result = json.loads(
        tool_messages[0].content
    )

    assert tool_result["status"] == expected_status
    assert tool_result["simulation"] is True
    assert tool_result["symbol"] == "AAPL"
    assert tool_result["quantity"] == 10

    # Step 6: Validate the final response
    assert result["messages"][-1].content == final_answer

    assert (
        chatbot_module.llm_with_tools.invoke.call_count
        == 2
    )