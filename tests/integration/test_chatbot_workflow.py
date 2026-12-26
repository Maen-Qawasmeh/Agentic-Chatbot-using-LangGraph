import importlib
import json

import pytest

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)


# =========================================================
# 1. Shared RAG Dependencies
# =========================================================

@pytest.fixture
def rag_dependencies(chatbot_module, mocker):

    documents = [
        {
            "rank": 1,
            "source": "test_document.pdf",
            "page": 1,
            "content": (
                "RAG retrieves relevant information "
                "and provides it to a language model."
            )
        }
    ]

    answer = "RAG retrieves relevant information."

    chatbot_module.has_rag_document.return_value = True

    chatbot_module.get_document_info.return_value = {
        "index_version": "test-index-version"
    }

    mock_retrieve = mocker.patch.object(
        chatbot_module,
        "advanced_retrieve",
        return_value=documents
    )

    hallucination = importlib.import_module(
        "backend.hallucination"
    )

    generator = mocker.patch.object(
        hallucination,
        "generator_llm"
    )

    generator.invoke.return_value = AIMessage(
        content=answer
    )

    grader = mocker.patch.object(
        hallucination,
        "hallucination_grader_llm"
    )

    grader.invoke.return_value = AIMessage(
        content=json.dumps({
            "verdict": "supported",
            "unsupported_claims": [],
            "reason": "Answer supported by evidence."
        })
    )

    return {
        "documents": documents,
        "answer": answer,
        "retrieve": mock_retrieve,
        "generator": generator,
        "grader": grader
    }


# =========================================================
# 2. General Chat Workflow
# =========================================================

@pytest.mark.integration
def test_general_chat_workflow(
    chatbot_module,
    config
):

    chatbot_module.llm_with_tools.invoke.return_value = (
        AIMessage(content="Hello! How can I help?")
    )

    result = chatbot_module.chatbot.invoke(
        {
            "messages": [
                HumanMessage(content="Hello")
            ]
        },
        config=config
    )

    assert result["messages"][-1].content == (
        "Hello! How can I help?"
    )

    assert result["rag_used"] is False
    assert result["retrieved_documents"] == []
    assert result["verification_status"] == "not_applicable"

    chatbot_module.llm_with_tools.invoke.assert_called_once()


# =========================================================
# 3. Calculator Tool Workflow
# =========================================================

@pytest.mark.integration
def test_calculator_workflow(
    chatbot_module,
    config
):

    chatbot_module.llm_with_tools.invoke.side_effect = [

        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculator",
                    "args": {
                        "expression": "125 * 48"
                    },
                    "id": "calculator-call-001",
                    "type": "tool_call"
                }
            ]
        ),

        AIMessage(
            content="125 × 48 = 6000"
        )
    ]

    result = chatbot_module.chatbot.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Calculate 125 * 48"
                )
            ]
        },
        config=config
    )

    tool_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1

    assert tool_messages[0].name == "calculator"
    assert tool_messages[0].content == "6000"

    assert result["messages"][-1].content == (
        "125 × 48 = 6000"
    )

    assert result["rag_used"] is False

    assert chatbot_module.llm_with_tools.invoke.call_count == 2


# =========================================================
# 4. Missing PDF Workflow
# =========================================================

@pytest.mark.integration
def test_missing_pdf_workflow(
    chatbot_module,
    config,
    mocker
):

    chatbot_module.has_rag_document.return_value = False

    mock_retrieve = mocker.patch.object(
        chatbot_module,
        "advanced_retrieve"
    )

    result = chatbot_module.chatbot.invoke(
        {
            "messages": [
                HumanMessage(
                    content="According to the PDF, what is RAG?"
                )
            ]
        },
        config=config
    )

    assert result["rag_used"] is False
    assert result["retrieved_documents"] == []
    assert result["verification_status"] == "no_document"

    assert "No PDF has been uploaded" in (
        result["messages"][-1].content
    )

    mock_retrieve.assert_not_called()

    chatbot_module.llm_with_tools.invoke.assert_not_called()


# =========================================================
# 5. Advanced RAG & Verification Workflow
# =========================================================

@pytest.mark.integration
@pytest.mark.parametrize(
    "verification_enabled, expected_status",
    [
        (True, "accepted"),
        (False, "disabled")
    ]
)
def test_rag_workflow(
    chatbot_module,
    config,
    rag_dependencies,
    verification_enabled,
    expected_status
):

    config["configurable"]["verification_enabled"] = (
        verification_enabled
    )

    result = chatbot_module.chatbot.invoke(
        {
            "messages": [
                HumanMessage(
                    content="According to the PDF, what is RAG?"
                )
            ]
        },
        config=config
    )

    assert result["rag_used"] is True

    assert result["retrieved_documents"] == (
        rag_dependencies["documents"]
    )

    assert result["verification_status"] == (
        expected_status
    )

    assert result["messages"][-1].content == (
        rag_dependencies["answer"]
    )

    assert result["correction_attempts"] == 0

    rag_dependencies["retrieve"].assert_called_once()

    rag_dependencies["generator"].invoke.assert_called_once()

    if verification_enabled:

        assert result["grade_history"]

        rag_dependencies["grader"].invoke.assert_called_once()

    else:

        assert result["grade_history"] == []

        rag_dependencies["grader"].invoke.assert_not_called()

    details = result["messages"][-1].response_metadata[
        "answer_details"
    ]

    assert details["retrieved_documents"] == (
        rag_dependencies["documents"]
    )


# =========================================================
# 6. Multi-turn State Reset & Memory
# =========================================================

@pytest.mark.integration
def test_multi_turn_state_reset(
    chatbot_module,
    config,
    rag_dependencies
):

    # First turn: document-based question.
    first_result = chatbot_module.chatbot.invoke(
        {
            "messages": [
                HumanMessage(
                    content="According to the PDF, what is RAG?"
                )
            ]
        },
        config=config
    )

    assert first_result["rag_used"] is True
    assert first_result["verification_status"] == "accepted"

    # Second turn: independent general question.
    chatbot_module.llm_with_tools.invoke.return_value = (
        AIMessage(content="Hello again!")
    )

    second_result = chatbot_module.chatbot.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Hello! How are you?"
                )
            ]
        },
        config=config
    )

    assert second_result["rag_used"] is False
    assert second_result["retrieved_documents"] == []
    assert second_result["grade_history"] == []
    assert second_result["correction_attempts"] == 0

    assert second_result["verification_status"] == (
        "not_applicable"
    )

    assert second_result["messages"][-1].content == (
        "Hello again!"
    )

    saved_state = chatbot_module.chatbot.get_state(
        config
    )

    saved_messages = saved_state.values["messages"]

    user_messages = [
        message.content
        for message in saved_messages
        if isinstance(message, HumanMessage)
    ]

    assert user_messages == [
        "According to the PDF, what is RAG?",
        "Hello! How are you?"
    ]

    previous_rag_answers = [

        message
        for message in saved_messages

        if isinstance(message, AIMessage)

        and message.response_metadata.get(
            "answer_details", {}
        ).get("rag_used")
    ]

    assert len(previous_rag_answers) == 1

    assert (
        previous_rag_answers[0]
        .response_metadata["answer_details"]
        ["retrieved_documents"]
    ) == rag_dependencies["documents"]