import pytest

import backend.llm as llm_module


# ========================= Ollama Provider =========================

@pytest.mark.unit
def test_ollama_provider(monkeypatch, mocker):

    monkeypatch.setattr(llm_module, "LLM_PROVIDER", "ollama")

    monkeypatch.setattr(
        llm_module,
        "OLLAMA_MODEL",
        "qwen3:4b-instruct"
    )

    monkeypatch.setattr(
        llm_module,
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    )

    mock_ollama = mocker.patch.object(
        llm_module,
        "ChatOllama"
    )

    result = llm_module.get_llm(
        temperature=0.3,
        max_tokens=100,
        num_ctx=4096
    )

    mock_ollama.assert_called_once_with(
        model="qwen3:4b-instruct",
        base_url="http://localhost:11434",
        temperature=0.3,
        num_ctx=4096,
        num_predict=100
    )

    assert result is mock_ollama.return_value


# ========================= OpenAI Provider =========================

@pytest.mark.unit
def test_openai_provider(monkeypatch, mocker):

    monkeypatch.setattr(
        llm_module,
        "LLM_PROVIDER",
        "openai"
    )

    monkeypatch.setattr(
        llm_module,
        "OPENAI_MODEL",
        "test-model"
    )

    monkeypatch.setattr(
        llm_module,
        "OPENAI_REASONING_EFFORT",
        "none"
    )

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "test-api-key"
    )

    mock_openai = mocker.patch.object(
        llm_module,
        "ChatOpenAI"
    )

    result = llm_module.get_llm(
        max_tokens=100
    )

    mock_openai.assert_called_once_with(
        model="test-model",
        api_key="test-api-key",
        reasoning_effort="none",
        use_responses_api=False,
        timeout=60,
        max_retries=2,
        max_tokens=100
    )

    assert result is mock_openai.return_value


# ========================= Missing API Key =========================

@pytest.mark.unit
def test_openai_missing_api_key(monkeypatch, mocker):

    monkeypatch.setattr(
        llm_module,
        "LLM_PROVIDER",
        "openai"
    )

    monkeypatch.delenv(
        "OPENAI_API_KEY",
        raising=False
    )

    mock_openai = mocker.patch.object(
        llm_module,
        "ChatOpenAI"
    )

    with pytest.raises(
        ValueError,
        match="OPENAI_API_KEY is missing"
    ):
        llm_module.get_llm()

    mock_openai.assert_not_called()


# ========================= Unsupported Provider =========================

@pytest.mark.unit
def test_unsupported_provider(monkeypatch):

    monkeypatch.setattr(
        llm_module,
        "LLM_PROVIDER",
        "unsupported"
    )

    with pytest.raises(
        ValueError,
        match="Unsupported LLM provider"
    ):
        llm_module.get_llm()


# ========================= Model Information =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "provider, expected_model",
    [
        ("ollama", "qwen3:4b-instruct"),
        ("openai", "test-model")
    ]
)
def test_get_model_info(
    monkeypatch,
    provider,
    expected_model
):

    monkeypatch.setattr(
        llm_module,
        "LLM_PROVIDER",
        provider
    )

    monkeypatch.setattr(
        llm_module,
        "OLLAMA_MODEL",
        "qwen3:4b-instruct"
    )

    monkeypatch.setattr(
        llm_module,
        "OPENAI_MODEL",
        "test-model"
    )

    result = llm_module.get_model_info()

    assert result["provider"] == provider
    assert result["model"] == expected_model