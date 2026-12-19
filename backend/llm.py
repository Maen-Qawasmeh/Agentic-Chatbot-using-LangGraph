import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()


# =========================================================
# LLM Provider Configuration
# =========================================================

LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER", "ollama"
).strip().lower()

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL", "qwen3:4b-instruct"
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://localhost:11434"
)

OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL", "gpt-6-luna"
)

OPENAI_REASONING_EFFORT = os.getenv(
    "OPENAI_REASONING_EFFORT", "none"
)

TEMPERATURE = float(
    os.getenv("TEMPERATURE", "0.3")
)


# =========================================================
# LLM Provider Factory
# =========================================================

def get_llm(
    temperature=None,
    max_tokens=None,
    num_ctx=8192
):

    if temperature is None:
        temperature = TEMPERATURE

    # Local LLM
    if LLM_PROVIDER == "ollama":

        kwargs = {
            "model": OLLAMA_MODEL,
            "base_url": OLLAMA_BASE_URL,
            "temperature": temperature,
            "num_ctx": num_ctx
        }

        if max_tokens is not None:
            kwargs["num_predict"] = max_tokens

        return ChatOllama(**kwargs)

    # Cloud LLM
    elif LLM_PROVIDER == "openai":

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing."
            )

        kwargs = {
            "model": OPENAI_MODEL,
            "api_key": api_key,
            "reasoning_effort": OPENAI_REASONING_EFFORT,
            "use_responses_api": False,
            "timeout": 60,
            "max_retries": 2
        }

        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        return ChatOpenAI(**kwargs)

    else:

        raise ValueError(
            f"Unsupported LLM provider: {LLM_PROVIDER}"
        )


# =========================================================
# Active Model Information
# =========================================================

def get_model_info():

    return {
        "provider": LLM_PROVIDER,
        "model": (
            OPENAI_MODEL
            if LLM_PROVIDER == "openai"
            else OLLAMA_MODEL
        )
    }