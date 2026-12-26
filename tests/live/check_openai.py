from backend.llm import get_llm, get_model_info
from langchain_core.messages import HumanMessage


def test_openai():

    print("=" * 50)
    print("LLM Provider Connection Test")
    print("=" * 50)

    info = get_model_info()
    if info["provider"] != "openai":
        raise RuntimeError(
            "This live check requires LLM_PROVIDER=openai."
    )

    print(f"Provider: {info['provider']}")
    print(f"Model: {info['model']}")

    llm = get_llm(max_tokens=200)

    response = llm.invoke([
        HumanMessage(
            content=(
                "Introduce yourself in one short sentence."
            )
        )
    ])

    print("\nResponse:")
    print(response.content)

    print("\nToken Usage:")
    print(response.usage_metadata)

    print("\nConnection Successful!")


if __name__ == "__main__":
    test_openai()