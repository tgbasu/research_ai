import os
from litellm import completion


def get_model() -> str:
    """
    Decide which model to use dynamically
    """

    # Priority: Env model
    model = os.getenv("MODEL")
    if model:
        return model

    # Auto fallback based on available keys
    if os.getenv("GROQ_API_KEY"):
        return "groq/llama3-70b-8192"

    if os.getenv("OPENAI_API_KEY"):
        return "openai/gpt-4o-mini"

    if os.getenv("GEMINI_API_KEY"):
        return "gemini/gemini-pro"

    # Default → local
    return "ollama/llama3.2"


def generate(messages: list[dict]) -> str:
    model = get_model()

    response = completion(
        model=model,
        messages=messages,
        temperature=0.3,
    )

    return response["choices"][0]["message"]["content"]