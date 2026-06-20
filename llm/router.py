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

    # Default → local OpenAI-compatible server (llama-server)
    return "openai/local-model"


def generate(messages: list[dict]) -> str:
    model = get_model()

    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": 0.3,
    }

    # If it's a local OpenAI-compatible server and we don't have keys, configure it
    if model.startswith("openai/"):
        api_base = os.getenv("OPENAI_API_BASE") or "http://127.0.0.1:11434/v1"
        kwargs["api_base"] = api_base
        if not os.getenv("OPENAI_API_KEY"):
            kwargs["api_key"] = "dummy"

    response = completion(**kwargs)

    return response["choices"][0]["message"]["content"]