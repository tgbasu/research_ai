from llm.router import generate


def analyst_agent(search_results: list[dict]) -> str:
    """
    Analyze search results and extract meaningful insights
    """

    # Combine all results into one context
    combined_text = ""

    for r in search_results:
        combined_text += f"\nTask: {r['task']}\nContent: {r['content']}\n"

    system_prompt = """
        You are a research analyst.

        Your job is to:
        - Analyze provided research data
        - Extract key insights
        - Identify patterns and trends
        - Summarize important findings

        Output should be:
        - Clear
        - Structured
        - Insightful (not just repeating content)
    """

    user_prompt = f"""
        Analyze the following research data:

        {combined_text}
    """

    response = generate([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])

    return response