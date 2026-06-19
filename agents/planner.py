from llm.router import generate


def planner_agent(query: str) -> list[str]:
    """
    Break user query into structured research sub-tasks
    """

    system_prompt = """
        You are a research planner.

        Your job is to break a user query into clear, actionable research sub-tasks.

        Rules:
        - Return ONLY a Python list of strings
        - Keep tasks concise and specific
        - Cover different aspects of the query
        - No explanation, only list

        Example:
        [
        "Overview of topic",
        "Key components",
        "Recent trends"
        ]
    """

    user_prompt = f"Query: {query}"

    response = generate([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])

    try:
        tasks = eval(response)  # simple parsing (we’ll improve later)
        return tasks if isinstance(tasks, list) else [query]
    except:
        return [query]