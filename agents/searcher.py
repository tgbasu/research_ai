from llm.router import generate
from tools.duckduckgo_tool import DuckDuckGoTool

_ddg = DuckDuckGoTool()


def search_task(task: str) -> dict:
    """Search a single task via DuckDuckGo and synthesise with LLM."""
    web_structured = _ddg.search(task, max_results=5)
    web_text = "No results found." if isinstance(web_structured, str) else \
        "\n\n".join(f"[{r['title']}]\n{r['body']}" for r in web_structured)
    web_urls = [] if isinstance(web_structured, str) else web_structured

    system_prompt = (
        "You are a research assistant. Read the provided web search results, "
        "extract important information, and write a concise summary. "
        "Do NOT invent facts. Use only the supplied source content."
    )
    user_prompt = f"Task: {task}\n\nWeb search results:\n{web_text}\n\nWrite a concise research summary."

    response = generate([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])

    return {
        "task": task,
        "sources": {
            "web": web_text,
            "web_urls": web_urls,
            "academic": [],
        },
        "content": response,
    }


def searcher_agent(tasks: list[str]) -> list[dict]:
    return [search_task(t) for t in tasks]
