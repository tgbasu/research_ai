from llm.router import generate
from tools.duckduckgo_tool import DuckDuckGoTool
from tools.arxiv_tool import ArxivTool

_ddg = DuckDuckGoTool()
_arxiv = ArxivTool()


def search_task(task: str) -> dict:
    """Search a single task via DuckDuckGo and ArXiv, then synthesise with LLM."""
    # Web search - limit to 3 results
    web_structured = _ddg.search(task, max_results=3)
    web_urls = []
    web_text_parts = []
    if isinstance(web_structured, list) and web_structured:
        web_urls = web_structured
        for r in web_structured:
            title = r.get("title", "Web Result")
            body = r.get("body", "")[:600]  # Limit to 600 chars
            web_text_parts.append(f"[{title}]\n{body}")
    web_text = "\n\n".join(web_text_parts) if web_text_parts else "No results found."

    # Academic search (ArXiv) - limit to 2 papers
    academic_results = _arxiv.run(task, limit=2)
    academic_papers = []
    academic_text_parts = []
    if isinstance(academic_results, list) and academic_results:
        # Filter out default placeholder error/no-results dicts
        valid_papers = [p for p in academic_results if p.get("title") not in ("No results", "Error")]
        if valid_papers:
            academic_papers = valid_papers[:2]
            for p in academic_papers:
                title = p.get("title", "Paper")
                summary = p.get("summary", "")[:800]  # Limit summary to 800 chars
                url = p.get("url", "")
                academic_text_parts.append(f"Title: {title}\nSummary: {summary}\nURL: {url}")
    academic_text = "\n\n".join(academic_text_parts) if academic_text_parts else "No papers found."

    system_prompt = (
        "You are a research assistant. Read the provided web search and academic paper results, "
        "extract important information, and write a concise summary. "
        "Do NOT invent facts. Use only the supplied source content."
    )
    user_prompt = (
        f"Task: {task}\n\n"
        f"Web search results:\n{web_text}\n\n"
        f"Academic papers:\n{academic_text}\n\n"
        "Write a concise research summary."
    )

    response = generate([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])

    return {
        "task": task,
        "sources": {
            "web": web_text,
            "web_urls": web_urls,
            "academic": academic_papers,
            "academic_source": "arxiv",
        },
        "content": response,
    }


def searcher_agent(tasks: list[str]) -> list[dict]:
    return [search_task(t) for t in tasks]
