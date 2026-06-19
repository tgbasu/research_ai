from ddgs import DDGS


class DuckDuckGoTool:

    def run(self, query: str, max_results: int = 5) -> str:
        """Plain text output for LLM consumption."""
        results = self.search(query, max_results)
        if isinstance(results, str):
            return results
        return "\n\n".join(f"[{r['title']}]\n{r['body']}" for r in results)

    def search(self, query: str, max_results: int = 5) -> list[dict] | str:
        """Structured results with title, body, url."""
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
            if not results:
                return "No results found."
            return [
                {"title": r.get("title", ""), "body": r.get("body", ""), "url": r.get("href", "")}
                for r in results
            ]
        except Exception as e:
            return f"DuckDuckGo search failed: {str(e)}"
