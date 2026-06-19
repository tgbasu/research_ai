import time
import requests


SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "title,abstract,year,authors"


class SemanticScholarTool:
    """
    Rate limit without API key: ~1 req/sec.
    The 1s pre-sleep keeps sequential task runs within that limit.
    """

    def run(self, query: str, limit: int = 3) -> list[dict] | None:
        """Returns papers on success, None on rate limit (so caller can fall back)."""
        time.sleep(1)
        try:
            response = requests.get(
                SEARCH_URL,
                params={"query": query, "limit": limit, "fields": FIELDS},
                timeout=10,
            )

            if response.status_code == 429:
                return None

            response.raise_for_status()
            data = response.json()

            papers = []
            for paper in data.get("data", []):
                authors = [a["name"] for a in paper.get("authors", [])]
                papers.append({
                    "title": paper.get("title", ""),
                    "summary": paper.get("abstract") or "No abstract available.",
                    "year": paper.get("year"),
                    "authors": authors,
                })

            return papers or [{"title": "No results", "summary": "No papers found.", "year": None, "authors": []}]

        except Exception as e:
            return [{"title": "Error", "summary": f"Semantic Scholar failed: {str(e)}", "year": None, "authors": []}]
