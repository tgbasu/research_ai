import arxiv # type: ignore[import]


class ArxivTool:

    def run(self, query: str, limit: int = 3) -> list[dict]:
        try:
            client = arxiv.Client(num_retries=2, delay_seconds=1)
            search = arxiv.Search(
                query=query,
                max_results=limit,
                sort_by=arxiv.SortCriterion.Relevance,
                sort_order=arxiv.SortOrder.Descending,
            )

            papers = []
            for paper in client.results(search):
                papers.append({
                    "title": paper.title,
                    "summary": paper.summary,
                    "published": str(paper.published),
                    "url": paper.entry_id,
                })

            return papers if papers else [{"title": "No results", "summary": "No papers found.", "published": ""}]

        except Exception as e:
            return [{"title": "Error", "summary": f"ArXiv search failed: {str(e)}", "published": ""}]
