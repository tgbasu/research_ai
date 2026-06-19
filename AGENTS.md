# AGENTS.md

## Project Overview

ResearchOS is a custom-built multi-agent AI research system implemented in Python from first principles.

No frameworks (LangGraph, CrewAI, AutoGen, Haystack, LlamaIndex) are used. Every component — planning, retrieval, memory, grounding, criticism — is implemented manually.

---

## Request Router

Every query is classified into one of five routes before any work begins:

```
Query
  ↓
Router (two-stage: PDF vector peek → LLM classify)
  ↓
┌─────────────┬──────────────┬──────────────┬──────────────┬──────────┐
│  PDF_QA     │  WEB_SEARCH  │  RESEARCH    │MEMORY_LOOKUP │  CHAT    │
└─────────────┴──────────────┴──────────────┴──────────────┴──────────┘
```

| Route | When | Path |
|---|---|---|
| `PDF_QA` | Answer is in an uploaded PDF | Vector search → LLM answer. Escalates to WEB_SEARCH if not found. |
| `WEB_SEARCH` | Needs live/external data (prices, news, comparisons) | DuckDuckGo → LLM answer + source URLs |
| `RESEARCH` | Complex topic needing deep multi-source research | See Research Pipeline below |
| `MEMORY_LOOKUP` | Follow-up on a previously researched topic | Vector search → LLM answer |
| `CHAT` | Conversational, no retrieval needed | LLM answer from conversation context |

---

## Research Pipeline

The RESEARCH route has two paths. **No compromise on the full pipeline when the answer is not in memory.**

```
RESEARCH query
      ↓
Vector DB check (ChromaDB research_memory)
      ↓
 ┌────────────────────────────────────┐
 │ HIGH confidence (distance < 0.8,   │     LOW confidence / not in memory
 │ age < 30 days)                     │              ↓
 │          ↓                         │    ┌─────────────────────────┐
 │   Writer (format nicely)           │    │  Planner                │
 │          ↓                         │    │  ↓ Searcher             │
 │   Sources: 🧠 Memory               │    │  ↓ Analyst              │
 │          ↓                         │    │  ↓ Writer               │
 │        done                        │    │  ↓ Grounding            │
 └────────────────────────────────────┘    │  ↓ Critic (revision loop│
                                           │  ↓ Save to Vector DB    │
                                           └─────────────────────────┘
```

### HIGH confidence path (answer in Vector DB)
- Fetch top-3 matching documents from `research_memory`
- Pass to Writer agent to format into a clean report
- Append memory source references (topic, saved date)
- **No planner, no searcher, no analyst, no critic**

### LOW confidence path (full pipeline, no compromise)
1. **Retriever** — pulls context from research memory + conversation history
2. **Planner** — breaks query into research sub-tasks
3. **Searcher** — for each task: DuckDuckGo (web) + ArXiv (academic papers)
4. **Analyst** — synthesises search results into structured findings
5. **Writer** — generates a structured report with ATX headings
6. **Grounding** — matches sentences to sources, adds inline citations + URL sources
7. **Critic** — scores the report (clarity, depth, accuracy, structure, insight)
8. **Revision loop** — if score < 7.5, critic feedback is fed back to Writer (max 2 revisions)
9. **Save to Vector DB** — approved report stored in `research_memory` for future HIGH confidence hits

---

## Agents

### Planner (`agents/planner.py`)
Breaks the user query into focused research sub-tasks. Output: `list[str]`

### Searcher (`agents/searcher.py`)
For each task:
- DuckDuckGo web search (returns text + structured URLs)
- ArXiv academic papers (returns title, summary, URL)
- LLM synthesis of both into a concise summary

Output per task:
```python
{
  "task": str,
  "sources": {
    "web": str,           # plain text for LLM
    "web_urls": list,     # [{title, body, url}] for citations
    "academic": list,     # [{title, summary, url, published}]
    "academic_source": "arxiv",
  },
  "content": str          # LLM-generated summary
}
```

### Analyst (`agents/analyst.py`)
Synthesises all searcher outputs into structured findings. Output: `str`

### Writer (`agents/writer.py`)
Converts analysis into a professional report.
- ATX headings only (`#`, `##`, `###`)
- No `===` or `---` underlines
- Used in both the HIGH confidence path (memory formatting) and the full pipeline

### Grounding (`utils/grounding.py`)
- Strips any References section the writer may have appended
- Matches report sentences to source documents (word overlap > 30%)
- Adds inline `[n]` citations
- Builds a single clean Sources section:
  - 🌐 Web sources with clickable URLs
  - 📑 ArXiv papers with links and publish date
  - 📄 PDF sources with filename
  - 🧠 Memory sources with original topic and save date

### Critic (`agents/critic.py`)
Scores the report on: clarity, depth, accuracy, structure, insight (0–10 each).
Returns JSON with `overall`, `approved` (≥ 7.5), and `feedback`.
Falls back to default scores if JSON parsing fails.

### Router (`agents/router.py`)
Two-stage classification:
1. Vector search the PDF collection to get a relevant excerpt
2. LLM classifies the query with that excerpt as context

---

## Memory Architecture

### Conversation Memory (`utils/memory.py`)
Short-term. Holds the current session's message history for follow-up context.

### Research Memory — `research_memory` (ChromaDB)
Long-term. Stores completed research.

Stored per entry:
- `query` + `analysis` + `report` (combined document for embedding)
- `timestamp`, `approved`, `score` (metadata)

Searched with L2 distance. Confidence threshold: `0.8`. Max age: `30 days`.

### PDF Memory — `pdf_memory` (ChromaDB)
Stores uploaded PDF content as text chunks with embeddings.

Deduplication: Python-side basename comparison (ChromaDB `$contains` not supported).
Distance threshold for retrieval: `1.5` (table/catalog data has higher distances).

---

## Tools

| Tool | File | Purpose |
|---|---|---|
| DuckDuckGoTool | `tools/duckduckgo_tool.py` | Web search. `run()` → plain text. `search()` → structured with URLs. |
| ArxivTool | `tools/arxiv_tool.py` | Academic paper search with title, summary, URL, published date. |
| PDFTool | `tools/pdf_tool.py` | PDF ingestion: extract → chunk → embed → store in pdf_memory. |

Removed: Wikipedia (unreliable), Semantic Scholar (rate-limited, no free tier).

---

## Tech Stack

| Component | Technology |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | ChromaDB (persistent, `./db`) |
| API | FastAPI + Server-Sent Events (streaming) |
| Frontend | Custom HTML/JS (`ui/index.html`) — no framework |
| LLM | Configured in `llm/router.py` |

---

## Coding Rules

- Do NOT replace this architecture with LangGraph, CrewAI, AutoGen, or any framework unless explicitly requested.
- Each agent has one responsibility. Do not collapse them.
- One shared `VectorMemory` instance across the app (ChromaDB SQLite locking).
- Test components independently before integrating into the pipeline.
