# ResearchOS

A multi-agent AI research platform built from first principles in Python — no LangGraph, no CrewAI, no AutoGen. Every component is implemented manually to learn AI engineering at the foundations level.

---

## What It Does

ResearchOS accepts a natural language question and routes it through the most appropriate pipeline:

- **Simple questions** → quick web search, instant answer
- **PDF questions** → semantic search over uploaded documents
- **Complex research** → multi-agent pipeline producing a structured, cited report
- **Follow-up questions** → answered from research memory without re-running the pipeline

---

## Architecture

```
User Query
    ↓
┌─────────────────────────────────────────────────────────┐
│                       Router                            │
│  (2-stage: PDF vector peek → LLM classify)              │
└───┬─────────┬──────────┬──────────────┬─────────────────┘
    │         │          │              │
  PDF_QA  WEB_SEARCH  MEMORY_LOOKUP   CHAT
                                       
  RESEARCH
    │
    ├── Vector DB check (ChromaDB)
    │       │
    │   HIGH confidence ──→ Writer → Sources → Done
    │       │
    │   LOW confidence / not in memory
    │       │
    │       ├── Planner  (breaks query into sub-tasks)
    │       ├── Searcher (parallel DuckDuckGo per task)
    │       ├── Analyst  (synthesises all findings)
    │       ├── Writer   (structured markdown report)
    │       ├── Grounding (per-URL citations [1][2][3])
    │       ├── Critic   (scores 0–10, revision loop)
    │       └── Vector DB (save approved report)
    │
    └── Done
```

---

## Routes

| Route | Trigger | Path |
|---|---|---|
| `PDF_QA` | Question answerable from uploaded PDF | Vector search → LLM answer. Re-routes if not found. |
| `WEB_SEARCH` | Single-fact lookup (price, name, date) | DuckDuckGo → LLM answer + clickable source URLs |
| `RESEARCH` | Anything needing depth, analysis, structure | Full multi-agent pipeline (see below) |
| `MEMORY_LOOKUP` | Follow-up on previously researched topic | ChromaDB search → LLM answer |
| `CHAT` | Conversational, no retrieval needed | LLM with conversation context |

---

## Research Pipeline (Full)

For complex queries not found in memory:

1. **Planner** — breaks the query into focused sub-tasks (e.g. "Overview", "Current trends", "Future outlook")
2. **Searcher** — runs all sub-tasks **in parallel**, each querying DuckDuckGo (5 results) and synthesising with LLM
3. **Analyst** — synthesises all task summaries into structured findings
4. **Writer** — produces a professional markdown report with ATX headings
5. **Grounding** — strips any duplicate References section, matches sentences to sources, adds sequential `[1]` `[2]` `[3]` inline citations
6. **Critic** — scores on clarity, depth, accuracy, structure, insight (0–10). If overall < 7.5 → feedback fed back to Writer (max 2 revisions)
7. **Save to Memory** — approved report stored in ChromaDB for future HIGH-confidence recall

---

## Memory Architecture

### Research Memory (ChromaDB — `research_memory`)
Stores completed research reports with embeddings.

On the next similar query:
- **Distance < 0.8 AND age < 30 days** → HIGH confidence → Writer formats the stored answer directly (no pipeline)
- Otherwise → full pipeline runs and result is saved

### PDF Memory (ChromaDB — `pdf_memory`)
Chunks from uploaded PDFs, stored with embeddings.

- Distance threshold `1.5` (higher than research memory — product/table data needs a looser threshold)
- Deduplication via Python-side basename check (ChromaDB `$contains` not supported)

### Conversation Memory (in-process)
Last 5 messages kept in memory for follow-up context. Only the first 300 characters of each assistant response are stored to prevent context bloat.

---

## Project Structure

```
research_ai/
├── app.py                  # FastAPI backend — all routes and SSE streaming
├── main.py                 # Entry point
├── ui/
│   └── index.html          # Full custom frontend (no framework)
├── agents/
│   ├── router.py           # 2-stage query classifier
│   ├── planner.py          # Breaks query into sub-tasks
│   ├── searcher.py         # Parallel DuckDuckGo search + LLM synthesis
│   ├── analyst.py          # Synthesises search results
│   ├── writer.py           # Generates structured report
│   ├── critic.py           # Scores and approves report
│   └── retriever.py        # Searches research + PDF memory
├── tools/
│   ├── duckduckgo_tool.py  # Web search (run → text, search → structured + URLs)
│   ├── arxiv_tool.py       # Academic paper search (optional)
│   └── pdf_tool.py         # PDF ingestion: extract → chunk → embed → store
├── utils/
│   ├── vector_memory.py    # ChromaDB wrapper (research + PDF collections)
│   ├── grounding.py        # Citation matching + Sources section builder
│   ├── confidence.py       # HIGH/LOW confidence check (distance + age)
│   ├── memory.py           # Conversation memory (short-term)
│   └── text_chunker.py     # PDF text chunking
├── llm/
│   └── router.py           # LLM provider abstraction via LiteLLM
├── db/
│   └── conversations.json  # Persisted conversation history
└── pyproject.toml
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI + Server-Sent Events (SSE) |
| Frontend | Custom HTML/JS/CSS — no framework |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | ChromaDB (persistent, `./db/`) |
| Web Search | DuckDuckGo (`ddgs`) |
| LLM | LiteLLM — model-agnostic (Groq, OpenAI, Gemini, Ollama) |
| Markdown | `marked.js` (CDN) |

---

## LLM Configuration

Set one of the following environment variables in `.env`:

```env
# Use a specific model (overrides everything)
MODEL=groq/llama3-70b-8192

# Or set an API key — model is auto-selected
GROQ_API_KEY=your_key       # → groq/llama3-70b-8192
OPENAI_API_KEY=your_key     # → openai/gpt-4o-mini
GEMINI_API_KEY=your_key     # → gemini/gemini-pro
# No key set               # → ollama/llama3.2 (local)
```

---

## Setup

```bash
# Install dependencies
uv sync

# Add your LLM key to .env
echo "GROQ_API_KEY=your_key" > .env

# Run
uv run python app.py
# Open → http://localhost:8000
```

---

## UI Features

- Sidebar with conversation history grouped by Today / Previous 7 Days / Older
- Route badge on each response: `📄 PDF QA` · `🌐 Web Search` · `🔬 Research` · `🧠 Memory Lookup` · `💬 Chat`
- Live status bar showing per-task progress during research
- PDF upload with deduplication (same file never indexed twice)
- Copy / like / dislike on each message
- Clickable source links opening in new tab
- Source types distinguished: 🌐 Web · 📑 ArXiv · 📄 PDF · 🧠 Memory

---

## Design Principles

- **No frameworks** — LangGraph, CrewAI, AutoGen, Haystack are explicitly excluded. Every agent, memory system, and pipeline step is hand-written.
- **Single shared VectorMemory instance** — prevents ChromaDB SQLite locking across concurrent requests.
- **Separation of responsibilities** — Planner plans, Searcher searches, Analyst analyses, Writer writes, Critic critiques. These are never collapsed.
- **Sequential citations** — `[1]`, `[2]`, `[3]` assigned in first-appearance order, not by source index.
- **Test before integrate** — new tools and agents are tested standalone before wiring into the pipeline.
