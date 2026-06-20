import json
import uuid
import asyncio
from datetime import datetime, timezone
from pathlib import Path

import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from agents.router import classify_query
from agents.planner import planner_agent
from agents.searcher import search_task
from agents.analyst import analyst_agent
from agents.writer import writer_agent
from agents.critic import critic_agent
from utils.vector_memory import VectorMemory
from utils.grounding import ground_report
from utils.memory import ConversationMemory
from utils.confidence import confidence_check
from tools.pdf_tool import PDFTool
from tools.duckduckgo_tool import DuckDuckGoTool
from llm.router import generate

app = FastAPI()

# Single shared instances
vector_memory = VectorMemory()
conversation_memory = ConversationMemory()
pdf_tool = PDFTool(vector_memory=vector_memory)
ddg = DuckDuckGoTool()

CONVERSATIONS_FILE = Path("db/conversations.json")


def load_conversations() -> list:
    if CONVERSATIONS_FILE.exists():
        try:
            return json.loads(CONVERSATIONS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_conversations(convs: list) -> None:
    CONVERSATIONS_FILE.parent.mkdir(exist_ok=True)
    CONVERSATIONS_FILE.write_text(json.dumps(convs, indent=2), encoding="utf-8")


def _persist(convs, conv_id, query, report, now):
    existing = next((c for c in convs if c["id"] == conv_id), None)
    if existing:
        existing["messages"].extend([
            {"role": "user", "content": query, "timestamp": now},
            {"role": "assistant", "content": report, "timestamp": now},
        ])
    else:
        convs.insert(0, {
            "id": conv_id,
            "title": query[:60],
            "created_at": now,
            "messages": [
                {"role": "user", "content": query, "timestamp": now},
                {"role": "assistant", "content": report, "timestamp": now},
            ],
        })
    save_conversations(convs)


def _finish(conv_id, query, report, route, approved=True, scores=None, overall=None, grounding=100):
    """Save to memory and persist conversation."""
    conversation_memory.add("user", query)
    # Store only a short summary — full reports pollute future planner/context prompts
    conversation_memory.add("assistant", report[:300] + "…" if len(report) > 300 else report)
    convs = load_conversations()
    _persist(convs, conv_id, query, report, datetime.now(timezone.utc).isoformat())
    return {
        "report": report,
        "conversation_id": conv_id,
        "route": route,
        "scores": scores or {},
        "overall": overall,
        "approved": approved,
        "grounding_score": grounding,
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(Path("ui/index.html").read_text(encoding="utf-8"))


@app.get("/api/conversations")
def get_conversations():
    return load_conversations()


@app.delete("/api/conversations")
def delete_conversations():
    save_conversations([])
    return {"ok": True}


@app.post("/api/pdf")
async def upload_pdf(file: UploadFile = File(...)):
    content = await file.read()
    tmp_dir = Path("tmp")
    tmp_dir.mkdir(exist_ok=True)
    tmp = tmp_dir / file.filename
    tmp.write_bytes(content)
    result = pdf_tool.ingest(str(tmp))
    return {
        "filename": file.filename,
        "chunks": result["chunks"],
        "skipped": result.get("skipped", False),
    }


class ResearchRequest(BaseModel):
    query: str
    conversation_id: str | None = None


@app.post("/api/research")
async def research(req: ResearchRequest):
    async def stream():
        def sse(name: str, data: dict) -> str:
            return f"event: {name}\ndata: {json.dumps(data)}\n\n"

        loop = asyncio.get_event_loop()

        try:
            query = req.query
            conv_id = req.conversation_id or str(uuid.uuid4())

            # ── Route classification ──────────────────────────────────────
            yield sse("status", {"message": "Classifying query..."})
            has_pdf = await loop.run_in_executor(
                None, lambda: vector_memory.pdf_collection.count() > 0
            )
            has_research = await loop.run_in_executor(
                None, lambda: vector_memory.count() > 0
            )
            route = await loop.run_in_executor(
                None, lambda: classify_query(query, has_pdf, has_research, vector_memory)
            )
            yield sse("route", {"route": route})
            print(f"[router] {route!r} <- {query!r}")

            # ── PDF_QA ────────────────────────────────────────────────────
            if route == "PDF_QA":
                yield sse("status", {"message": "Searching PDF documents..."})
                pdf_chunks = await loop.run_in_executor(
                    None, lambda: vector_memory.search_pdf_with_meta(query, k=5, threshold=1.5)
                )

                if not pdf_chunks:
                    # Not in PDF — re-classify without PDF context and fall through
                    yield sse("status", {"message": "Not found in PDF — re-routing..."})
                    route = await loop.run_in_executor(
                        None, lambda: classify_query(query, False, has_research, vector_memory)
                    )
                    yield sse("route", {"route": route})
                    print(f"[router] PDF miss -> re-routed to {route!r}")
                    # Do NOT return — fall through to the correct route handler below
                else:
                    context = "\n\n".join(c["content"] for c in pdf_chunks)
                    pdf_name = Path(pdf_chunks[0]["pdf_name"]).name
                    yield sse("status", {"message": f"Answering from {pdf_name}..."})
                    report = await loop.run_in_executor(None, lambda: generate([
                        {"role": "system", "content": (
                            "You are a document assistant. Answer the user's question "
                            "using ONLY the provided document content. Be concise and direct. "
                            "If the answer is not in the content, say so clearly."
                        )},
                        {"role": "user", "content": f"Document content:\n{context}\n\nQuestion: {query}"},
                    ]))

                yield sse("done", _finish(conv_id, query, report, route))
                return

            # ── WEB_SEARCH ────────────────────────────────────────────────
            if route == "WEB_SEARCH":
                yield sse("status", {"message": "Searching the web..."})
                web_structured = await loop.run_in_executor(None, lambda: ddg.search(query, max_results=5))
                web_text = ddg.run(query) if isinstance(web_structured, str) else \
                    "\n\n".join(f"[{r['title']}]\n{r['body']}" for r in web_structured)

                yield sse("status", {"message": "Composing answer..."})
                report = await loop.run_in_executor(None, lambda: generate([
                    {"role": "system", "content": (
                        "You are a research assistant. Answer the user's question "
                        "using the provided web search results. Be concise and accurate."
                    )},
                    {"role": "user", "content": f"Web search results:\n{web_text}\n\nQuestion: {query}"},
                ]))

                # Append source URLs
                if isinstance(web_structured, list) and web_structured:
                    sources_md = "\n\n---\n\n## Sources\n"
                    for r in web_structured:
                        title = r.get("title", "").strip()
                        url = r.get("url", "").strip()
                        if url:
                            sources_md += f"\n- [{title}]({url})" if title else f"\n- {url}"
                    report = report + sources_md

                yield sse("done", _finish(conv_id, query, report, route))
                return

            # ── MEMORY_LOOKUP ─────────────────────────────────────────────
            if route == "MEMORY_LOOKUP":
                yield sse("status", {"message": "Searching research memory..."})
                docs = await loop.run_in_executor(None, lambda: vector_memory.search(query, k=2))

                if not docs:
                    report = "No previous research found on this topic. Ask me to research it."
                else:
                    # Truncate each document to 4000 characters to avoid local LLM context limits
                    truncated_docs = [d[:4000] + "\n[Content Truncated...]" if len(d) > 4000 else d for d in docs]
                    context = "\n\n".join(truncated_docs)
                    yield sse("status", {"message": "Composing answer from memory..."})
                    report = await loop.run_in_executor(None, lambda: generate([
                        {"role": "system", "content": (
                            "You are a research assistant. Answer using ONLY the stored research context."
                        )},
                        {"role": "user", "content": f"Stored research:\n{context}\n\nQuestion: {query}"},
                    ]))

                yield sse("done", _finish(conv_id, query, report, route))
                return

            # ── CHAT ──────────────────────────────────────────────────────
            if route == "CHAT":
                ctx = conversation_memory.enhance_query(query)
                report = await loop.run_in_executor(None, lambda: generate([
                    {"role": "system", "content": (
                        "You are a helpful AI research assistant. "
                        "Answer conversational questions naturally and briefly."
                    )},
                    {"role": "user", "content": ctx},
                ]))
                yield sse("done", _finish(conv_id, query, report, route))
                return

            # ── RESEARCH: Vector DB check → full pipeline if not found ───
            yield sse("status", {"message": "Checking research memory..."})
            memory_hits = await loop.run_in_executor(
                None, lambda: vector_memory.search_with_scores(query, k=3)
            )

            if memory_hits:
                best = memory_hits[0]
                confidence = confidence_check(best["distance"], best["timestamp"])
                print(f"[memory] {confidence} | distance={best['distance']:.3f} | age={best['timestamp'][:10]}")
                yield sse("confidence", {"level": confidence, "distance": round(best["distance"], 3)})

                if confidence == "HIGH":
                    # Answer exists in vector DB — skip pipeline, just write it nicely
                    yield sse("status", {"message": "Found in memory — formatting answer..."})
                    # Use top 2 hits and truncate to 4000 chars to avoid local LLM context limits
                    truncated_hits = [h["content"][:4000] + "\n[Content Truncated...]" if len(h["content"]) > 4000 else h["content"] for h in memory_hits[:2]]
                    memory_context = "\n\n".join(truncated_hits)
                    report = await loop.run_in_executor(
                        None, lambda: writer_agent(memory_context, query)
                    )

                    # Append memory source references
                    lines = ["\n\n---\n\n## Sources\n"]
                    for i, hit in enumerate(memory_hits[:2], 1):
                        raw_lines = [l.strip() for l in hit["content"].strip().splitlines() if l.strip()]
                        try:
                            q_idx = next(j for j, l in enumerate(raw_lines) if l.lower().startswith("query:"))
                            topic = raw_lines[q_idx + 1] if q_idx + 1 < len(raw_lines) else "Stored research"
                        except StopIteration:
                            topic = "Stored research"
                        ts = hit["timestamp"][:10] if hit["timestamp"] else "unknown date"
                        lines.append(f"**[{i}]** 🧠 Memory — *{topic[:80]}* *(saved {ts})*")
                    report = report + "\n".join(lines)

                    yield sse("done", _finish(conv_id, query, report, route))
                    return

            # Not in vector DB → full pipeline (no compromise)
            yield sse("status", {"message": "Planning research tasks..."})
            # Planner only needs the query — NOT the context blob
            tasks = await loop.run_in_executor(None, lambda: planner_agent(query))
            yield sse("tasks", {"tasks": tasks})

            # ── Search all tasks in parallel ───────────────────────────────
            total = len(tasks)
            grounding_sources = []

            yield sse("status", {"message": f"Searching {total} tasks in parallel..."})
            search_results = await asyncio.gather(
                *[loop.run_in_executor(None, lambda t=t: search_task(t)) for t in tasks]
            )
            search_results = list(search_results)

            for idx, result in enumerate(search_results, 1):
                short = result["task"][:60] + "…" if len(result["task"]) > 60 else result["task"]
                yield sse("status", {"message": f"Task {idx}/{total} done — {short}"})

                # Flatten into per-URL grounding sources as each task completes
                for web in result.get("sources", {}).get("web_urls", []):
                    if web.get("url"):
                        grounding_sources.append({
                            "task": web.get("title", result["task"]),
                            "content": web.get("body", ""),
                            "source_type": "web",
                            "url": web["url"],
                        })
                for paper in result.get("sources", {}).get("academic", []):
                    if isinstance(paper, dict) and paper.get("url"):
                        grounding_sources.append({
                            "task": paper.get("title", "ArXiv paper"),
                            "content": paper.get("summary", ""),
                            "source_type": "arxiv",
                            "url": paper["url"],
                            "published": paper.get("published", "")[:10],
                        })

            # PDF chunks
            pdf_chunks = await loop.run_in_executor(
                None, lambda: vector_memory.search_pdf_with_meta(query)
            )
            for chunk in pdf_chunks:
                grounding_sources.append({
                    "task": Path(chunk["pdf_name"]).name,
                    "content": chunk["content"],
                    "source_type": "pdf",
                })

            yield sse("status", {"message": f"Analysing {total} research findings..."})
            analysis = await loop.run_in_executor(None, lambda: analyst_agent(search_results))

            revision, max_revisions = 0, 2
            while True:
                yield sse("status", {"message": f"Writing report{'  (re-review ' + str(revision) + ')' if revision else ''}..."})
                report = await loop.run_in_executor(None, lambda: writer_agent(analysis, query))
                yield sse("status", {"message": f"Reviewing quality{'  (attempt ' + str(revision + 1) + ')' if revision else ''}..."})
                grounded = await loop.run_in_executor(None, lambda: ground_report(report, grounding_sources))
                report = grounded["report"]
                critique = await loop.run_in_executor(None, lambda: critic_agent(report))
                overall = critique["overall"]
                approved = overall >= 7.5

                if approved or revision >= max_revisions:
                    await loop.run_in_executor(None, lambda: vector_memory.add(
                        query=query,
                        report=report,
                        analysis=analysis,
                        approved=approved,
                        score=overall,
                        timestamp=VectorMemory.get_current_timestamp(),
                    ))
                    break

                analysis += f"\n\nCritic Feedback:\n{critique['feedback']}"
                revision += 1

            yield sse("done", _finish(
                conv_id, query, report, route,
                approved=approved,
                scores=critique["scores"],
                overall=overall,
                grounding=grounded["grounding_score"],
            ))

        except Exception as e:
            yield sse("error", {"message": str(e)})

    return StreamingResponse(stream(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
