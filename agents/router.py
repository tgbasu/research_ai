from llm.router import generate

ROUTES = ("PDF_QA", "WEB_SEARCH", "RESEARCH", "MEMORY_LOOKUP", "CHAT")


def classify_query(
    query: str,
    has_pdf_memory: bool,
    has_research_memory: bool,
    vector_memory=None,
) -> str:
    """
    Two-stage classifier:

    Stage 1 — if PDFs exist, do a quick vector search and pass the top
               chunk as context to the LLM so it can see what's actually
               in the document before deciding.

    Stage 2 — LLM picks one of:
      PDF_QA        : question is answerable from uploaded PDF content
      WEB_SEARCH    : needs a quick web lookup (single search, no full pipeline)
      RESEARCH      : complex topic needing deep multi-source research
      MEMORY_LOOKUP : about a topic already researched in a previous session
      CHAT          : simple conversational, no retrieval needed
    """

    # Stage 1: peek at PDF content if available
    pdf_context = ""
    if has_pdf_memory and vector_memory is not None:
        try:
            hits = vector_memory.search_pdf_with_meta(query, k=2, threshold=1.5)
            if hits:
                pdf_context = hits[0]["content"][:500]
        except Exception:
            pass

    # Build context block for the LLM
    context_parts = []
    if pdf_context:
        context_parts.append(
            f"PDF document is uploaded. Relevant excerpt from the PDF:\n\"\"\"\n{pdf_context}\n\"\"\""
        )
    elif has_pdf_memory:
        context_parts.append("PDF document is uploaded but no relevant excerpt found for this query.")

    if has_research_memory:
        context_parts.append("Previous research sessions exist in memory.")

    context_block = "\n\n".join(context_parts) if context_parts else "No documents or prior research available."

    system_prompt = """You are a query router for a research AI assistant.

Given the user query and any available context, classify into exactly ONE route:

PDF_QA
  - The query asks about specific data, facts, prices, tables, or counts
    that are visible in the PDF excerpt shown above.
  - Examples: "How many products from ApexCorp?", "Price of X?", "List all items under $1000"
  - Rule: if the PDF excerpt contains enough information to answer → PDF_QA
  - IMPORTANT: route to WEB_SEARCH instead if the question:
      * asks about the broader world ("worldwide", "globally", "in general")
      * asks to COMPARE against external entities, competitors, or the market
        (the PDF only has internal data, not market data)

WEB_SEARCH
  - ONLY for simple, single-fact lookups where the entire answer is one sentence.
  - Strict examples (NOTHING beyond this scope):
      "Current stock price of Apple"
      "Who is the CEO of Tesla?"
      "What year was Google founded?"
      "Latest iPhone model name"
      "Capital of France"
  - The answer must be: a price, a name, a date, a yes/no, or a single number.
  - If the answer would need more than one sentence → NOT WEB_SEARCH.

RESEARCH
  - Any question that is not a single-fact lookup.
  - This includes ALL of the following:
      * "future of", "growth of", "outlook for", "what will happen to"
      * "economic", "financial", "market", "industry" analysis questions
      * "how does", "why does", "explain", "describe", "what is [concept]"
      * "compare", "difference between", "pros and cons"
      * "trends", "impact", "analysis", "strategy", "overview"
      * Any question expecting a paragraph or longer answer
  - Examples:
      "What is the future economic growth of India?"  → RESEARCH
      "What is Generative AI?"                        → RESEARCH
      "How is AI different from Machine Learning?"    → RESEARCH
      "Future of Microsoft in AI"                     → RESEARCH
      "Analyze the impact of AI on healthcare"        → RESEARCH
  - DEFAULT: when in doubt, always choose RESEARCH.

MEMORY_LOOKUP
  - Query is a follow-up on a topic already researched in a previous session.
  - Examples: "What did you find about X?", "Summarize what we researched earlier"

CHAT
  - Simple conversational or meta question. No retrieval needed.
  - Examples: "Hello", "What can you do?", "Thanks"

Reply with ONLY the route name in uppercase. Nothing else."""

    user_prompt = f"""Context:
{context_block}

User query: {query}

Route:"""

    response = generate([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])

    route = response.strip().upper().split()[0] if response.strip() else "RESEARCH"
    # strip any punctuation the LLM might add
    route = route.rstrip(".,:")
    return route if route in ROUTES else "RESEARCH"
