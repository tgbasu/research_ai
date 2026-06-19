import re

# Strip any References/Sources/Bibliography section the writer may have appended
# Matches both ATX headings (## References) and plain text labels (References\n---\n)
_TRAILING_SECTION = re.compile(
    r'\n{0,4}(?:#{1,3}\s*)?(References|Sources|Bibliography|Further Reading)\s*\n[\s\S]*$',
    re.IGNORECASE,
)


def is_grounded(sentence: str, source_text: str) -> bool:
    words = set(sentence.lower().split())
    if not words:
        return False
    source_words = set(source_text.lower().split())
    return len(words.intersection(source_words)) / len(words) > 0.3


def _build_source_entry(cid: int, src: dict) -> str:
    """Return a single formatted source line — one entry per URL/paper/PDF."""
    task = src.get("task", f"Source {cid}")
    source_type = src.get("source_type", "web")
    url = src.get("url", "")

    if source_type == "pdf":
        return f"**[{cid}]** 📄 PDF — {task}"

    if source_type == "memory":
        ts = src.get("timestamp", "")[:10]
        return f"**[{cid}]** 🧠 Memory — {task}" + (f" *(saved {ts})*" if ts else "")

    if source_type == "arxiv":
        published = src.get("published", "")
        label = f"📑 [{task}]({url})" if url else f"📑 {task}"
        return f"**[{cid}]** " + label + (f" *({published})*" if published else "")

    # Web (DuckDuckGo)
    label = f"[{task}]({url})" if url else task
    return f"**[{cid}]** 🌐 {label}"


def ground_report(report: str, sources: list) -> dict:
    # Remove any References/Sources section the writer already included
    report = _TRAILING_SECTION.sub("", report).strip()

    source_texts = [s.get("content", "") for s in sources]

    # Process line-by-line to preserve markdown structure.
    # Only split paragraph lines into sentences — never touch headings or list items.
    _HEADING   = re.compile(r'^\s{0,3}#{1,6}\s')
    _LIST_ITEM = re.compile(r'^\s*([-*+]|\d+\.)\s')

    output_lines = []
    index_to_cid = {}   # source index → sequential citation number (first-appearance order)
    citation_map = {}   # sequential cid → source index
    grounded_count = 0
    ungrounded_count = 0

    for line in report.splitlines():
        # Preserve blank lines, headings, and list items as-is (no citation injection)
        if not line.strip() or _HEADING.match(line) or _LIST_ITEM.match(line):
            output_lines.append(line)
            continue

        # Split paragraph text into sentences
        sentences = re.split(r'(?<=[.!?])\s+', line)
        tagged = []
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            matched_index = None
            for i, src_text in enumerate(source_texts):
                if is_grounded(s, src_text):
                    matched_index = i
                    break
            if matched_index is not None:
                # Assign sequential citation number on first encounter
                if matched_index not in index_to_cid:
                    cid = len(index_to_cid) + 1
                    index_to_cid[matched_index] = cid
                    citation_map[cid] = matched_index
                cid = index_to_cid[matched_index]
                tagged.append(f"{s} [{cid}]")
                grounded_count += 1
            else:
                tagged.append(s)
                ungrounded_count += 1
        output_lines.append(" ".join(tagged))

    final_report = "\n".join(output_lines)

    # Single clean Sources section with URLs
    if citation_map:
        lines = ["\n\n---\n\n## Sources\n"]
        for cid in sorted(citation_map):
            lines.append(_build_source_entry(cid, sources[citation_map[cid]]))
        final_report = final_report + "\n\n".join(lines)

    total = grounded_count + ungrounded_count
    score = (grounded_count / total * 100) if total > 0 else 0

    return {
        "report": final_report,
        "grounding_score": score,
        "grounded": grounded_count,
        "ungrounded": ungrounded_count,
    }
