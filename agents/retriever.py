from utils.vector_memory import VectorMemory


def retriever_agent(query, vector_memory: VectorMemory = None):
    if vector_memory is None:
        vector_memory = VectorMemory()

    research_docs = vector_memory.search(query)
    pdf_docs = vector_memory.search_pdf(query)

    print("\n===== RESEARCH DOCS =====")
    print(research_docs)

    print("\n===== PDF DOCS =====")
    print(pdf_docs)

    context = []

    if research_docs:
        context.extend(research_docs)

    if pdf_docs:
        context.extend(pdf_docs)

    return "\n\n".join(context)