def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200
):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(
            text[start:end]
        )

        start += (
            chunk_size - overlap
        )

    return chunks



# chunks = chunk_text("""Page 1: Title, abstract, and introduction to agentic AI
# Page 2: Core concepts (agent architecture, reinforcement learning, LLMs, multi-agent coordination)
# Page 3: Applications, challenges (alignment, safety, interpretability), and future directions""")

# print("Chunks:", len(chunks))

# for i, chunk in enumerate(chunks[:3]):

#     print("\n----------")
#     print(f"Chunk {i+1}")
#     print(chunk[:300])