import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.pdf_tool import PDFTool
from utils.text_chunker import chunk_text
from utils.vector_memory import VectorMemory

pdf_tool = PDFTool()
vector_memory = VectorMemory()

text = pdf_tool.extract_text("ResearchAI-Overview.pdf")

chunks = chunk_text(text)

print(f"Chunks created: {len(chunks)}")

vector_memory.add_pdf_chunks(
    "ResearchAI-Overview.pdf",
    chunks
)

print(
    "Stored chunks:",
    vector_memory.pdf_collection.count()
)