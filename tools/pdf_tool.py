import os
from pypdf import PdfReader
from utils.text_chunker import chunk_text
from utils.vector_memory import VectorMemory


class PDFTool:
    def __init__(self, vector_memory: VectorMemory = None):
        self.memory = vector_memory if vector_memory is not None else VectorMemory()

    def extract_text(self, pdf_path: str) -> str:
        reader = PdfReader(pdf_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    def is_already_ingested(self, pdf_name: str) -> bool:
        """Check by filename (basename) across all stored chunks."""
        all_meta = self.memory.pdf_collection.get(include=["metadatas"])
        for meta in all_meta.get("metadatas", []):
            if os.path.basename(meta.get("pdf_name", "")) == pdf_name:
                return True
        return False

    def ingest(self, pdf_path: str):
        pdf_name = os.path.basename(pdf_path)

        if self.is_already_ingested(pdf_name):
            return {
                "pdf": pdf_name,
                "chunks": self.memory.pdf_collection.count(),
                "skipped": True,
            }

        text = self.extract_text(pdf_path)
        chunks = chunk_text(text)
        self.memory.add_pdf_chunks(pdf_name=pdf_name, chunks=chunks)

        return {
            "pdf": pdf_name,
            "chunks": len(chunks),
            "skipped": False,
        }
    
