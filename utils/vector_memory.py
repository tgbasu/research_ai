import chromadb  # type: ignore[import]
from sentence_transformers import SentenceTransformer  # type: ignore[import]
from datetime import datetime, timezone
import uuid

class VectorMemory:

    def __init__(self):
        self.client = chromadb.PersistentClient(path="./db")

        self.collection = self.client.get_or_create_collection(
            name="research_memory"
        )

        self.embedding_model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        self.pdf_collection = self.client.get_or_create_collection(
            name="pdf_memory"
        )

    def add(self, query: str, report: str, analysis: str, approved: bool, score: float, timestamp: str):

        text = f"""
        Query:
        {query}

        Analysis:
        {analysis}

        Final Report:
        {report}
        """

        embedding = self.embedding_model.encode(text).tolist()

        self.collection.add(
            documents=[text],
            embeddings=[embedding],
            metadatas=[{ "timestamp": timestamp, "approved": approved, "score": score }],
            ids=[str(uuid.uuid4())]
        )

    @staticmethod
    def get_current_timestamp():
        return datetime.now(timezone.utc).isoformat()

    def search(self, query: str, k=3):
        embedding = self.embedding_model.encode(query).tolist()
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=k,
        )
        documents = results.get("documents", [])
        if not documents or not documents[0]:
            return []
        return documents[0]

    def search_with_scores(self, query: str, k: int = 3) -> list[dict]:
        """Like search() but also returns distance and metadata per result."""
        embedding = self.embedding_model.encode(query).tolist()
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=k,
            include=["documents", "distances", "metadatas"],
        )
        documents = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        if not documents:
            return []

        return [
            {
                "content": doc,
                "distance": dist,
                "timestamp": meta.get("timestamp", ""),
                "score": meta.get("score", 0.0),
            }
            for doc, dist, meta in zip(documents, distances, metadatas)
        ]

    def count(self):
        return self.collection.count()

    def list_all(self):
        return self.collection.get()
    
    def peek(self, limit=5):
        return self.collection.peek(limit=limit)
    
    def add_pdf_chunks(self,pdf_name: str,chunks: list[str]):
        for index, chunk in enumerate(chunks):

            embedding = self.embedding_model.encode(
                chunk
            ).tolist()

            self.pdf_collection.add(
                documents=[chunk],
                embeddings=[embedding],
                metadatas=[{
                    "pdf_name": pdf_name,
                    "chunk_index": index
                }],
                ids=[str(uuid.uuid4())]
            )
    
    def search_pdf(self, query: str, k: int = 3, threshold: float = 0.8):
        embedding = self.embedding_model.encode(query).tolist()
        results = self.pdf_collection.query(query_embeddings=[embedding], n_results=k)

        documents = results.get("documents", [])
        distances = results.get("distances", [])

        if not documents or not documents[0]:
            return []
        if not distances or not distances[0]:
            return []
        if distances[0][0] > threshold:
            return []

        return documents[0]

    def search_pdf_with_meta(self, query: str, k: int = 3, threshold: float = 0.8) -> list[dict]:
        """Like search_pdf but returns {content, pdf_name} dicts."""
        embedding = self.embedding_model.encode(query).tolist()
        results = self.pdf_collection.query(
            query_embeddings=[embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        if not documents or not distances:
            return []
        if distances[0] > threshold:
            return []

        chunks = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            if dist <= threshold:
                chunks.append({
                    "content": doc,
                    "pdf_name": meta.get("pdf_name", "unknown.pdf"),
                })
        return chunks