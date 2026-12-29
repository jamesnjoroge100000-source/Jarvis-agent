import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

DATA_DIR = Path(__file__).parent / "data"
DOCS_DIR = DATA_DIR / "docs"
CHROMA_DIR = DATA_DIR / "chroma"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(errors="ignore")


def _chunk(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start = end - overlap
    return [c.strip() for c in chunks if c.strip()]


class KnowledgeBase:
    def __init__(self, collection_name: str = "jarvis_knowledge"):
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=self.embed_fn
        )

    def ingest_file(self, path: Path) -> int:
        text = _read_text(path)
        chunks = _chunk(text)
        if not chunks:
            return 0
        ids = [f"{path.name}-{i}" for i in range(len(chunks))]
        metadatas = [{"source": path.name, "chunk": i} for i in range(len(chunks))]
        self.collection.upsert(documents=chunks, ids=ids, metadatas=metadatas)
        return len(chunks)

    def ingest_dir(self, directory: Path = DOCS_DIR) -> dict:
        results = {}
        for path in directory.rglob("*"):
            if path.suffix.lower() in (".txt", ".md", ".pdf") and path.is_file():
                results[path.name] = self.ingest_file(path)
        return results

    def query(self, text: str, n_results: int = 4) -> list[dict]:
        if self.collection.count() == 0:
            return []
        res = self.collection.query(query_texts=[text], n_results=min(n_results, self.collection.count()))
        out = []
        for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
            out.append({"text": doc, "source": meta.get("source", "unknown")})
        return out


if __name__ == "__main__":
    kb = KnowledgeBase()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Ingesting documents from {DOCS_DIR} ...")
    results = kb.ingest_dir()
    if not results:
        print(f"No .txt/.md/.pdf files found in {DOCS_DIR}. Drop some in and re-run.")
    for name, count in results.items():
        print(f"  {name}: {count} chunks")
    print(f"Total chunks in collection: {kb.collection.count()}")
