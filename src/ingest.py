from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


def chunk_text(text: str, max_chars: int = 500, overlap: int = 100) -> list[str]:
    """Split into overlapping paragraph chunks; oversized paragraphs pass through whole to avoid mid-token splits."""
    paragraphs = text.split("\n\n")
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current) + len(para) > max_chars and current:
            chunks.append(current.strip())
            current = current[-overlap:] + "\n\n" + para
        else:
            current = current + "\n\n" + para if current else para

    if current.strip():
        chunks.append(current.strip())

    return chunks if chunks else [text.strip()]


def create_chroma_db(
    collection_name: str = "documents",
    persist_dir: str = "./chroma_db",
    corpus_dir: str = "./src/data/corpus",
):
    """Load documents from corpus_dir into ChromaDB.

    Uses Chroma's DefaultEmbeddingFunction (all-MiniLM-L6-v2, runs locally).
    The same embedding function MUST be used at retrieval time, otherwise
    retrieval scores against a different vector space and silently returns junk.
    """
    client = chromadb.PersistentClient(path=persist_dir)
    try:
        client.delete_collection(collection_name)
    except NotFoundError:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=DefaultEmbeddingFunction(),
    )

    docs_dir = Path(corpus_dir)
    documents: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []
    file_count = 0

    for file_path in docs_dir.glob("*"):
        if file_path.suffix not in (".txt", ".md"):
            continue
        file_count += 1
        text = file_path.read_text(encoding="utf-8")
        for j, chunk in enumerate(chunk_text(text, max_chars=500, overlap=100)):
            documents.append(chunk)
            metadatas.append({"source": str(file_path), "chunk": j})
            ids.append(f"{file_path.stem}_chunk_{j}")

    if documents:
        collection.add(documents=documents, metadatas=metadatas, ids=ids)

    print(f"Ingested {len(documents)} chunks from {file_count} files")
    return collection
