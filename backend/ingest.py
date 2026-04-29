"""
ingest.py
read arxiv pdfs + metadata, chunk, embed with bge-small, store in chromadb.
run: python backend/ingest.py
"""
import json
import sys

import fitz  # pymupdf
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import (
    PDF_DIR, META_DIR, CHROMA_DIR, EMBEDDING_MODEL,
    COLLECTION_NAME, CHUNK_SIZE, CHUNK_OVERLAP,
)


def extract_pdf_text(pdf_path) -> str:
    try:
        doc = fitz.open(pdf_path)
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        return text
    except Exception as e:
        print(f"  failed to read {pdf_path}: {e}")
        return ""


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """word-based chunker with overlap."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + size])
        if chunk.strip():
            chunks.append(chunk)
        if i + size >= len(words):
            break
    return chunks


def main():
    meta_file = META_DIR / "papers.json"
    if not meta_file.exists():
        print(f"no metadata file found at {meta_file}")
        print("run `python backend/fetch_arxiv.py` first.")
        sys.exit(1)

    papers = json.loads(meta_file.read_text())
    papers = [p for p in papers if p.get("local_pdf")]
    print(f"papers with local pdfs: {len(papers)}")
    if not papers:
        print("no pdfs to ingest. did fetch_arxiv.py finish?")
        sys.exit(1)

    print(f"\nloading embedding model: {EMBEDDING_MODEL}")
    print("(first run downloads ~130mb)")
    model = SentenceTransformer(EMBEDDING_MODEL)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # fresh collection each run for now (week 1 simplicity)
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"deleted old collection '{COLLECTION_NAME}'")
    except Exception:
        pass
    collection = client.create_collection(name=COLLECTION_NAME)

    all_chunks, all_meta, all_ids = [], [], []
    print("\nextracting text and chunking...")
    for paper in tqdm(papers, desc="papers"):
        # always include the abstract as its own chunk (high quality, always available)
        if paper.get("abstract"):
            all_chunks.append(f"Title: {paper['title']}\nAbstract: {paper['abstract']}")
            all_meta.append({
                "paper_id": paper["id"],
                "title": paper["title"],
                "section": "abstract",
                "category": paper["primary_category"],
            })
            all_ids.append(f"{paper['id']}_abstract")

        # then chunk the full pdf body
        text = extract_pdf_text(paper["local_pdf"])
        if not text:
            continue
        chunks = chunk_text(text)
        for j, ch in enumerate(chunks):
            all_chunks.append(ch)
            all_meta.append({
                "paper_id": paper["id"],
                "title": paper["title"],
                "section": "body",
                "chunk_idx": j,
                "category": paper["primary_category"],
            })
            all_ids.append(f"{paper['id']}_body_{j}")

    print(f"\ntotal chunks: {len(all_chunks)}")
    print("embedding (this will take a few minutes on cpu)...")
    embeddings = model.encode(
        all_chunks,
        show_progress_bar=True,
        batch_size=32,
        convert_to_numpy=True,
    ).tolist()

    print("writing to chromadb in batches...")
    batch_size = 200
    for i in tqdm(range(0, len(all_chunks), batch_size), desc="batches"):
        collection.add(
            documents=all_chunks[i:i + batch_size],
            embeddings=embeddings[i:i + batch_size],
            metadatas=all_meta[i:i + batch_size],
            ids=all_ids[i:i + batch_size],
        )

    print(f"\ndone. {collection.count()} chunks in '{COLLECTION_NAME}'")
    print(f"chromadb path: {CHROMA_DIR}")


if __name__ == "__main__":
    main()