"""
ingest_abstracts.py
lightweight ingestion: only abstracts (no pdfs needed).
designed to run once on server boot if chromadb is empty.
"""
import json
import sys

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

try:
    from backend.config import (
        META_DIR, CHROMA_DIR, EMBEDDING_MODEL, COLLECTION_NAME,
    )
except ImportError:
    from config import (
        META_DIR, CHROMA_DIR, EMBEDDING_MODEL, COLLECTION_NAME,
    )


def main():
    meta_file = META_DIR / "papers.json"
    if not meta_file.exists():
        print(f"no metadata file at {meta_file}")
        sys.exit(1)

    papers = json.loads(meta_file.read_text())
    print(f"papers loaded: {len(papers)}")

    print(f"loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(name=COLLECTION_NAME)

    chunks, metas, ids = [], [], []
    for p in papers:
        if not p.get("abstract") or not p.get("title"):
            continue
        text = f"Title: {p['title']}\nAbstract: {p['abstract']}"
        chunks.append(text)
        metas.append({
            "paper_id": p["id"],
            "title": p["title"],
            "section": "abstract",
            "category": p.get("primary_category", ""),
        })
        ids.append(f"{p['id']}_abstract")

    print(f"embedding {len(chunks)} abstracts...")
    embs = model.encode(chunks, show_progress_bar=True, batch_size=32, convert_to_numpy=True).tolist()

    print("writing to chromadb...")
    batch = 200
    for i in tqdm(range(0, len(chunks), batch)):
        collection.add(
            documents=chunks[i:i+batch],
            embeddings=embs[i:i+batch],
            metadatas=metas[i:i+batch],
            ids=ids[i:i+batch],
        )

    print(f"done. {collection.count()} abstracts in '{COLLECTION_NAME}'")


if __name__ == "__main__":
    main()