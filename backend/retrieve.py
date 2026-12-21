"""
retrieve.py
load chromadb collection and run semantic search.
run as cli: python backend/retrieve.py
"""
try:
    from backend.config import CHROMA_DIR, EMBEDDING_MODEL, COLLECTION_NAME, TOP_K
except ImportError:
    from config import CHROMA_DIR, EMBEDDING_MODEL, COLLECTION_NAME, TOP_K


class Retriever:
    def __init__(self):
        # imported here so the rest of the backend (and its tests) load without torch
        import chromadb
        from sentence_transformers import SentenceTransformer

        print(f"loading embedding model: {EMBEDDING_MODEL}")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        try:
            self.collection = self.client.get_collection(name=COLLECTION_NAME)
        except Exception as e:
            raise RuntimeError(
                f"collection '{COLLECTION_NAME}' not found. "
                f"run `python backend/ingest_abstracts.py` first.\noriginal: {e}"
            )
        print(f"loaded collection with {self.collection.count()} chunks\n")

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        q_emb = self.model.encode(query).tolist()
        res = self.collection.query(query_embeddings=[q_emb], n_results=top_k)
        return [
            {
                "text": doc,
                "paper_id": meta["paper_id"],
                "title": meta["title"],
                "section": meta["section"],
                "category": meta.get("category", ""),
                "distance": dist,
            }
            for doc, meta, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]


def cli():
    r = Retriever()
    print("retrieval cli. type 'quit' to exit.\n")
    print("try: 'attention is all you need', 'rlhf training', 'lora fine tuning'\n")
    while True:
        try:
            q = input("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in {"quit", "exit"}:
            break
        results = r.retrieve(q)
        for i, res in enumerate(results, 1):
            print(f"\n[{i}] {res['title']}")
            print(f"    paper {res['paper_id']} | {res['section']} | dist {res['distance']:.3f}")
            preview = res["text"][:280].replace("\n", " ")
            print(f"    {preview}...")
        print()


if __name__ == "__main__":
    cli()