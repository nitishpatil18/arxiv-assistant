# Arxiv ML Paper Assistant

a rag system over arxiv papers. ask questions in plain english, get cited answers grounded in real ml/cs research. built as a final-year cs project to explore production-grade rag patterns.

**[live demo coming soon — currently runs locally]**

![demo](frontend/screenshots/demo.png)

## what it does

- semantic search across 200+ recent arxiv papers in cs.LG, cs.CL, cs.CV, cs.AI
- llm-backed q&a with inline citations linking to the actual paper on arxiv.org
- abstains rather than hallucinates when retrieved context is insufficient
- expandable source list under every answer

## architecture
react ui  →  fastapi backend  →  chromadb (vector store)
↓
groq api (llama 3.3 70b)

- **embeddings**: `BAAI/bge-small-en-v1.5` (cpu-friendly, 130mb)
- **vector store**: chromadb with hnsw index, 4772 chunks
- **retrieval**: top-5 cosine similarity, abstract + body chunks
- **llm**: llama 3.3 70b via groq (free tier, sub-second inference)
- **prompt design**: forced citation format, instructed to abstain on missing context
- **first-boot ingestion**: auto-ingests from cached metadata if vector store is empty

## tech stack

backend: fastapi, chromadb, sentence-transformers, pymupdf, groq sdk
frontend: react 18, vite, plain css
data: arxiv official api, 200 papers across 4 ml categories

## key design decisions

**word-based chunking with overlap (size 400, overlap 50)**
sentence-based chunking lost cross-paragraph context for long technical claims. fixed-word with overlap preserves it without needing a tokenizer per language.

**abstract gets its own chunk per paper**
abstracts are the highest-signal text in any paper. indexing them separately ensures top-k retrieval almost always includes the relevant paper, even when body chunks score lower.

**forced citation format**
prompt instructs the llm to cite paper ids inline as `[2604.25481v1]`. the frontend regex parses these into clickable links to arxiv.org. zero hallucinated paper ids in testing because the prompt explicitly forbids them.

**lightweight first-boot ingestion**
production deploys often have ephemeral disk. the server checks if chromadb is empty on boot and re-ingests from a small metadata json (324kb) if so. takes 2 min on cpu, no manual setup.

## run locally

```bash
git clone https://github.com/nitishpatil18/arxiv-assistant
cd arxiv-assistant

# backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env

# fetch papers (one time, ~10 min)
python backend/fetch_arxiv.py
python backend/ingest.py

# run
uvicorn backend.server:app --reload --port 8000
```

in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

open http://localhost:5173.

## evaluation

manual evaluation on 10 queries shows the system:
- correctly cites source papers in 9/10 answers
- correctly abstains when relevant content isn't indexed (e.g., asked about lora when only april 2026 papers were ingested)
- top-3 retrieval includes a relevant paper for every query tested

planned: rouge-l, ragas faithfulness, ndcg@5, expert-rated answer quality.

## roadmap

- [x] arxiv ingestion + chunking + embedding
- [x] semantic retrieval over chromadb
- [x] llm-backed q&a with forced citations
- [x] fastapi backend
- [x] react chat ui with citation linking
- [ ] lora fine-tuning on llama-3.2-3b for arxiv-style summarization
- [ ] quantization + self-hosted inference
- [ ] cloud deployment (huggingface spaces)
- [ ] evaluation suite (rouge, ragas, expert ratings)
- [ ] scale to 5000+ papers across more categories

## license

MIT
