# Arxiv ML Paper Assistant

a rag system over arxiv papers. ask questions in plain english, get cited answers grounded in real ml/cs research. built as a final-year cs project to explore production-grade rag patterns.

**live demo:** https://arxiv-assistant-ashen.vercel.app/
**api:** https://nitishpatil18-arxiv-assistant.hf.space/

![demo](frontend/screenshots/demo.png)

## what it does

- semantic search across 167 recent arxiv papers in cs.LG, cs.CL, cs.CV, cs.AI
- llm-backed q&a with inline citations linking to the actual paper on arxiv.org
- abstains rather than hallucinates when retrieved context is insufficient
- expandable source list under every answer

## architecture
react ui  →  fastapi backend  →  chromadb (vector store)
↓
groq api (llama 3.3 70b)

- **embeddings**: `BAAI/bge-small-en-v1.5` (cpu-friendly, 130mb)
- **vector store**: chromadb with hnsw index, 167 abstract chunks
- **retrieval**: top-5 cosine similarity over abstracts
- **llm**: llama 3.3 70b via groq (free tier, sub-second inference)
- **prompt design**: forced citation format, instructed to abstain on missing context
- **first-boot ingestion**: auto-ingests from cached metadata if vector store is empty

## tech stack

backend: fastapi, chromadb, sentence-transformers, pymupdf, groq sdk
frontend: react 18, vite, plain css
deployment: huggingface spaces (api), vercel (ui)
data: arxiv official api, 200 papers fetched, 167 valid abstracts indexed

## key design decisions

**word-based chunking with overlap (size 400, overlap 50)**
sentence-based chunking lost cross-paragraph context for long technical claims. fixed-word with overlap preserves it without needing a tokenizer per language.

**abstract-only indexing for production**
full-pdf indexing produced 4772 chunks but added noise and inflated memory usage past free-tier limits. abstracts alone (167 chunks) gave comparable retrieval quality with 30x less memory and faster startup.

**forced citation format**
prompt instructs the llm to cite paper ids inline as `[2604.25481v1]`. the frontend regex parses these into clickable links to arxiv.org. evaluated at 98.25% citation precision (56/57 valid, 1 hallucinated across 30 questions).

**lightweight first-boot ingestion**
huggingface spaces has ephemeral disk. server checks if chromadb is empty on boot and re-ingests from a 324kb metadata json if so. takes ~2 min on cpu, no manual setup.

**model override for evaluation runs**
production uses llama-3.3-70b-versatile. eval scripts can switch to llama-3.1-8b-instant via the `model` field on `/ask` (5x daily quota for batch experiments without burning production quota).

## evaluation

ran 30 questions across 7 categories on the deployed system. mix of in-corpus questions, out-of-corpus knowledge probes, intentional abstention tests (cooking, weather, jokes), ambiguous prompts, and edge cases.

### automated metrics

| metric | result |
|---|---|
| citation precision | **98.25%** (56/57 valid) |
| answers with citations | 19/30 (63%) |
| hallucinated paper ids | 1 (in edge category) |

### human-rated metrics (n=30)

| metric | result |
|---|---|
| average answer quality | **3.73 / 5** |
| useful to a researcher | **80%** (24/30) |
| correct abstention rate | **71%** (10/14 abstention-eligible) |

### quality by category

| category | n | avg quality | notes |
|---|---|---|---|
| abstention_test | 5 | 4.80 | strongest. cleanly refuses irrelevant questions |
| in_corpus_medium | 5 | 4.00 | best in-corpus performance, multi-paper synthesis works |
| out_of_corpus | 5 | 3.80 | mixed: abstains on truly absent topics, partial answers when corpus mentions a related concept |
| in_corpus_specific | 5 | 3.80 | one correct abstention when retrieval failed (right behavior) |
| in_corpus_easy | 5 | 3.60 | sometimes verbose with off-topic citations |
| ambiguous | 3 | 3.33 | "compare these methods" with no context fails as expected |
| edge | 2 | 1.00 | weakest. very short ("deep learning") or overly long+abstract queries break retrieval |

### what this tells us

- the system reliably refuses unrelated questions (4.80/5 abstention quality)
- it almost never invents paper ids (98.25% citation precision)
- but 4 out of 14 cases where it should have refused, it answered anyway (29% over-confident rate)
- edge cases (very short or excessively long queries) are the main failure mode

reproduce locally:

```bash
python eval/run_eval.py             # hit deployed api with 30 questions
python eval/citation_precision.py   # automated citation check
python eval/build_human_eval.py     # generate csv to grade by hand
python eval/score_human_eval.py     # aggregate human ratings
```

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
python backend/ingest_abstracts.py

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

## roadmap

- [x] arxiv ingestion + chunking + embedding
- [x] semantic retrieval over chromadb
- [x] llm-backed q&a with forced citations
- [x] fastapi backend
- [x] react chat ui with citation linking
- [x] cloud deployment (huggingface spaces + vercel)
- [x] evaluation suite (citation precision, human-rated quality)
- [ ] lora fine-tuning on llama-3.2-3b for arxiv-style summarization
- [ ] quantization + self-hosted inference
- [ ] scale to 5000+ papers across more categories
- [ ] expert-rated answer quality on a held-out test set

## license

MIT