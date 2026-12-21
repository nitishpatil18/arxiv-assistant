# Arxiv ML Paper Assistant

a rag system over arxiv papers. ask questions in plain english, get cited answers grounded in real ml/cs research. built as a final-year cs project to explore production-grade rag patterns.

**live demo:** https://arxiv-assistant-ashen.vercel.app/
**api:** https://nitishpatil18-arxiv-assistant.hf.space/

![demo](frontend/screenshots/demo.png)

## what it does

- semantic search across 167 recent arxiv papers fetched from the cs.LG, cs.CL, cs.CV and cs.AI listings (126 have one of those as primary category, the rest are cross-listed)
- llm-backed q&a with inline citations linking to the actual paper on arxiv.org
- is prompted to say so when the retrieved papers do not contain the answer (it does not always manage this, see evaluation)
- checks every cited paper id against the retrieved papers on the server and removes ids that were not retrieved
- expandable source list under every answer

## architecture
react ui  →  fastapi backend  →  chromadb (vector store)
↓
groq api (gpt-oss-120b)

- **embeddings**: `BAAI/bge-small-en-v1.5` (cpu-friendly, 130mb)
- **vector store**: chromadb with hnsw index, 167 abstract chunks
- **retrieval**: top-5 cosine similarity over abstracts
- **llm**: `openai/gpt-oss-120b` via groq's free tier (low reasoning effort), set with the `GROQ_MODEL` environment variable
- **prompt design**: forced citation format, instructed to abstain on missing context
- **first-boot ingestion**: auto-ingests from cached metadata if vector store is empty

## tech stack

backend: fastapi, chromadb, sentence-transformers, pymupdf, groq sdk
frontend: react 19, vite, plain css
deployment: huggingface spaces (api), vercel (ui)
data: arxiv official api, 200 papers fetched, 167 valid abstracts indexed

## key design decisions

**abstract-only indexing for production**
production indexes one chunk per paper: the title plus the abstract (167 chunks). full-pdf indexing (`backend/ingest.py`) produced 4772 chunks, 28x more, and used more memory than the free tier allowed. retrieval quality of the two was not compared systematically, so "abstracts are enough" is an assumption, not a measurement.

**word-based chunking with overlap (size 400, overlap 50)**
only the full-pdf path uses this. in early tests sentence-based chunking seemed to lose context across paragraphs, so it uses fixed word windows with overlap. this was an observation during development, not a benchmark.

**forced citation format, checked on the server**
prompt instructs the llm to cite paper ids inline as `[2604.25481v1]`. the frontend regex parses these into clickable links to arxiv.org. the llm sometimes invents an id (1 of 57 citations in the evaluation), so the server compares every cited id with the papers it retrieved, removes the ones that do not match and lists them in `invalid_citations`. the evaluation below was run before this check existed.

**lightweight first-boot ingestion**
huggingface spaces has ephemeral disk. server checks if chromadb is empty on boot and re-ingests from a 324kb metadata json if so. takes ~2 min on cpu, no manual setup.

**model override for evaluation runs**
production uses `openai/gpt-oss-120b`. eval scripts can switch to `openai/gpt-oss-20b` via the `model` field on `/ask`, so batch runs do not use up the production model's quota. only those two models are accepted, because the groq key is shared by everyone who calls the api.

**why not llama**
the app originally used llama-3.3-70b-versatile, and the evaluation below used llama-3.1-8b-instant. in december 2026 groq started returning `model_not_found` for both with this project's key, so the deployment moved to gpt-oss. if groq refuses a request, `/ask` answers 502 with a short reason instead of a generic error.

**abuse limits**
`/ask` allows 20 requests per minute per client (`RATE_LIMIT_PER_MIN`, 0 turns it off). the limiter is in memory and trusts the `x-forwarded-for` header, so it limits normal traffic and protects the shared quota but would not stop a determined attacker.

## evaluation

ran 30 questions across 7 categories against the deployed api. mix of in-corpus questions, out-of-corpus knowledge probes, intentional abstention tests (cooking, weather, jokes), ambiguous prompts, and edge cases.

two things to know before reading the numbers:

- **the evaluation used llama-3.1-8b-instant**, through the model override, and the deployment has since moved to gpt-oss-120b (see design decisions). the numbers describe the old 8b model on this retrieval setup. the current model has not been evaluated, so treat them as a baseline and not as the quality of what is live now.
- **the quality ratings are mine, from a single rater**, with no second rater to check agreement, on 30 questions. a difference of one or two answers moves the percentages a lot.

### automated metrics

| metric | result |
|---|---|
| citation precision | **98.25%** (56/57 valid) |
| answers with citations | 19/30 (63%) |
| hallucinated paper ids | 1 (in edge category) |

### human-rated metrics (n=30, single rater)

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

- the five off-topic questions scored 4.80/5 on average, the best category
- 56 of 57 citations pointed at a paper that was actually retrieved (98.25%). the one miss was in the edge category and is what the server-side citation check now removes
- 4 of the 14 abstention judgments were wrong: in two cases it answered when it should have refused (questions 15 and 16), in one it refused a question the corpus could answer (question 2, attention in transformers), and one answer to "deep learning" was rated as hallucinated
- all 11 answers without citations are refusals, so 19/30 is not a failure rate
- edge cases (a two-word query and a very long abstract one) are the main failure mode, and there are only two of them

reproduce:

```bash
python eval/run_eval.py             # hit deployed api with 30 questions
python eval/citation_precision.py   # automated citation check
python eval/build_human_eval.py     # generate csv to grade by hand
python eval/score_human_eval.py     # aggregate human ratings
```

the committed `results.json`, `citation_report.json`, `human_eval.csv` and `human_eval_report.txt` are the run behind the tables. a test recomputes the headline numbers from those files, so the readme cannot drift from them unnoticed.

## limitations

- retrieval always returns the top 5 abstracts, with no relevance cut-off. whether the answer is grounded is left to the llm, which is why some off-topic questions still got answers.
- very short queries ("deep learning") retrieve poorly. no query rewriting or embedding query prefix was tried.
- 167 papers from one fetch. answers about anything newer or outside those papers will be wrong or refused.
- answers use the abstract only, never the full text.
- the evaluation covers the 8b model, 30 questions and one rater.

## run locally

```bash
git clone https://github.com/nitishpatil18/arxiv-assistant
cd arxiv-assistant

# backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env

# the repo already includes data/raw/metadata/papers.json (167 papers). to refetch (one time, ~10 min):
python backend/fetch_arxiv.py

# build the vector store (the server also does this by itself on first boot if it is empty)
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

## api

`POST /ask` with `{"query": "...", "top_k": 5, "model": null}` returns:

| field | meaning |
|---|---|
| `answer` | the cited answer |
| `sources` | the retrieved papers (id, title, section) |
| `retrieved_count` | how many chunks were retrieved |
| `model` | the groq model used |
| `abstained` | true when the answer contains the refusal sentence |
| `invalid_citations` | ids the model cited that were not retrieved, removed from `answer` |

errors: 400 for a model that is not allowed, 422 for a bad request, 429 for the per-client limit or groq's own limit, 503 while the server is still loading. `GET /health` returns the chunk count.

## tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

the tests use a fake retriever and a fake llm client, so they need no groq key and no model download, and they cover the api, the citation check, the rate limiter, ingestion records and the evaluation numbers. retrieval quality and the live groq calls are not tested. ci runs the tests and builds the frontend.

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