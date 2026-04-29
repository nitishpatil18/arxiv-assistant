# Arxiv ML Paper Assistant

a fine-tuned llm + rag system for searching and synthesizing arxiv ml/cs papers.
ask "what are recent attention mechanism variants" or "explain rlhf" and get
cited answers grounded in actual paper text.

## status

- [x] week 1: arxiv ingestion + rag retrieval (in progress)
- [ ] week 2: end-to-end chatbot with llm + react ui
- [ ] week 3: collect real user feedback, build fine-tuning dataset
- [ ] week 4: lora fine-tuning on llama-3.2-3b
- [ ] week 5: quantization + deployment on runpod
- [ ] week 6: evaluation suite (rouge, ragas, citation precision)
- [ ] week 7: scale to 500+ users via ml twitter / reddit
- [ ] week 8: ieee academic report

## stack

- backend: fastapi
- vector db: chromadb (local, persistent)
- embeddings: bge-small-en-v1.5 (cpu-friendly)
- base llm: llama-3.2-3b-instruct (fine-tuned with qlora)
- frontend: react (week 2)
- data source: arxiv official api

## week 1 setup

```bash
git clone <your-repo>
cd arxiv-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# fetch papers
python backend/fetch_arxiv.py

# ingest into chromadb
python backend/ingest.py

# query interactively
python backend/retrieve.py
```

## license

mit