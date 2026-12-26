# FinBase Customer Support Assistant

A RAG assistant that answers customer questions from six FinBase policy PDFs, shows its sources and refuses when the answer isn't there.

- **Live app:** https://finbase-customer-support-assistant-rust.vercel.app
- **API docs:** https://finbase-api-9ud4.onrender.com/docs
- The backend runs on a free server, so the first request after idle time can take about a minute.

## Features
- Grounded answers with document, page and section citations
- Follow-up questions
- Hybrid search (vector + BM25)
- Refusal of unsupported questions
- Evaluation script with 27 test questions

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion
    A[6 PDFs] --> B[PyMuPDF] --> C[Cleaning] --> D[Section chunking] --> E[MiniLM embeddings] --> F[(ChromaDB)]
  end
  subgraph Query
    Q[React UI] --> R[FastAPI] --> S[Follow-up rewrite] --> T[Vector + BM25 search]
    T --> U[Groq LLM] --> V[Answer + citations] --> Q
  end
  F --> T
```

**Stack:** Python, FastAPI, PyMuPDF, LangChain text splitters, ChromaDB, all-MiniLM-L6-v2 (ONNX), Groq `openai/gpt-oss-120b`, React (Vite), Render, Vercel.

## Design decisions
- **Preprocessing:** fixes the rupee sign (extracted as `I`), keeps table rows together and removes table of contents lines.
- **Chunking:** by section and FAQ, 1100 characters with 150 overlap. 700 characters split the credit card fee table.
- **Duplicates:** repeated FAQs are collapsed (100 per document to 10 unique). 293 chunks in total.
- **Retrieval:** vector and BM25 results are interleaved, top 6. Vector matches above 0.6 cosine distance are dropped.
- **Hallucination control:** strict prompt, citations built from stored metadata, uncited answers rejected, and a check for loan types missing from the documents.

## Run locally

Backend (create `backend/.env` from the variables below):

```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

| Variable | Where | Purpose |
|---|---|---|
| `GROQ_API_KEY` | backend | Required |
| `LLM_MODEL` | backend | Optional model override |
| `FRONTEND_URL` | backend | Allowed CORS origin |
| `MODEL_DIR` | backend | Embedding model folder on a server |
| `VITE_API_URL` | frontend | Backend URL |

## API
- `POST /api/chat` with `{"question": "...", "conversation_id": "..."}` returns `answer`, `sources`, `grounded`
- `DELETE /api/chat/{conversation_id}` clears the history
- `GET /` health check

## Evaluation
Run from `backend`: `python -m app.evaluation.evaluate`

| Metric | Vector only | Hybrid (final) |
|---|---|---|
| Precision@K | 0.442 (K=5) | 0.356 (K=6) |
| Recall@K | 0.868 | 0.935 |
| MRR | 0.798 | 0.816 |
| Answer correctness | 0.864 | 1.0 |
| Citation accuracy | 0.955 | 1.0 |
| Correct refusals | 0.75 | 1.0 |

The first run had 26 questions and the final run 27. Some early failures were errors in the test itself, which were fixed, so the two columns aren't a strict comparison. The system was tuned on these questions, so scores on new questions may be lower. Precision is low partly because many questions have only one or two relevant chunks.

## Limitations
- Chat history is kept in memory and resets on restart
- The loan type check covers only loans
- Some FAQ text cites section numbers that differ from the document headings
- Correctness is checked by key figures and words, not full meaning

## Future improvements
Reranking, Postgres with pgvector for persistence, streaming answers and a larger unseen test set.