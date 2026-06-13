# Python Q&A Assistant

RAG-powered Q&A system that answers Python programming questions using Stack Overflow data. Built with FastAPI, LangChain, ChromaDB, HuggingFace embeddings, and Groq.

---

## Architecture

```
User → POST /ask
         │
         ▼
    FastAPI (routes.py)
         │
         ▼
    RAGService.ask()
         │
    ┌────┴─────────────────┐
    │                      │
    ▼                      ▼
ChromaDB              Groq Llama 3.1
(vector search)       (answer generation)
    │                      │
    └────────┬─────────────┘
             │
             ▼
       AskResponse (JSON)
```

**Data flow:**

1. On startup, the app checks if a ChromaDB index exists on disk
2. If not, it ingests `Questions.csv` + `Answers.csv`, pairs each question with its top-scored answer, splits into chunks, and embeds them locally with `sentence-transformers/all-MiniLM-L6-v2` (no API key needed for embeddings)
3. On each `/ask` request, the top-K relevant chunks are retrieved via cosine similarity and passed to GPT-4o-mini as context

---

## Setup

### Prerequisites

- Python 3.11+
- Groq API key (free, get one at console.groq.com)
- Stack Overflow dataset from [Kaggle](https://www.kaggle.com/datasets/stackoverflow/pythonquestions)

### Local Development

```bash
git clone https://github.com/JayK327/Python-QA-Assistant.git
cd python-qa-assistant

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# Place Answers.csv and Questions.csv in ./data/
mkdir data
# Copy your downloaded CSV files here

uvicorn app.main:app --reload
```

The first startup will build the vector index (takes ~5–10 min for 50k rows). Subsequent startups load from disk in seconds.

### Docker

```bash
cp .env.example .env  # put groq key value in GROQ_API_KEY
docker-compose up --build
```

---

## API Reference

### `GET /health`

```json
{
  "status": "ok",
  "index_ready": true,
  "doc_count": 48320
}
```

### `POST /ask`

**Request:**
```json
{
  "question": "How do I read a CSV file with pandas?",
  "top_k": 5
}
```

**Response:**
```json
{
  "question": "How do I read a CSV file with pandas?",
  "answer": "Use `pd.read_csv('file.csv')`. For large files, use `chunksize` parameter...",
  "sources": [
    {
      "question_id": "18039718",
      "title": "Read CSV into DataFrame",
      "score": 0.0
    }
  ],
  "model": "llama-3.1-8b-instant"
}
```

---

## Testing

### Unit tests

```bash
pytest tests/ -v
```

### Integration tests (requires running server)

```bash
python scripts/run_integration_tests.py --url http://localhost:8000
# Results saved to test_results.json
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — | Required, free at console.groq.com |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | LLM model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model (HuggingFace, free) |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |
| `TOP_K_RESULTS` | `5` | Retrieved chunks per query |
| `MAX_INGEST_ROWS` | `50000` | Rows to ingest from CSVs |
| `CHUNK_SIZE` | `800` | Text chunk size |
| `LOG_LEVEL` | `INFO` | Logging level |
