# Multimodal RAG over Slide Decks and Reports

**Agent mode:** [AGENTIC.md](AGENTIC.md) describes the researcher, analyst and verifier workflow, typed document tools, saved human reviews, and baseline-versus-agent evaluation. [AI_DEVELOPMENT.md](AI_DEVELOPMENT.md) records the coding-agent workflow and remaining human validation.

> **Updated staging workflow:** authentication and a separate ingestion worker are now required. Follow [PRODUCTION.md](PRODUCTION.md) for current startup, Docker Compose, evaluation, quotas and release checks. Earlier synchronous-upload instructions below describe the original prototype.

An MVP that indexes PDF narrative text, tables, and figures, then answers questions with page-level evidence. The backend uses Unstructured for parsing, a SQLAlchemy + NumPy vector store (`evidence_chunks` in SQLite/PostgreSQL) for retrieval, and either Gemini or Groq for multimodal answers. The React UI supports PDF upload and evidence-backed chat.

## Architecture

`React UI -> FastAPI -> Unstructured extraction -> Gemini/ONNX descriptions & embeddings -> SQLite/PostgreSQL vector store -> Gemini/Groq multimodal answer`

Each indexed record has a `modality` (`text`, `table`, or `image`) and the original page number. Image records contain a model-generated description and, for final answer generation, the extracted image itself is attached when available.

## Choose an AI provider

Set `AI_PROVIDER` in `backend/.env`.

- `gemini`: set `GOOGLE_API_KEY`; Gemini provides both embeddings and multimodal answers.
- `groq`: set `GROQ_API_KEY`; Groq's `qwen/qwen3.8-27b` handles chart/image understanding and answers, while a local ONNX `all-MiniLM-L6-v2` model creates retrieval vectors. The first Groq-mode run downloads that compact model.

Provider-specific collections prevent incompatible vector dimensions from mixing. Upload documents again after switching providers.

## Run locally

Follow [PRODUCTION.md](PRODUCTION.md) for full staging and Docker Compose details. For local development:

1. Copy `backend/.env.example` to `backend/.env`, choose `AI_PROVIDER` (`gemini` or `groq`), and set the matching API key.
2. Create a local staging access token from `backend`:
   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt -c constraints.txt
   python -m app.create_token alice
   ```
3. Start the API server (Terminal 1, `backend`):
   ```powershell
   uvicorn app.main:app --reload --port 8000
   ```
4. Start the ingestion worker (Terminal 2, `backend`):
   ```powershell
   python -m app.worker
   ```
5. Start the frontend (Terminal 3, `frontend`):
   ```powershell
   npm ci
   npm run dev
   ```
6. Open the Vite URL, normally `http://localhost:5173`, and paste your staging token.

## Notes

- High-resolution Unstructured parsing requires system dependencies such as Poppler and Tesseract; follow Unstructured's Windows installation guidance before processing scanned or complex PDFs.
- Uploads are queued (`202 Accepted`) and processed asynchronously by `python -m app.worker`; without the worker running, documents remain in `queued` status.
- Keep uploaded PDFs, `backend/.env`, `auth-tokens.json`, and the database/vector store in private storage.
