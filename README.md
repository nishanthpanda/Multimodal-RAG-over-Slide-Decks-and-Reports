# Multimodal RAG over Slide Decks and Reports

**Agent mode:** [AGENTIC.md](AGENTIC.md) describes the researcher, analyst and verifier workflow, typed document tools, saved human reviews, and baseline-versus-agent evaluation. [AI_DEVELOPMENT.md](AI_DEVELOPMENT.md) records the coding-agent workflow and remaining human validation.

> **Updated staging workflow:** authentication and a separate ingestion worker are now required. Follow [PRODUCTION.md](PRODUCTION.md) for current startup, Docker Compose, evaluation, quotas and release checks. Earlier synchronous-upload instructions below describe the original prototype.

An MVP that indexes PDF narrative text, tables, and figures, then answers questions with page-level evidence. The backend uses Unstructured for parsing, ChromaDB for retrieval, and either Gemini or Groq for multimodal answers. The React UI supports PDF upload and evidence-backed chat.

## Architecture

`React UI -> FastAPI -> Unstructured extraction -> Gemini descriptions/embeddings -> ChromaDB -> Gemini multimodal answer`

Each indexed record has a `modality` (`text`, `table`, or `image`) and the original page number. Image records contain a Gemini-generated description and, for final answer generation, the extracted image itself is attached when available.

## Choose an AI provider

Set `AI_PROVIDER` in `backend/.env`.

- `gemini`: set `GOOGLE_API_KEY`; Gemini provides both embeddings and multimodal answers.
- `groq`: set `GROQ_API_KEY`; Groq's `qwen/qwen3.8-27b` handles chart/image understanding and answers, while ChromaDB's small built-in local embedding model creates retrieval vectors. The first Groq-mode run downloads that compact model.

Provider-specific Chroma collections prevent incompatible vector dimensions from mixing. Upload documents again after switching providers.

## Run locally

1. Copy `backend/.env.example` to `backend/.env` and add a Google AI Studio API key.
2. In one terminal:
   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   uvicorn app.main:app --reload --port 8000
   ```
3. In another terminal:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
4. Open the Vite URL, normally `http://localhost:5173`.

## Notes

- High-resolution Unstructured parsing requires system dependencies such as Poppler and Tesseract; follow Unstructured's Windows installation guidance before processing scanned or complex PDFs.
- This starter processes uploads synchronously. Replace that endpoint with a job queue (Celery, RQ, or a cloud queue) before accepting large documents in production.
- Keep uploaded PDFs and the Chroma directory in private storage. Add authentication and authorization before deployment.
