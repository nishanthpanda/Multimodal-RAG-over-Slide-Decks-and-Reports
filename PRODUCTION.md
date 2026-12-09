# Staging and release runbook

This is a staging candidate, not an assertion of production certification. Existing provider keys in `backend/.env` are preserved. Old indexes are not deleted; uploads must be repeated into the new owner-scoped, embedding-versioned collections in the SQL vector store (`evidence_chunks`). No existing document is assigned to a user automatically.

**Previous ChromaDB dependency blocker resolved:** `chromadb` and `langchain-chroma` have been replaced with `SQLVectorStore` (SQLAlchemy `evidence_chunks` + NumPy cosine similarity) and `LocalMiniLMEmbeddings` (ONNX `all-MiniLM-L6-v2`). Keep staging local/private; complete the remaining deployment checks below before any public release.

## Run locally (three terminals)

From the project root, install dependencies and create a private staging token:

```powershell
cd backend
..\.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints.txt
..\.venv\Scripts\python.exe -m app.create_token alice
```

Copy the printed token privately into the frontend. Only its SHA-256 hash is stored. Running this command for the same username rotates that token. This is local staging authentication; a full browser OIDC login flow is still a later integration.

Terminal 1 (backend directory):

```powershell
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Terminal 2 (backend directory):

```powershell
..\.venv\Scripts\python.exe -m app.worker
```

Terminal 3 (frontend directory):

```powershell
npm ci
npm run dev
```

The worker must run or uploads remain queued. `GET /documents` lets a user resume progress after refreshing the browser. Local mode uses SQLite (`data/state.sqlite3`) for both metadata and `evidence_chunks` vectors. Do not run local mode and Compose against the same database directory.

## Docker Compose staging

Install Docker Desktop with Linux containers. Set `POSTGRES_PASSWORD` privately in your shell or an ignored root `.env` file; use a long URL-safe password (the database URL uses it). Keep provider configuration in `backend/.env`. Do not overwrite that file with the example if it already contains your settings.

From the project root:

```powershell
docker compose build
docker compose up -d
docker compose exec api python -m app.create_token alice
docker compose logs -f api worker
```

Open http://localhost:8080. The API and PostgreSQL ports are private to the Compose network. Only the web service binds to the host loopback interface. These are separate staging volumes; local documents and tokens are not copied in automatically.

Worker OCR/layout models and local embeddings may download on first use. The worker has a 6 GB memory limit, two CPU allowance and a per-document timeout; tune from measured workloads. The API has a 2 GB limit. Model readiness is not guaranteed by `/health` or `/ready`: `/ready` checks the database and authentication configuration only. Run a known small PDF through the entire pipeline before opening staging to reviewers.

## Authentication and security boundaries

- All document operations, job reads and usage reads require a bearer token.
- Both metadata lookup and vector retrieval enforce the verified owner.
- OIDC access-token verification supports RS256 and requires issuer, audience, expiration, issued-at and subject. Configure `AUTH_MODE=oidc`, `OIDC_ISSUER`, `OIDC_AUDIENCE`, `OIDC_JWKS_URL` for the chosen provider. The current staging UI accepts a token manually; it does not implement login/refresh/logout with an identity provider.
- API keys never belong in frontend variables. The prompt, original document text and raw exception details are not logged.
- HTML and embedded remote images from model Markdown are not rendered. The staging web server sends a restrictive content security policy.
- File signature/size checks run at upload; actual parseability, encryption and page checks run in the killable worker. The reverse proxy and API both limit request bodies.
- Documents remain untrusted. System instructions plus citation-ID validation do not guarantee factual correctness or defeat every injection attack. Original figure/caption association is a proximity heuristic, so review it on complex layouts.
- Jobs are not automatically retried after failure; this avoids accidental repeat provider charges. Explicit re-upload can reuse owner-scoped caption caches. Interrupted work is marked failed after its timeout. Partially indexed failed jobs are not queryable through the API.

## Quotas, costs and operations

Defaults: 20 MB PDFs, 100 pages, 10 uploads/user/day, 30 authenticated requests/user/minute, 100 generation calls/user/day, and $2/day in reservations at $0.10/call. All counters live in the shared database and update atomically. The spending reservation is a planning control, NOT an exact hard billing cap. Set it above worst-case call cost for the configured model, and configure provider-side billing limits as well.

Set `INPUT_USD_PER_MILLION` and `OUTPUT_USD_PER_MILLION` from the current provider rate card. Missing rates or usage produce null cost, never a misleading zero. `/usage` exposes only the caller's last 500 generation/caption calls. Failed attempts are recorded and consume reservations. SDK retries are disabled; retry deliberately after examining the cause. Gemini embedding billing and infrastructure cost are not included in generation cost records.

API logs include request ID, status and latency. Job status includes OCR/parse, captioning/normalization, embedding/index and total timings. Answers include retrieval, generation and total timings. Poll or export these records to your monitoring service. External alerts and a hosted telemetry sink are not configured yet. Set alerts for failed jobs, queue age, 429s, p95 latency, disk usage and reserved spend.

Caption caches are isolated by owner and keyed by image content, model and prompt version. Embedding-model changes use a separate collection. Image generation is never invoked.

## Evaluation

From `backend`:

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
..\.venv\Scripts\python.exe -m evaluation.generate_fixtures
```

The generator creates 5 small synthetic reports and 60 test cases, with dev/test split by document. They are explicitly `human_verified=false`; they are infrastructure fixtures, not a substitute for expert-reviewed real reports. Upload them through the UI and fill `document_id` in `evaluation/generated/cases.jsonl`. Review each original PDF; correct reference answers and label relevant source IDs from responses before claiming chunk precision/recall. Retain a held-out real-document set separately.

Set `RAG_ACCESS_TOKEN` privately. Running the following uses your provider quota:

```powershell
..\.venv\Scripts\python.exe -m evaluation.prepare evaluation/generated/cases.jsonl --max-documents 1
..\.venv\Scripts\python.exe -m evaluation.run evaluation/results/prepared.jsonl --limit 5 --split dev
..\.venv\Scripts\python.exe -m evaluation.costs
```

Or manually populate your own benchmark document IDs, then run:

```powershell
..\.venv\Scripts\python.exe -m evaluation.run evaluation/generated/cases.jsonl --limit 5 --split dev
..\.venv\Scripts\python.exe -m evaluation.report evaluation/results/run.jsonl
..\.venv\Scripts\python.exe -m evaluation.load --requests 20 --concurrency 2
```

The load test defaults to the authenticated document-list endpoint (no inference). Add `--document-id UUID` to test answer generation and incur charges. Test simultaneous uploads using the UI/API in a separate client while observing response latency and worker load. A dedicated mixed-upload benchmark remains a release exercise.

Fill the output `review` fields after inspecting the originals: correctness, supported/total factual claims, correct/total citations, and notes. The report emits null for unmeasured scores. Page recall is labeled a proxy; it is not chunk recall. Injection canary rate is not a complete attack-success assessment. Include visual prompt injection, nonexistent figures, cross-document disagreement, units, signs and arithmetic in human review. Run quality comparisons with the same model, corpus/index version and held-out split. No Ragas dependency is required for this manual-reference workflow.

Suggested initial gates (policy proposals, not measured achievements): zero cross-user access successes, zero unknown source IDs accepted, >=90% complete evidence coverage on labeled tasks, >=95% supported claims, >=90% reviewed correctness, and p95 answer latency below your agreed workload target. Never let aggregate scores hide a critical authorization failure.

## Backup, restore and rollback rehearsal

1. Stop web/API/workers before a consistent backup. Leave PostgreSQL running long enough to use `pg_dump -U rag -d rag -Fc -f /tmp/rag.dump` inside its container; copy that file out with `docker compose cp db:/tmp/rag.dump ./rag.dump`.
2. Back up the documents named volume while its writers are stopped. Include the auth hash file, caption cache and uploads. Encrypt backups and record checksums. Do not run `docker compose down -v`: it destroys the volumes.
3. Restore into a SEPARATE Compose project and fresh volumes. Use `pg_restore` for the metadata dump; restore matching vector/document snapshots. Verify ownership isolation, job states, download integrity and a known-answer query before marking the rehearsal passed.
4. Tag tested API/frontend images by commit. Retain the previous image tags and compatible snapshots; rollback changes the image tags, with database restoration only when a migration requires it.

This rehearsal must be executed in a Docker-capable staging environment. It has not been executed merely by adding this runbook.

## Before public deployment

Choose the cloud and identity provider; implement browser OIDC login with PKCE/refresh handling. Add HTTPS at a managed ingress, private object storage instead of shared filesystem, a secret manager, retention/deletion workflows, backup automation and monitoring alerts. The current container resource limits are not a full hostile-document sandbox; assess parser isolation and egress policy. Resolve complete Linux dependency locks (current constraints pin direct dependencies), pin container image digests, run the CI vulnerability/secret scanners, and test recovery. Do not expose the staging bearer-token UI directly to the internet.

References: https://pyjwt.readthedocs.io/en/latest/usage.html ; https://fastapi.tiangolo.com/deployment/concepts/ ; https://genai.owasp.org/llmrisk/llm01-prompt-injection/
