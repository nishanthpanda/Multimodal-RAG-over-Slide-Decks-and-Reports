# Agentic Multimodal Document Intelligence

The project now offers a standard retrieval path and an optional agent workflow. Both use the same authenticated PDF collection. The agent implementation uses existing LangChain model integrations and Pydantic; it adds no dependencies.

## Architecture and scope

```mermaid
flowchart TD
    U[User question and selected PDF] --> O[Bounded orchestrator]
    O --> R[Research agent]
    R --> T[Typed document tools]
    T --> E[Owner-scoped shared evidence]
    E --> R
    E --> A[Analyst agent]
    A --> V[Verifier agent]
    E --> V
    V --> D[Saved draft or abstention]
    D --> H[Human approve, reject or correct]
    H --> DB[Persistent review record]
```

These are three separately prompted logical agents sharing the configured Gemini or Groq chat model. They run sequentially, not as three independent processes or separately trained models. The researcher chooses tools and can refine searches using their results. The orchestrator controls transitions and limits; the analyst receives the accumulated evidence rather than the researcher's unsupported narrative. The verifier receives the same text, calculations, and up to two original visual attachments used by the analyst.

The selected provider model must support native function calling and image input. Client-side schema binding is tested locally; real provider compatibility, quotas and multimodal quality still require an account-specific smoke test. The implementation follows [LangChain's tool-calling interface](https://docs.langchain.com/oss/python/langchain/models#tool-calling) and the [Groq tool-call lifecycle](https://console.groq.com/docs/tool-use/overview). It does not enable provider-built-in web or code execution tools.

| Capability | Implementation |
| --- | --- |
| Orchestration | `backend/app/services/agents.py`: research loop → analyst → verifier |
| Function calling | Native `bind_tools`, validated arguments, `ToolMessage` results |
| Document tools | `search_document` with modality selection, `read_page`, `find_figure`, `calculate_change` |
| Shared evidence | Source IDs deduplicated within the context budget; citations assigned centrally |
| Collaboration | React review panel; saved drafts, immutable owner-scoped review decisions and human corrections |
| Reliability | Allowlisted tools, server-bound document/owner scope, quotas, bounded rounds/calls, deadline checks, abstention |
| Observability | Agent/tool status and duration; generation token usage and cost estimates when pricing is configured |

`read_page` returns bounded relevant chunks, not a guarantee of the entire page. Figure lookup requires an explicit extracted figure label. Percentage change checks that each number exists in its referenced retrieved source, then uses decimal arithmetic; this does not prove the numbers use matching units or represent the intended metric. The verifier and human reviewer must assess that meaning.

## Use locally

Follow [PRODUCTION.md](PRODUCTION.md) to start the API, ingestion worker and frontend. Restart the API after updating: startup creates the two additional database tables without deleting existing documents. Keep your existing `.env` and provider credentials.

1. Enter your staging access token, upload/select a ready PDF.
2. Choose **Agents with human review** in Answer mode.
3. Ask a question such as "Does Figure 3 support the executive summary?" or "What is the percentage change in revenue from 2024 to 2025?"
4. Inspect cited evidence, agent activity, and the verifier's reason. Download the selected original PDF for visual checking.
5. Approve the displayed answer, reject it, or save a human-authored correction. A rejected model draft is shown separately and is not promoted to a verified answer.
6. Reopen saved runs from **My saved agent runs**. Review decisions cannot be overwritten; submit a new question/run for another attempt. An approval is a reviewer decision, not proof of factual correctness.

Optional backend `.env` settings (defaults already work):

```dotenv
AGENT_RESEARCH_ROUNDS=3
AGENT_MAX_TOOL_CALLS=6
AGENT_DEADLINE_SECONDS=180
```

By default a run attempts at most five model calls (three research calls, one analyst, one verifier) and six document tool calls. Existing daily usage/spending reservations apply to every model call. There are no automatic paid retries. The deadline is cooperative: it is checked before/after model calls and before tools; an in-flight provider/vector request cannot be forcibly interrupted by this workflow. Provider requests retain their existing per-request timeout. Nginx allows 420 seconds for this synchronous endpoint. Process crashes may leave a saved run marked `running`; there is no automatic run resumption or background agent queue yet.

## API

All endpoints require the existing bearer authentication and enforce owner isolation.

| Method/path | Purpose |
| --- | --- |
| `POST /agent/runs` | `{ "document_id": "UUID", "question": "..." }`; execute and persist a draft |
| `GET /agent/runs` | List the signed-in user's latest 50 runs |
| `GET /agent/runs/{id}` | Read draft, trace, verification and any human review |
| `POST /agent/runs/{id}/review` | `{ "decision": "approve|reject|correct", "note": "...", "corrected_answer": "..." }` |

Send `corrected_answer` only for a `correct` decision. Duplicate/concurrent final reviews return 409 after the first decision wins. Review records preserve the model's original response. Drafts, questions, evidence excerpts and review notes are confidential application data stored in the private database; operational logs do not record prompts or secrets. There is no separate reviewer/admin role or retention scheduler yet.

## Evaluation procedure

Use the same indexed documents, case labels, provider/model and pricing for baseline and agentic runs. First follow the corpus preparation instructions in [PRODUCTION.md](PRODUCTION.md). The following commands run real provider requests and consume quota. From `backend`, with `RAG_ACCESS_TOKEN` set privately and your mapped cases at the indicated example path:

```powershell
..\.venv\Scripts\python.exe -m evaluation.run evaluation/corpus/cases-indexed.jsonl --mode baseline --limit 5 --output evaluation/results/baseline.jsonl
..\.venv\Scripts\python.exe -m evaluation.run evaluation/corpus/cases-indexed.jsonl --mode agentic --limit 5 --output evaluation/results/agentic.jsonl
..\.venv\Scripts\python.exe -m evaluation.report evaluation/results/agentic.jsonl
..\.venv\Scripts\python.exe -m evaluation.compare evaluation/results/baseline.jsonl evaluation/results/agentic.jsonl
```

Replace the cases path with the actual mapped JSONL from `evaluation.prepare`. Use `--split test` only after tuning on dev. For tool-selection checks, annotate optional `expected_tools` in each case before running, e.g. `["find_figure", "search_document"]`. This measures coverage of that selected reference strategy; alternative valid strategies require manual assessment. Include missing figures, mismatched units, numerical changes, contradictory text/figures and document prompt injection in the test set.

Fill each result's `review` fields after independently checking the original PDF. Correctness, supported-claim ratios and citation accuracy remain null until reviewed. UI approval alone does not fill quantitative evaluation labels. Chunk-level precision/recall also require manually labeled `evidence_ids`; page overlap is only a proxy. Compare latency, request failures, false rejection, retrieval metrics and reviewed quality before concluding that agents improve results.

Agent reports add model-call count, tool execution success, expected-tool coverage, verifier support rate and known generation cost. Tool execution success is not task success; verifier support is not measured groundedness. Cost uses provider-reported tokens and your configured `INPUT_USD_PER_MILLION`/`OUTPUT_USD_PER_MILLION`; omitted prices or tokens remain unknown, not zero. Retrieval embeddings, ingestion captions and infrastructure are excluded from per-run generation estimates. Use the existing `evaluation.costs` report for broader usage. Partial/failed requests may have unreported provider charges.

## Tests and release limits

Run `..\.venv\Scripts\python.exe -m unittest discover -s tests -v` from `backend`, and `npm run build` from `frontend`. Tests use controlled model outputs and no real keys or paid requests. They validate routing, authorization, schemas, arithmetic, fail-closed verification, budgets, human-review persistence and comparison metrics; they do not establish real-world answer quality or prompt-injection immunity.

See [VERIFICATION.md](VERIFICATION.md) for executed checks and release blockers, and [AI_DEVELOPMENT.md](AI_DEVELOPMENT.md) for the coding-agent development record. The existing Chroma dependency security gate and untested Docker deployment still prevent a production-readiness claim.
