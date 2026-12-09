# Verification record — 9 December 2026

## Passed locally

- 54 Python unit/integration tests, including two-user isolation across documents, jobs, downloads and usage; malformed/oversized uploads; signed OIDC expiry/audience/issuer checks; atomic quotas; job claims; citation-ID validation; missing figures; cross-page figure/summary retrieval; stable evidence IDs; table structure; empty-text images; and evidence beyond the UI excerpt limit.
- An integration test uploads a real generated PDF, runs the worker pipeline, indexes into a real ephemeral Chroma collection, queries through the API, validates a citation and checks recorded token usage. The extractor, embedding function and generation model are controlled test doubles: this validates plumbing, not real OCR/LLM accuracy.
- React TypeScript/Vite production build.
- Python dependency consistency (`pip check`).
- Frontend production dependency audit: zero reported vulnerabilities at audit time.
- Compose YAML parsing and service/volume structure inspection (not Docker validation).
- Generated 5 synthetic PDFs and 60 cases split by document into development and test sets. These are not human-verified real-world benchmarks.

## Agent workflow addition — local checks

The latest run passed 54 tests (23 added for agents, collaboration and evaluation), followed by a successful React TypeScript/Vite build. No new dependencies were installed for this addition.

- Native tool schema conversion and offline schema binding with both installed Groq and Gemini LangChain clients.
- Controlled-model researcher → analyst → verifier handoffs, real ToolMessage results, citation preservation and abstention when verification is missing, malformed or references unknown citations.
- Unknown tools, invalid arguments, attempted owner overrides, foreign retrieval results, missing figures, context limits, tool-call caps, deadline checks and budget failure without retries.
- Evidence-linked percentage-change arithmetic; unknown versus token-derived generation cost estimates.
- Owner isolation for saved runs and reviews, durable corrections preserving original drafts, invalid reviews, and concurrent review submissions allowing only one winner.
- Paired baseline/agent report validation and agent metrics kept separate from unmeasured human correctness/groundedness.

These tests use model doubles; the prompt-injection test checks message-role separation and controlled abstention, not resistance of a live model. Provider-specific native-tool/image requests, human benchmarks, UI interaction testing in a browser, and end-to-end Docker execution have not been performed. [AGENTIC.md](AGENTIC.md) documents usage and the live evaluation procedure.

## Dependency security gate — FAILED

`pip-audit` found four distinct advisories in installed `chromadb==1.5.9` (one ID was duplicated in the tool output):

- PYSEC-2026-311
- PYSEC-2026-3813
- PYSEC-2026-3814
- PYSEC-2026-3815

The audit did not list fixed versions. A local spaCy model package, `en-core-web-sm`, was not auditable through PyPI. The Compose Chroma service has no host-published port, but network isolation is not a substitute for a patched dependency. No advisory has been ignored in CI. Public release is blocked pending a verified fix or reviewed replacement. See the [upstream issue](https://github.com/chroma-core/chroma/issues/7909) and [advisory](https://osv.dev/vulnerability/PYSEC-2026-311).

## Not executed / not claimed

- Docker build/start, PostgreSQL integration, cross-container Chroma behavior, backup restoration, or rollback rehearsal: Docker is not installed in this workspace.
- Real provider/OCR benchmark runs, human-reviewed correctness/groundedness, live prompt-injection attack success, p95 under production load, and real inference cost: no scores have been fabricated. Use the opt-in evaluation scripts and fill reviewer labels.
- Hosted login flow, cloud secret manager, HTTPS ingress, object storage, monitoring alerts, and public deployment: deployment target was explicitly limited to Docker Compose staging with cloud/login to be chosen later.
- Complete transitive Linux dependency lock and image digest pinning. Direct Python constraints and the npm lockfile are provided; CI resolves and audits the Linux environment.

## Data and compatibility

Existing API keys, PDFs and previous Chroma collections were preserved. New documents require authentication and are stored with verified ownership. Old collections are intentionally not accessible through the new owner-scoped API. Re-upload a PDF after obtaining a staging token. Ingestion now requires the separate worker process.
