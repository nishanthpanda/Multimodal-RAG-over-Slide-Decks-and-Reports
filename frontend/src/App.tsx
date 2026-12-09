import {useState} from "react";
import ReactMarkdown from "react-markdown";

const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
type Source = {citation_id: string; source_id: string; page_number: number; modality: string; excerpt: string};
type Result = {answer: string; sources: Source[]; abstained: boolean; timings_ms: {total: number};
  run_id?: string; status?: string; rejected_draft?: string;
  verification?: {supported: boolean; reason: string};
  trace?: {agent: string; action: string; tool?: string; ok: boolean; duration_ms: number}[];
  agent_metrics?: {model_calls: number; tool_calls: number; stop_reason: string};
  review?: {decision: string; note: string; corrected_answer?: string}};
type Doc = {id: string; filename: string; status: string};

export default function App() {
  const [token, setToken] = useState("");
  const [docs, setDocs] = useState<Doc[]>([]);
  const [selected, setSelected] = useState("");
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<Result>();
  const [status, setStatus] = useState("Enter a staging access token to begin.");
  const [busy, setBusy] = useState(false);
  const [agentMode, setAgentMode] = useState(false);
  const [reviewNote, setReviewNote] = useState("");
  const [correction, setCorrection] = useState("");
  const [runs, setRuns] = useState<{id: string; status: string; created: number}[]>([]);

  async function request(path: string, options: RequestInit = {}) {
    const response = await fetch(API + path, {...options, headers: {...options.headers, Authorization: `Bearer ${token}`}});
    const body = await response.json();
    if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "Request failed");
    return body;
  }
  async function run(work: () => Promise<void>) {
    setBusy(true);
    try { await work(); } catch (error) { setStatus(error instanceof Error ? error.message : "Request failed"); }
    finally { setBusy(false); }
  }
  async function refresh() { setDocs(await request("/documents")); setRuns(await request("/agent/runs")); }
  async function waitForJob(id: string) {
    for (let attempt = 0; attempt < 600; attempt++) {
      const job = await request(`/jobs/${id}`);
      setStatus(`Document status: ${job.status}`);
      if (job.status === "failed") throw new Error(job.error ?? "Processing failed");
      if (job.status === "ready") {
        setSelected(id); setStatus(`Ready: ${job.indexed_items} evidence items indexed.`); await refresh(); return;
      }
      await new Promise(resolve => setTimeout(resolve, 5000));
    }
    throw new Error("Still queued. Refresh documents later to check progress.");
  }
  async function upload(file: File) {
    setSelected(""); setResult(undefined); setStatus("Uploading…");
    const form = new FormData(); form.append("file", file);
    const job = await request("/documents", {method: "POST", body: form});
    await waitForJob(job.document_id);
  }
  async function ask() {
    setResult(undefined); setReviewNote(""); setCorrection("");
    setStatus(agentMode ? "Researching, drafting and verifying evidence…" : "Finding evidence…");
    setResult(await request(agentMode ? "/agent/runs" : "/ask", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question, document_id: selected})}));
    setStatus(agentMode ? "Draft ready for your review." : "Answer complete.");
    await refresh();
  }
  async function review(decision: "approve" | "reject" | "correct") {
    setResult(await request(`/agent/runs/${result?.run_id}/review`, {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({decision, note: reviewNote, ...(decision === "correct" ? {corrected_answer: correction} : {})})}));
    setStatus("Review saved. The original draft is preserved."); await refresh();
  }
  async function openRun(id: string) {
    const saved = await request(`/agent/runs/${id}`);
    if (!saved.answer) {setStatus(`Run status: ${saved.status}. No completed draft available.`); return;}
    setResult(saved); setSelected(saved.document_id); setQuestion(saved.question);
    setReviewNote(""); setCorrection(""); setStatus("Saved agent run loaded.");
  }
  async function downloadPdf() {
    const response = await fetch(`${API}/documents/${selected}/download`, {headers: {Authorization: `Bearer ${token}`}});
    if (!response.ok) throw new Error("Could not download the selected PDF");
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a"); link.href = url;
    link.download = docs.find(doc => doc.id === selected)?.filename ?? "document.pdf";
    document.body.appendChild(link); link.click(); link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return <main>
    <header><p className="eyebrow">DOCUMENT INTELLIGENCE</p><h1>Ask documents that contain more than text.</h1><p>Explore prose, tables and visual evidence.</p></header>
    <section className="card">
      <label htmlFor="token">Staging access token</label>
      <input id="token" type="password" autoComplete="off" disabled={busy} value={token} onChange={e => {setToken(e.target.value); setSelected(""); setDocs([]); setRuns([]); setResult(undefined);}} />
      <p>Your token stays only in this page's memory.</p>
      <button disabled={busy || !token} onClick={() => run(refresh)}>Refresh my documents</button>
      {selected && <button disabled={busy} onClick={() => run(downloadPdf)}>Download selected PDF for review</button>}
      {docs.map(doc => <p key={doc.id}><button disabled={busy || doc.status === "failed"} onClick={() => run(async () => {setResult(undefined); await waitForJob(doc.id);})}>{doc.filename} ({doc.status})</button></p>)}
      {runs.length > 0 && <details><summary>My saved agent runs</summary>{runs.map(saved => <p key={saved.id}>
        <button disabled={busy} onClick={() => run(() => openRun(saved.id))}>{new Date(saved.created * 1000).toLocaleString()} · {saved.status}</button>
      </p>)}</details>}
    </section>
    <section className="card">
      <label className="upload">Upload a PDF<input type="file" accept="application/pdf" disabled={busy || !token} onChange={e => {const file = e.target.files?.[0]; if (file) run(() => upload(file)); e.target.value = "";}} /></label>
      <p role="status">{status}</p>
    </section>
    <section className="card"><form onSubmit={e => {e.preventDefault(); run(ask);}}>
      <label htmlFor="mode">Answer mode</label>
      <select id="mode" disabled={busy} value={agentMode ? "agent" : "baseline"} onChange={e => setAgentMode(e.target.value === "agent")}>
        <option value="baseline">Standard retrieval</option><option value="agent">Agents with human review</option>
      </select>
      {agentMode && <p>Agents choose document tools, draft an answer and check its evidence. This uses multiple model requests.</p>}
      <label htmlFor="question">Question</label><textarea id="question" maxLength={2000} value={question} onChange={e => setQuestion(e.target.value)} placeholder="Does Figure 3 support the conclusion?" />
      <button disabled={busy || !selected || question.trim().length < 3}>Analyze document</button>
    </form></section>
    {result && <section className="answer"><h2>Answer</h2><p>{(result.timings_ms.total / 1000).toFixed(1)} seconds {result.abstained ? "· Insufficient evidence" : ""}</p>
      <div className="markdown"><ReactMarkdown skipHtml components={{img: () => null}}>{result.answer}</ReactMarkdown></div>
      {result.run_id && <>
        <h2>Evidence review</h2><p>Status: {result.status}. Model verification is advisory; inspect the original PDF before approving.</p>
        <p>{result.verification?.supported ? "Verifier found support: " : "Verifier did not confirm support: "}{result.verification?.reason}</p>
        {result.rejected_draft && <details><summary>Draft rejected by the verifier (may contain errors)</summary>
          <ReactMarkdown skipHtml components={{img: () => null}}>{result.rejected_draft}</ReactMarkdown></details>}
        <details><summary>Agent activity · {result.agent_metrics?.model_calls} model calls · {result.agent_metrics?.tool_calls} tool calls</summary>
          <ol>{result.trace?.map((event, index) => <li key={index}>{event.agent} · {event.tool ?? event.action} · {event.ok ? "completed" : "failed"} · {(event.duration_ms / 1000).toFixed(1)}s</li>)}</ol>
          <p>Stop reason: {result.agent_metrics?.stop_reason}</p>
        </details>
        {result.status === "awaiting_review" && <div>
          <label htmlFor="review-note">Review notes</label><textarea id="review-note" maxLength={2000} value={reviewNote} onChange={e => setReviewNote(e.target.value)} />
          <label htmlFor="correction">Your corrected answer (required for a correction)</label><textarea id="correction" maxLength={8000} value={correction} onChange={e => setCorrection(e.target.value)} />
          <p>Submitting a review records a final decision for this run.</p>
          <button disabled={busy} onClick={() => run(() => review("approve"))}>Approve displayed answer</button>{" "}
          <button disabled={busy} onClick={() => run(() => review("reject"))}>Reject</button>{" "}
          <button disabled={busy || !correction.trim()} onClick={() => run(() => review("correct"))}>Save correction</button>
        </div>}
        {result.review && <div><p>Human decision: {result.review.decision}</p><p>{result.review.note}</p>
          {result.review.corrected_answer && <><h3>Human-authored correction</h3><ReactMarkdown skipHtml components={{img: () => null}}>{result.review.corrected_answer}</ReactMarkdown></>}
        </div>}
      </>}
      <h2>Retrieved evidence</h2><div className="sources">{result.sources.map(source => <article key={source.citation_id}>
        <span>[{source.citation_id}] {source.modality} · page {source.page_number}</span>
        <div className="markdown"><ReactMarkdown skipHtml components={{img: () => null}}>{source.excerpt}</ReactMarkdown></div>
      </article>)}</div>
    </section>}
  </main>;
}
