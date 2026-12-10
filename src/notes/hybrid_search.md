# Hybrid Search Across RAG, PR Review & MCP Server

All three paths—**RAG (`/rag/ask`)**, **PR Review (`/reviews` & LangGraph)**, and **MCP Server (documentation tools)**—share `HybridRetriever` so ranking math (BM25 + `pgvector` dense cosine similarity fused via Reciprocal Rank Fusion + relevance abstention) stays consistent. They differ in **how queries are formed**, **what `top_k` / `metadata_filter` values are passed**, **how abstention is handled**, and **how chunks are consumed**.

---

## Comparison Overview

| Aspect | RAG Q&A (`POST /rag/ask`) | PR Review (`POST /reviews` & Graph) | MCP Server (Doc Tools) |
| :--- | :--- | :--- | :--- |
| **Query Source** | Explicit `payload.question` from client | Optional `payload.query` (or PR diff/rule/security query) | Tool parameters passed by MCP client/agent |
| **`top_k` & Filter** | Forwarded from `AskDocsRequest` (`top_k`, `metadata_filter`) | Focused limit & scope filter (e.g., rules, architecture, security) | Tuned for compact tool payloads over MCP |
| **Abstention Handling** | Short-circuits early (`abstained=True`, skips answer LLM call) | Keeps `retrieved_docs` empty (`[]`); review graph still runs | Returns empty / no-match response cleanly to caller |
| **Downstream Consumer** | `_synthesize_answer(...)` + `AskDocsResponse` citations | Graph state (`retrieved_docs` / context) for review/security nodes | Structured MCP tool output |

---

## 1. RAG Q&A (`POST /rag/ask`)

### Search Behavior
* **Query:** Uses `payload.question` directly.
* **Parameters:** Passes `top_k=payload.top_k` and `metadata_filter=payload.metadata_filter` straight to `HybridRetriever.retrieve(...)`.
* **Execution:** Runs retrieval off the event loop (`asyncio.to_thread` with `asyncio.timeout`).

### Abstention & Consumption
* If `abstained` is `True` or no chunks match, returns `abstained=True`, `sources=[]`, and a fallback message **without calling the chat completion model**.
* Otherwise formats chunks as `[Source N]` context blocks, synthesizes a grounded answer, and maps chunks into `SourceChunk` DTOs.

---

## 2. PR Review (`POST /reviews` & LangGraph)

### Search Behavior
* **Query:** Optional `payload.query` (when provided and non-empty).
* **Parameters:** Uses a focused `top_k` and optional `metadata_filter` tailored to code review