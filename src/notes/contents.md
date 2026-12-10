# Agentic Code Reviewer — Architecture & Flow Notes (`NOTES.md`)

A practical reference covering each flow, which components talk to which, and async/DB/LangGraph quirks to keep in mind.

---

## 1. App Startup & Lifespan (`../agentic_code_reviewer/api/app.py`)

### Flow
1. `load_dotenv()` runs at the very top before LangGraph / OpenAI / config imports.
2. FastAPI enters `lifespan(app)`:
   - Opens `AsyncPostgresSaver.from_conn_string(DATABASE_URL)` as an async context manager.
   - Runs `await checkpointer.setup()` (idempotent checkpoint table creation).
   - Builds the HITL review graph via `build_review_graph(checkpointer=checkpointer)` and stores it on `app.state.review_graph`.
   - Optionally runs `ingest_docs_folder(...)` inside `asyncio.to_thread(...)` when `INGEST_DOCS_ON_STARTUP=true` and stores the chunk count on `app.state.startup_ingested_chunks`.
   - Yields to serve requests; exits cleanly on shutdown.
3. Registers routers (`review_router.router`, `rag_router.router`) and exposes `GET /health`.

### Components Involved
- `../agentic_code_reviewer/api/app.py` (`lifespan`, `configure_app`, `/health`)
- `langgraph.checkpoint.postgres.aio.AsyncPostgresSaver`
- `../agentic_code_reviewer/graphs/hitl_review.py` (`build_review_graph`)
- `../agentic_code_reviewer/rag/docs_ingestor.py` (`ingest_docs_folder`)

### Quirks & Gotchas
- **Single `lifespan` only:** Defining `@asynccontextmanager async def lifespan` twice overwrites the first one and skips `AsyncPostgresSaver` setup.
- **`configure_app(...)` vs `lifespan`:** `configure_app` lets tests or custom callers inject `review_graph` and `retriever` directly onto `app.state`. Make sure `app.state.retriever` is initialized in `lifespan` (or via `configure_app`) before calling `/rag/ask`.
- **Worker count & restarts:** Startup ingestion runs per process—if you run multiple workers or restart often with `--reload`, gate ingestion with content hashes so unchanged docs do not re-embed.

---

## 2. PR Review with LangGraph & `POST /reviews` (`review_router.py` + `../agentic_code_reviewer/graphs/hitl_review.py`)

### Flow
1. Client sends `POST /reviews` with `ReviewRequestDTO` (`pr_id`, `code_snippet`, optional `query`).
2. Router gets `review_graph` from `request.app.state` (returns `503` if uninitialized) and optionally checks `request.app.state.retriever`.
3. If `payload.query` is non-empty and `retriever` is present:
   - Calls retrieval (non-blocking via `asyncio.to_thread` / `asyncio.timeout` once wired).
   - If not `abstained`, collects matched document IDs into `retrieved_docs`.
4. Builds `config = {"configurable": {"thread_id": payload.pr_id}}` and `initial_state` (`PRReviewState`).
5. Calls `await graph.ainvoke(initial_state, config=config)`.
6. Checks `result.get("__interrupt__")`:
   - If interrupted for human approval, formats payload with `jsonable_encoder` and returns `status="awaiting_approval"`.
   - Otherwise returns `status=result.get("status", "pending")` along with `findings` and `retrieved_docs`.

### Components Involved
- `../agentic_code_reviewer/api/routers/review_router.py` (`create_review`, `_get_review_graph`, `_format_interrupt_payload`)
- `../agentic_code_reviewer/dto/reviews.py` (`ReviewRequest`, `ReviewResponse`)
- `../agentic_code_reviewer/models/state.py` (`PRReviewState` / `ReviewState`)
- `../agentic_code_reviewer/graphs/hitl_review.py` (`build_review_graph`, review + security nodes + `interrupt()`)
- `../agentic_code_reviewer/rag/hybrid_retriever.py` (`HybridRetriever`)

### Quirks & Gotchas
- **Async checkpointer requires async methods:** Because `lifespan` uses `AsyncPostgresSaver`, you must use `await graph.ainvoke(...)` and `await graph.aget_state(...)` inside `async def` routes—never synchronous `.invoke(...)` or `.get_state(...)` against an async saver.
- **Sync retriever inside `async def`:** `retriever.retrieve(...)` is synchronous I/O (embedding + Postgres query). Run it via `asyncio.to_thread(...)` with `asyncio.timeout(...)` so it does not stall the event loop, and handle empty/abstained results explicitly.
- **Attribute alignment:** Match `RetrievalOutcome` fields (`.chunks` vs `.documents`) and `RetrievedChunk` attributes (`.doc_id` vs `.id`) consistently across routers and retrievers.

---

## 3. HITL Resume Flow (`POST /reviews/resume`)

### Flow
1. Client sends `POST /reviews/resume` with `ResumeRequestDTO` (`thread_id`, `approved: bool`).
2. Router resolves `graph` and builds `config = {"configurable": {"thread_id": payload.thread_id}}`.
3. Fetches current checkpoint state via `snapshot = await graph.aget_state(config)`.
4. If `snapshot is None` or `not snapshot.next`, raises `409 Conflict` (`No interrupted review found for this thread.`).
5. Resumes execution with `await graph.ainvoke(Command(resume={"approved": payload.approved}), config=config)`.
6. Checks for any new `__interrupt__` and returns `ReviewResponse` (`awaiting_approval` or final/next graph status).

### Components Involved
- `../agentic_code_reviewer/api/routers/review_router.py` (`resume_review`)
- `../agentic_code_reviewer/dto/reviews.py` (`ResumeRequest`, `ReviewResponse`)
- `langgraph.types.Command`
- `AsyncPostgresSaver` (`aget_state` + checkpoint replay on `ainvoke`)

### Quirks & Gotchas
- **Use `await graph.aget_state(config)`:** Checking `snapshot.next` tells you whether the graph is actually paused at a node/interrupt; calling `ainvoke(Command(resume=...))` on a non-paused or unknown `thread_id` will fail or misbehave.
- **`thread_id` maps to `pr_id`:** `create_review` uses `payload.pr_id` as `configurable.thread_id`, so `resume_review` must pass that same ID as `payload.thread_id`.
- **Durable recovery:** Because checkpoints live in Postgres (`acr_db`), resume works across requests and server restarts as long as `checkpointer.setup()` ran.

---

## 4. Hybrid Search & Q&A (`HybridRetriever` + `POST /rag/ask`)

### Flow
1. **Retrieval (`HybridRetriever`):**
   - Embeds the query with `text-embedding-3-small` (`1536` dimensions).
   - Runs dense similarity search (`pgvector` cosine distance `<=>` on `rag_documents.embedding`) and lexical search (BM25 / full-text ranking), applying optional `metadata_filter`.
   - Fuses ranked lists via Reciprocal Rank Fusion (RRF).
   - Evaluates relevance scores against an abstention threshold: if below threshold or no matches, returns `abstained=True` with empty results.
2. **Answering (`POST /rag/ask`):**
   - Validates `AskDocsRequest` (`question`, `top_k`, `metadata_filter`).
   - Calls `retriever.retrieve(...)` off the event loop (`asyncio.to_thread`).
   - If `abstained` or empty, returns `abstained=True` and a fallback message without calling the chat LLM.
   - Otherwise formats retrieved chunks as `[Source 1]`, `[Source 2]`, etc., calls the chat model with strict context-only grounding instructions, and returns `answer` + `sources` citations.

### Components Involved
- `../agentic_code_reviewer/rag/hybrid_retriever.py` (`HybridRetriever`)
- `../agentic_code_reviewer/models/rag.py` (`RetrievedChunk`, `RetrievalOutcome`, `GroundedAnswer`)
- `../agentic_code_reviewer/db/entities.py` (`RagDocumentEntity`)
- `../agentic_code_reviewer/api/routers/rag_router.py` (`ask_docs`, `_synthesize_answer`)
- `../agentic_code_reviewer/dto/rag.py` (`AskDocsRequest`, `AskDocsResponse`, `SourceChunk`)

### Quirks & Gotchas
- **Abstain before LLM generation:** Never pass empty or low-confidence retrieval results to the answer LLM expecting it to reliably say "I don't know"—short-circuit on `abstained=True` at the retrieval layer.
- **Vector dimension lock-in:** `RagDocumentEntity.embedding` uses `Vector(1536)` matching `text-embedding-3-small`. Changing embedding models requires matching dimensions and re-indexing.

---

## 5. Image-to-Blueprint Flow (`POST /rag/structure-from-images`)

### Flow
1. Client posts multipart `files` (PNG, JPEG, WebP), optional `prompt_context`, and `index_into_rag` (`bool`, default `True`) to `/rag/structure-from-images`.
2. Router validates file presence, MIME type (`ALLOWED_IMAGE_TYPES`), non-empty bytes, and size (`<= 10 MB` per file), reading bytes asynchronously via `await upload.read()`.
3. Wraps each upload in `UploadedImage(filename, mime_type, data)` and calls `generate_project_blueprint(uploaded, prompt_context)` via `asyncio.to_thread(...)`.
4. If `index_into_rag` is `True`, calls `index_blueprint_in_pgvector(blueprint)` via `asyncio.to_thread(...)` so generated architecture/file chunks become searchable in `rag_documents`.
5. Returns `StructureFromImagesResponse` (`project_name`, `summary`, `tree`, `files`, `architecture_notes`, `indexed_chunks`).

### Components Involved
- `../agentic_code_reviewer/api/routers/rag_router.py` (`structure_from_images`,