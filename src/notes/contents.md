Here is the complete, updated `src/notes/contents.md` (or `NOTES.md`) reflecting your current folder structure (`api/routers/image_router.py`, `db/session.py`, `db/entities.py`, `schemas/reviews.py`, `schemas/rag.py`, `schemas/image.py`), the `batch_hash` vision cache, pre-LLM RAG retrieval, and SQLAlchemy 2.0 `pgvector` upserts:

```markdown
# Agentic Code Reviewer — Architecture & Flow Notes

A practical reference covering each flow, which components talk to which, and async/DB/LangGraph quirks to keep in mind.

---

## 1. App Startup & Lifespan (`../agentic_code_reviewer/api/app.py`)

### Flow
1. `load_dotenv()` runs at the very top before LangGraph / OpenAI / config imports.
2. FastAPI enters `lifespan(app)`:
   - Opens `AsyncPostgresSaver.from_conn_string(DATABASE_URL)` as an async context manager.
   - Runs `await checkpointer.setup()` (idempotent checkpoint table creation).
   - Builds the HITL review graph via `build_review_graph(checkpointer=checkpointer)` and stores it on `app.state.review_graph`.
   - Initializes `HybridRetriever` on `app.state.retriever`.
   - Optionally runs `ingest_docs_folder(...)` inside `asyncio.to_thread(...)` when `INGEST_DOCS_ON_STARTUP=true` and stores the chunk count on `app.state.startup_ingested_chunks`.
   - Yields to serve requests; disposes SQLAlchemy `engine.dispose()` and exits cleanly on shutdown.
3. Registers routers (`review_router.router`, `rag_router.router`, `image_router.router`) and exposes `GET /health`.

### Components Involved
- `../agentic_code_reviewer/api/app.py` (`lifespan`, `configure_app`, `/health`)
- `../agentic_code_reviewer/db/session.py` (`engine`, `SessionLocal`, `get_db`, `session_scope`)
- `langgraph.checkpoint.postgres.aio.AsyncPostgresSaver`
- `../agentic_code_reviewer/graphs/hitl_review.py` (`build_review_graph`)
- `../agentic_code_reviewer/rag/docs_ingestor.py` (`ingest_docs_folder`)

### Quirks & Gotchas
- **Single `lifespan` only:** Defining `@asynccontextmanager async def lifespan` twice overwrites the first one and skips `AsyncPostgresSaver` setup.
- **`configure_app(...)` vs `lifespan`:** `configure_app` lets tests or custom callers inject `review_graph` and `retriever` directly onto `app.state`. Ensure `app.state.retriever` is initialized in `lifespan` (or via `configure_app`) before calling `/rag/ask` or `/image/structure-from-images`.
- **Worker count & restarts:** Startup ingestion runs per process—if you run multiple workers or restart often with `--reload`, gate ingestion with content hashes so unchanged docs do not re-embed.

---

## 2. PR Review with LangGraph & `POST /reviews` (`review_router.py` + `../agentic_code_reviewer/graphs/hitl_review.py`)

### Flow
1. Client sends `POST /reviews` with `ReviewRequest` (`pr_id`, `code_snippet`, optional `query`).
2. Router gets `review_graph` from `request.app.state` (returns `503` if uninitialized) and optionally checks `request.app.state.retriever`.
3. If `payload.query` is non-empty and `retriever` is present:
   - Calls retrieval (non-blocking via `asyncio.to_thread` / `asyncio.timeout`).
   - If not `abstained`, collects matched document IDs into `retrieved_docs`.
4. Builds `config = {"configurable": {"thread_id": payload.pr_id}}` and `initial_state` (`PRReviewState`).
5. Calls `await graph.ainvoke(initial_state, config=config)`.
6. Checks `result.get("__interrupt__")`:
   - If interrupted for human approval, formats payload with `jsonable_encoder` and returns `status="awaiting_approval"`.
   - Otherwise returns `status=result.get("status", "pending")` along with `findings` and `retrieved_docs`.

### Components Involved
- `../agentic_code_reviewer/api/routers/review_router.py` (`create_review`, `_get_review_graph`, `_format_interrupt_payload`)
- `../agentic_code_reviewer/schemas/reviews.py` (`ReviewRequest`, `ReviewResponse`)
- `../agentic_code_reviewer/models/state.py` (`PRReviewState` / `ReviewState`)
- `../agentic_code_reviewer/graphs/hitl_review.py` (`build_review_graph`, review + security nodes + `interrupt()`)
- `../agentic_code_reviewer/rag/hybrid_retriever.py` (`HybridRetriever`)

### Quirks & Gotchas
- **Async checkpointer requires async methods:** Because `lifespan` uses `AsyncPostgresSaver`, always use `await graph.ainvoke(...)` and `await graph.aget_state(...)` inside `async def` routes—never synchronous `.invoke(...)` or `.get_state(...)` against an async saver.
- **Sync retriever inside `async def`:** `retriever.retrieve(...)` is synchronous I/O (embedding + Postgres query). Run it via `asyncio.to_thread(...)` with `asyncio.timeout(...)` so it does not stall the event loop, and handle empty/abstained results explicitly.
- **Attribute alignment:** Match `RetrievalOutcome` fields (`.chunks` vs `.documents`) and `RetrievedChunk` attributes (`.doc_id` vs `.id`) consistently across routers and retrievers.

---

## 3. HITL Resume Flow (`POST /reviews/resume`)

### Flow
1. Client sends `POST /reviews/resume` with `ResumeRequest` (`thread_id`, `approved: bool`).
2. Router resolves `graph` and builds `config = {"configurable": {"thread_id": payload.thread_id}}`.
3. Fetches current checkpoint state via `snapshot = await graph.aget_state(config)`.
4. If `snapshot is None` or `not snapshot.next`, raises `409 Conflict` (`No interrupted review found for this thread.`).
5. Resumes execution with `await graph.ainvoke(Command(resume={"approved": payload.approved}), config=config)`.
6. Checks for any new `__interrupt__` and returns `ReviewResponse` (`awaiting_approval` or final/next graph status).

### Components Involved
- `../agentic_code_reviewer/api/routers/review_router.py` (`resume_review`)
- `../agentic_code_reviewer/schemas/reviews.py` (`ResumeRequest`, `ReviewResponse`)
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
- `../agentic_code_reviewer/schemas/rag.py` (`AskDocsRequest`, `AskDocsResponse`, `SourceChunk`)

### Quirks & Gotchas
- **Abstain before LLM generation:** Never pass empty or low-confidence retrieval results to the answer LLM expecting it to reliably say "I don't know"—short-circuit on `abstained=True` at the retrieval layer.
- **Vector dimension lock-in:** `RagDocumentEntity.embedding` uses `Vector(1536)` matching `text-embedding-3-small`. Changing embedding models requires matching dimensions and re-indexing.

---

## 5. Image-to-Blueprint Flow (`POST /image/structure-from-images`)

### Flow
1. Client posts multipart `files` (PNG, JPEG, WebP), optional `prompt_context`, and `index_into_rag` (`bool`, default `True`) to `POST /image/structure-from-images`.
2. Router validates file presence, MIME type (`ALLOWED_IMAGE_TYPES`), non-empty bytes, and size (`less than or equal to 10 MB` per file), reading bytes asynchronously via `await upload.read()`.
3. Wraps each upload in `UploadedImage(filename, mime_type, data)` and offloads `_resolve_or_generate_blueprint` to a worker thread (`asyncio.to_thread(...)`) using a fresh `SessionLocal()` context:
   - Computes an order-independent SHA-256 `batch_hash` over sorted image byte hashes + normalized `prompt_context`.
   - **Cache Hit:** Queries `uploaded_vision_files`; if found, returns the stored `ProjectBlueprint` immediately (skipping RAG retrieval, vision LLM generation, and re-indexing).
   - **Cache Miss:** Optionally queries `HybridRetriever` (`top_k=3`) using `prompt_context` + filenames so similar existing blueprints/docs guide naming and architecture consistency.
   - Calls the vision model via OpenAI `.parse(..., response_format=ProjectBlueprint)` and persists the entry in `uploaded_vision_files`.
4. On a cache miss when `index_into_rag=True`, converts the blueprint into `overview_and_tree`, `file_specifications`, and `architecture_notes` chunks, embeds them with `text-embedding-3-small`, and upserts them into `rag_documents` via SQLAlchemy `postgresql.insert(...).on_conflict_do_update(...)`.
5. Returns `StructureFromImagesResponse` (`project_name`, `summary`, `tree`, `files`, `architecture_notes`, `indexed_chunks`).

### Components Involved
- `../agentic_code_reviewer/api/routers/image_router.py` (`structure_from_images`, `_resolve_or_generate_blueprint`)
- `../agentic_code_reviewer/image/vision_structure.py` (`compute_vision_batch_hash`, `get_cached_blueprint`, `save_cached_blueprint`, `generate_project_blueprint`, `blueprint_to_chunks`, `index_blueprint_in_pgvector`)
- `../agentic_code_reviewer/db/session.py` (`SessionLocal`, `session_scope`, `get_db`)
- `../agentic_code_reviewer/db/entities.py` (`UploadedVisionFileEntity`, `RagDocumentEntity`)
- `../agentic_code_reviewer/schemas/image.py` (`UploadedImage`, `ProjectBlueprint`)
- `../agentic_code_reviewer/schemas/rag.py` (`StructureFromImagesResponse`)

### Quirks & Gotchas
- **Dedicated `/image` prefix:** Moved out of `rag_router.py` into `api/routers/image_router.py` under `/image/structure-from-images`—verify `image_router.router` is registered in `api/app.py`.
- **Cache hit returns `indexed_chunks=0`:** Because cached blueprints skip `index_blueprint_in_pgvector` when `cache_hit=True`, repeated identical uploads return `0` newly indexed chunks rather than re-embedding existing data.
- **Thread-local SQLAlchemy sessions:** Never pass a request-scoped `Session` across threads; open and close `SessionLocal()` or `session_scope()` inside the worker function executed by `asyncio.to_thread(...)`.
- **`metadata_` vs `metadata` column mapping:** When upserting into `RagDocumentEntity` via `postgresql.insert`, use the Python attribute name `metadata_` in `.values(...)` and `stmt.excluded.metadata_` in `on_conflict_do_update(...)`.
- **Concurrent identical uploads:** `db.merge()` works for single-row cache writes, but under simultaneous identical requests an atomic `INSERT ... ON CONFLICT (batch_hash) DO UPDATE` prevents unique-constraint race errors.

---

## 6. Document Ingestion Pipeline (`../agentic_code_reviewer/rag/docs_ingestor.py`)

### Flow
1. Scans target repository/docs folders (`.md`, `.py`, architecture docs) and splits files into bounded chunks with source path and section metadata.
2. Computes deterministic chunk IDs (`path` + `section` + content hash) so unchanged chunks overwrite cleanly without duplicates.
3. Batch-embeds chunk texts via `text-embedding-3-small` (`1536` dimensions).
4. Upserts `(id, title, content, metadata, embedding)` into `rag_documents` using SQLAlchemy `postgresql.insert(RagDocumentEntity).on_conflict_do_update(...)` inside `with session_scope() as db:`.

### Components Involved
- `../agentic_code_reviewer/rag/docs_ingestor.py` (`ingest_docs_folder`, chunking & batch embedding helpers)
- `../agentic_code_reviewer/api/routers/rag_router.py` (manual `/rag/ingest` trigger, if exposed)
- `../agentic_code_reviewer/db/entities.py` (`RagDocumentEntity`)
- `../agentic_code_reviewer/db/session.py` (`session_scope`)

### Quirks & Gotchas
- **Share the `RagDocumentEntity` upsert helper:** Keep a single SQLAlchemy `postgresql.insert(RagDocumentEntity).on_conflict_do_update(...)` function used by both `docs_ingestor.py` and `vision_structure.py` so metadata schema and conflict keys stay consistent.
- **Keep ingestion off the event loop:** When invoked from `lifespan` or an `async def` FastAPI endpoint, wrap the synchronous ingestion call in `asyncio.to_thread(...)`.

```