# RAG Ingestion Issues & Fixes

## 1. `lifespan` Startup Ordering & Stale Retriever
* **Symptom:** `rag_documents` received rows in PostgreSQL, or startup failed before docs were indexed, while `app.state.retriever` stayed empty (`{}`) or out of sync.
* **Cause:** `_create_retriever()` ran before `init_db_schema()` and `ingest_docs_folder()`, and `refresh_from_db()` was not called after ingestion completed.
* **Fix:** Run `init_db_schema()` first, run `ingest_docs_folder()` second, and create or refresh `app.state.retriever` afterward.

## 2. Silent / Missing Startup Logs
* **Symptom:** No ingestion log lines appeared in Uvicorn terminal output even when WatchFiles detected changes.
* **Cause:** `docs_ingestor.py` had `from venv import logger` instead of `logging.getLogger(...)`, and Python's root logger defaults to `WARNING` while Uvicorn manages its own loggers.
* **Fix:** Use `logging.getLogger("uvicorn.error")` (or configure logging at `INFO`) and emit log statements before embedding, before database upsert, and after commit.

## 3. Missing `docs/` Folder & Path/Environment Mismatch
* **Symptom:** `collect_doc_rows()` returned `[]` and `ingest_docs_folder()` returned `0` immediately.
* **Cause:** The repository root lacked a `docs/` directory (`src/notes` existed instead) and `RAG_DOCS_DIR` pointed to a path that did not exist yet.
* **Fix:** Ensure `RAG_DOCS_DIR` in `.env` points to an existing folder containing the target documentation files (for example, `./docs`).

## 4. PostgreSQL `DataError` on NUL (`0x00`) Bytes
* **Symptom:** `psycopg.DataError: PostgreSQL text fields cannot contain NUL (0x00) bytes` during `cur.executemany(...)`.
* **Cause:** Ingested strings contained `\x00` bytes, which PostgreSQL `text` and `jsonb` columns reject.
* **Fix:** Strip `\x00` (and `\u0000` in serialized JSON) from `doc_id`, `title`, `content`, and `metadata` before executing the insert.

## 5. `NotNullViolation` on `created_at` During Raw `psycopg` Insert
* **Symptom:** `psycopg.errors.NotNullViolation: null value in column "created_at" of relation "rag_documents" violates not-null constraint`.
* **Cause:** The raw SQL `INSERT` omitted `created_at`, so SQLAlchemy Python-side defaults did not run and `NULL` was sent.
* **Fix:** Include `created_at` explicitly in the `INSERT` statement and pass `datetime.now(timezone.utc)` in each payload tuple.

## 6. Raw PDF Binary/Syntax Ingested Instead of Extracted Text
* **Symptom:** `/rag/qa-ask` matched `.pdf` chunks (such as `compliance_responsibilities.pdf`) but answered that the documents lacked information; inspecting `content` showed binary/PDF stream characters (`%PDF-1.5`, compressed streams).
* **Cause:** `.pdf` files were read via `path.read_text(encoding="utf-8", errors="ignore")` rather than extracting text from PDF pages.
* **Fix:** Extract text page-by-page using a PDF reader such as `pypdf.PdfReader` (`page.extract_text()`) for `.pdf` files, purge existing binary `folder_docs` rows from `rag_documents`, and re-ingest so clean text chunks and embeddings are stored.