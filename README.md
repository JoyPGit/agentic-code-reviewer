# Agentic Code Reviewer

FastAPI service and LangGraph orchestration for pull-request (PR) code reviews with Human-in-the-Loop (HITL) approval and durable PostgreSQL checkpointing (`AsyncPostgresSaver`).

## Setup Overview

- **Database (`acr-postgres`):** Runs in Docker using `pgvector` on port `5433` with persistent volume `acr_pgdata`.
- **API Server:** Runs locally on your machine with `uvicorn` and connects to PostgreSQL at `localhost:5433`.

## 1. Run PostgreSQL (`pgvector`) in Docker

Check if `acr-postgres` already exists or is running:

```bash
docker ps -a --filter "name=acr-postgres"
```

- **Start an existing container:**
  ```bash
  docker start acr-postgres
  ```

- **Or create and start a new `pgvector` container:**
  ```bash
  docker run -d \
    --name acr-postgres \
    -e POSTGRES_USER=acr_user \
    -e POSTGRES_PASSWORD=acr_pass \
    -e POSTGRES_DB=acr_db \
    -p 5433:5432 \
    -v acr_pgdata:/var/lib/postgresql/data \
    pgvector/pgvector:pg16
  ```

## 2. Configure Environment Variables

Load your environment variables from `~/.zshrc` or `.env` (for example `DATABASE_URL` and `OPENAI_API_KEY`):

```bash
source ~/.zshrc
```

If using a `.env` file in the project root, ensure it defines:

```env
DATABASE_URL=postgresql://acr_user:acr_pass@localhost:5433/acr_db
OPENAI_API_KEY=your-openai-api-key
```

## 3. Run the FastAPI Server Locally

Start the development server from the repository root:

```bash
uv run uvicorn agentic_code_reviewer.api.app:app --reload --port 8000 --env-file .env
```

## 4. Verify Endpoints

```bash
# Health check
curl http://localhost:8000/health

# Start a review (pauses at approval gate if required)
curl -X POST http://localhost:8000/reviews \
  -H "Content-Type: application/json" \
  -d '{
    "pr_id": "PR-101",
    "code_snippet": "SECRET_KEY = \"super-secret-value\"\nprint(data)"
  }'

# Resume a paused review thread
curl -X POST http://localhost:8000/reviews/resume \
  -H "Content-Type: application/json" \
  -d '{
    "thread_id": "PR-101",
    "approved": true
  }'
```