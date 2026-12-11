import asyncio
import os

from fastapi import APIRouter, HTTPException, Request, status
from openai import OpenAI

from agentic_code_reviewer.rag.hybrid_retriever import Document, HybridRetriever
from agentic_code_reviewer.schemas.rag import AskDocsResponse, QaAskRequest, SourceChunk

ANSWER_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
REQUEST_TIMEOUT_S = float(os.getenv("RAG_REQUEST_TIMEOUT_S", "20.0"))

router = APIRouter(prefix="/rag", tags=["rag"])
_openai_client: OpenAI | None = None


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client


def _doc_matches_folder_docs(doc: Document, docs_prefix: str | None) -> bool:
    meta = dict(doc.metadata or {})
    if meta.get("source") != "folder_docs":
        return False
    if docs_prefix:
        file_path = str(meta.get("file_path") or "")
        return file_path.startswith(docs_prefix.lstrip("./"))
    return True


def _synthesize_qa_answer(question: str, docs: list[Document], client: OpenAI) -> str:
    context_blocks = "\n\n".join(
        f"[Source {idx + 1}: {d.metadata.get('title') or d.metadata.get('file_path') or d.id}]\n{d.text}"
        for idx, d in enumerate(docs)
    )
    resp = client.chat.completions.create(
        model=ANSWER_MODEL,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question using ONLY the provided documentation chunks from the docs folder. "
                    "If the context does not contain enough information to answer reliably, "
                    "explicitly state that the ingested docs do not contain enough information."
                ),
            },
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nIngested Docs Context:\n{context_blocks}",
            },
        ],
    )
    return (resp.choices[0].message.content or "").strip()


async def _run_scoped_rag(
    request: Request,
    payload: QaAskRequest,
    *,
    require_folder_docs: bool = True,
) -> AskDocsResponse:
    retriever: HybridRetriever | None = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retriever is not initialized.",
        )

    if require_folder_docs:
        scoped_docs = [
            doc
            for doc in retriever.documents.values()
            if _doc_matches_folder_docs(doc, payload.docs_prefix)
        ]
        if not scoped_docs:
            return AskDocsResponse(
                question=payload.question,
                answer="No ingested documentation chunks from the docs folder were found to answer this question.",
                abstained=True,
                sources=[],
            )
        target_retriever = HybridRetriever(
            documents=scoped_docs,
            dense_search=retriever.dense_search,
            top_k=payload.top_k,
            rrf_k=retriever.rrf_k,
            bm25_weight=retriever.bm25_weight,
            dense_weight=retriever.dense_weight,
            min_bm25_score=retriever.min_bm25_score,
            min_dense_score=retriever.min_dense_score,
            bm25_k1=retriever.bm25_k1,
            bm25_b=retriever.bm25_b,
        )
    else:
        target_retriever = retriever

    try:
        async with asyncio.timeout(REQUEST_TIMEOUT_S):
            retrieval = await asyncio.to_thread(
                target_retriever.retrieve,
                payload.question,
                top_k=payload.top_k,
            )
            if retrieval.abstained or not retrieval.documents:
                return AskDocsResponse(
                    question=payload.question,
                    answer="I could not find sufficiently relevant information in the ingested docs folder to answer that question.",
                    abstained=True,
                    sources=[],
                )

            answer = await asyncio.to_thread(
                _synthesize_qa_answer,
                payload.question,
                retrieval.documents,
                _get_openai_client(),
            )
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="RAG request timed out.",
        ) from exc

    sources = [
        SourceChunk(
            doc_id=doc.id,
            title=str(doc.metadata.get("title") or doc.metadata.get("file_path") or doc.id),
            score=float(retrieval.scores.get(doc.id, 0.0)),
            metadata=dict(doc.metadata or {}),
        )
        for doc in retrieval.documents
    ]

    return AskDocsResponse(
        question=payload.question,
        answer=answer,
        abstained=False,
        sources=sources,
    )


@router.post("/ask", response_model=AskDocsResponse, status_code=status.HTTP_200_OK)
async def ask_docs(request: Request, payload: QaAskRequest) -> AskDocsResponse:
    return await _run_scoped_rag(request, payload, require_folder_docs=True)


@router.post("/qa-ask", response_model=AskDocsResponse, status_code=status.HTTP_200_OK)
async def qa_ask_docs(request: Request, payload: QaAskRequest) -> AskDocsResponse:
    return await _run_scoped_rag(request, payload, require_folder_docs=False)