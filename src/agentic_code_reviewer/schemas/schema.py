class ReviewRequest:
    pr_id: str
    code_snippet: str
    query: str | None = None


class ResumeRequest:
    thread_id: str
    approved: bool


class ReviewResponse:
    thread_id: str
    status: str
    findings: list[str]
    interrupt_payload: dict | None = None
    retrieved_docs: list[str] = []
