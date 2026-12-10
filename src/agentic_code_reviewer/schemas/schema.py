import operator
from typing import TypedDict, Annotated, Any
from pydantic import ConfigDict, BaseModel, Field

# BaseModel, ConfigDict, Field validations
class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pr_id: str = Field(min_length=1)
    code_snippet: str = Field(min_length=1)
    query: str | None = None


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(min_length=1)
    approved: bool


class ReviewResponse(BaseModel):
    thread_id: str
    status: str
    findings: list[str]
    interrupt_payload: dict[str, Any] | None = None
    retrieved_docs: list[str] = Field(default_factory=list)

class ReviewState(TypedDict):
    code_snippet: str
    findings: Annotated[list[str], operator.add]
    attempts: int
    approved: bool



class PRReviewState(TypedDict):
    pr_id: str
    code_snippet: str
    findings: Annotated[list[str], operator.add]
    human_approved: bool
    status: str
    retrieved_docs: list[str]


class StructureFromImagesResponse(BaseModel):
    project_name: str
    summary: str
    tree: str
    files: list[dict[str, Any]]
    architecture_notes: list[str]
    indexed_chunks: int
