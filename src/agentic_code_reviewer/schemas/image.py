from dataclasses import dataclass

from pydantic import BaseModel, Field


class FileSpec(BaseModel):
    path: str
    purpose: str
    key_symbols: list[str] = Field(default_factory=list)


class ProjectBlueprint(BaseModel):
    project_name: str
    summary: str
    tree: str
    files: list[FileSpec] = Field(default_factory=list)
    architecture_notes: list[str] = Field(default_factory=list)

# req body for file
@dataclass(frozen=True, slots=True)
class UploadedImage:
    filename: str
    mime_type: str
    data: bytes


class StructureFromImagesResponse(BaseModel):
    project_name: str
    summary: str
    tree: str
    files: list[dict[str, Any]]
    architecture_notes: list[str]
    indexed_chunks: int