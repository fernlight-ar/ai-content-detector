from pydantic import BaseModel
from typing import Optional


class CodeRequest(BaseModel):
    code: str
    language: Optional[str] = "unknown"


class CodeResponse(BaseModel):
    status: str
    message: str
    language: str