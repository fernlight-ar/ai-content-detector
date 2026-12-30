from pydantic import BaseModel, Field
from typing import Optional, Literal


class PredictionResponse(BaseModel):

    filename: str
    language: str

    prediction: Literal[
        "AI-generated",
        "Human-written",
        "Inconclusive"
    ]

    ai_likelihood: Optional[float] = Field(
        default=None, ge=0, le=100
    )

    human_likelihood: Optional[float] = Field(
        default=None, ge=0, le=100
    )

    explanation: str


class ProjectAnalysisResponse(BaseModel):

    status: str
    total_files: int
    analyzed_files: int
    results: list[PredictionResponse]