"""Structured image inference responses."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ClassScore(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    class_name: str = Field(alias="class")
    score: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """Four-class scores in the same field shape consumed by Spring Boot."""

    model_config = ConfigDict(populate_by_name=True)

    predicted_class: str = Field(alias="predictedClass")
    confidence: float = Field(ge=0.0, le=1.0)
    class_scores: list[ClassScore] = Field(alias="classScores", min_length=4, max_length=4)
    model_name: str = Field(alias="modelName")
    model_version_id: UUID = Field(alias="modelVersionId")
