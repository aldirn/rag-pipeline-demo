# src/grade_schema.py
from pydantic import BaseModel, Field

class GradeDocuments(BaseModel):
    """Structured output from grader model. Grade documents using a binary score for relevance check."""
    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )
