from uuid import UUID
from pydantic import BaseModel, Field, field_validator

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    document_id: UUID

    @field_validator("question")
    @classmethod
    def nonempty(cls, value):
        if len(value.strip()) < 3:
            raise ValueError("Enter a question")
        return value.strip()
