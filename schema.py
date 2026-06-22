from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class Citation(BaseModel):
    chunk_id: str
    source: str


class TutorAnswer(BaseModel):
    """Ответ агента на вопрос студента по конспектам."""

    answer: str = Field(..., min_length=1, description="Ответ на вопрос")
    citations: list[Citation] = Field(
        default_factory=list, description="На какие чанки опирается ответ"
    )
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("answer")
    @classmethod
    def answer_not_just_whitespace(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("answer не может быть пустым/состоять из пробелов")
        return v.strip()


class QuizQuestion(BaseModel):
    """Один вопрос квиза для самопроверки."""

    question: str
    options: list[str] = Field(..., min_length=2, max_length=6)
    correct_answer: str
    explanation: str
    source_chunk_id: str
    difficulty: str

    @field_validator("difficulty")
    @classmethod
    def difficulty_allowed(cls, v: str) -> str:
        allowed = {"easy", "medium", "hard"}
        if v not in allowed:
            raise ValueError(f"difficulty должен быть одним из {allowed}, получено {v!r}")
        return v

    @field_validator("correct_answer")
    @classmethod
    def correct_answer_in_options(cls, v: str, info) -> str:
        # бизнес-инвариант домена: правильный ответ обязан быть среди options
        options = info.data.get("options")
        if options is not None and v not in options:
            raise ValueError(
                f"correct_answer={v!r} отсутствует среди options={options!r}"
            )
        return v


class Quiz(BaseModel):
    topic: str
    questions: list[QuizQuestion]


def check_citations_grounded(
    citations: list[Citation], retrieved_chunk_ids: set[str]
) -> tuple[int, int]:
    """Возвращает (всего цитат, ghost-цитат) — цитат, которых не было
    среди реально retrieved чанков для этого запроса."""
    total = len(citations)
    ghosts = sum(1 for c in citations if c.chunk_id not in retrieved_chunk_ids)
    return total, ghosts
