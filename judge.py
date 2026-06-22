from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from llm_client import chat_json, get_client

JUDGE_ANSWER_PROMPT = """Ты — строгий экзаменатор. Оцени ответ ассистента на \
вопрос студента, опираясь ТОЛЬКО на приведённые источники (не на свои знания).

Вопрос: {question}

Источники (то, что было доступно ассистенту):
{context}

Ответ ассистента:
{answer}

Верни JSON:
{{"correctness": 0-5, "groundedness": 0-5, "completeness": 0-5, "verdict": "pass|fail", "reasoning": "..."}}

correctness — фактическая верность относительно источников.
groundedness — не выходит ли ответ за пределы того, что есть в источниках.
completeness — отвечает ли по существу на заданный вопрос.
verdict="pass", только если все три ≥3."""


class JudgeVerdict(BaseModel):
    correctness: int = Field(..., ge=0, le=5)
    groundedness: int = Field(..., ge=0, le=5)
    completeness: int = Field(..., ge=0, le=5)
    verdict: str
    reasoning: str

    @field_validator("verdict")
    @classmethod
    def verdict_allowed(cls, v: str) -> str:
        if v not in {"pass", "fail"}:
            raise ValueError(f"verdict должен быть pass/fail, получено {v!r}")
        return v


def judge_answer(question: str, context: str, answer: str) -> tuple[JudgeVerdict, int]:
    """Возвращает (вердикт, потраченные токены на оценку)."""
    client = get_client()
    usage_log: list[dict] = []
    raw = chat_json(
        client,
        "Ты объективный судья качества ответов RAG-ассистента.",
        JUDGE_ANSWER_PROMPT.format(question=question, context=context, answer=answer),
        usage_sink=usage_log,
    )
    tokens = sum(u.get("total_tokens", 0) for u in usage_log)
    return JudgeVerdict(**raw), tokens
