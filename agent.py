from __future__ import annotations

import time
from dataclasses import dataclass, field

from pydantic import ValidationError

from llm_client import chat_json, get_client
from rag import HybridRetriever, RetrievedChunk
from schema import Citation, Quiz, QuizQuestion, TutorAnswer, check_citations_grounded

MAX_STEPS = 3
MAX_VALIDATION_RETRIES = 2

QA_SYSTEM_PROMPT = """Ты — ассистент по подготовке к экзамену. У тебя есть один \
инструмент: retrieve(query) — поиск по конспектам студента (CNN, трансформеры, \
агентные системы, VAE). На каждом шаге отвечай ТОЛЬКО валидным JSON одного из \
двух видов:
{"action": "retrieve", "query": "..."}
{"action": "final", "answer": "...", "citations": [{"chunk_id": "...", "source": "..."}], "confidence": 0.0-1.0}

Правила:
- Если контекста ещё не было или его недостаточно — вызови retrieve.
- В финальном ответе citations должны указывать ТОЛЬКО на chunk_id, которые \
реально были показаны тебе в результатах retrieve. Никогда не придумывай chunk_id.
- Если в найденных чанках нет ответа — честно скажи об этом в answer и оставь \
citations пустым, не выдумывай факты.
"""

QUIZ_SYSTEM_PROMPT = """Ты составляешь квиз для самопроверки студента по \
конспектам. Тебе дан набор чанков с их chunk_id. Сгенерируй вопросы СТРОГО по \
содержанию этих чанков — никаких фактов извне. Верни JSON:
{"topic": "...", "questions": [{"question": "...", "options": ["...", "..."], \
"correct_answer": "...", "explanation": "...", "source_chunk_id": "...", \
"difficulty": "easy|medium|hard"}]}
correct_answer ОБЯЗАН дословно совпадать с одним из options.
source_chunk_id ОБЯЗАН быть одним из chunk_id, которые тебе передали.
"""


@dataclass
class PathTrace:
    tool_calls: list[str] = field(default_factory=list)
    steps: int = 0
    retrieved_chunk_ids: set[str] = field(default_factory=set)
    validation_retries: int = 0
    latency_s: float = 0.0
    usage_log: list[dict] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(u.get("total_tokens", 0) for u in self.usage_log)


def _format_chunks(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[chunk_id={c.chunk_id} | source={c.source} | {c.heading_path}]\n{c.text}"
        for c in chunks
    )


def answer_question(
    retriever: HybridRetriever, question: str, max_steps: int = MAX_STEPS
) -> tuple[TutorAnswer, PathTrace, int, int]:
    """Возвращает (ответ, path-трасса, всего_цитат, ghost_цитат)."""
    client = get_client()
    trace = PathTrace()
    t0 = time.perf_counter()

    context_blocks: list[str] = []
    history_note = f"Вопрос студента: {question}"

    final_obj: dict | None = None
    for _ in range(max_steps):
        trace.steps += 1
        user_prompt = history_note
        if context_blocks:
            user_prompt += "\n\nНайденный контекст:\n" + "\n\n".join(context_blocks)

        decision = chat_json(client, QA_SYSTEM_PROMPT, user_prompt, usage_sink=trace.usage_log)

        if decision.get("action") == "retrieve":
            query = decision.get("query", question)
            trace.tool_calls.append(f"retrieve({query!r})")
            results = retriever.retrieve(query, top_k=4)
            trace.retrieved_chunk_ids.update(r.chunk_id for r in results)
            context_blocks.append(_format_chunks(results))
            continue

        if decision.get("action") == "final":
            final_obj = decision
            break

    if final_obj is None:
        # не уложились в max_steps — форсируем ответ на основе того, что нашли
        final_obj = {
            "answer": "Не удалось сформировать ответ за отведённое число шагов.",
            "citations": [],
            "confidence": 0.0,
        }

    # structured output + retry-на-валидацию (response_model + max_retries)
    answer_obj = None
    last_error = None
    for attempt in range(MAX_VALIDATION_RETRIES + 1):
        try:
            answer_obj = TutorAnswer(**final_obj)
            break
        except ValidationError as exc:
            last_error = exc
            trace.validation_retries += 1
            fix_prompt = (
                f"Твой предыдущий JSON не прошёл валидацию схемы:\n{exc}\n"
                f"Исправь и верни валидный JSON в том же формате final-ответа."
            )
            final_obj = chat_json(client, QA_SYSTEM_PROMPT, fix_prompt, usage_sink=trace.usage_log)

    if answer_obj is None:
        raise RuntimeError(f"Не удалось получить валидный TutorAnswer: {last_error}")

    total, ghosts = check_citations_grounded(
        answer_obj.citations, trace.retrieved_chunk_ids
    )
    trace.latency_s = round(time.perf_counter() - t0, 2)
    return answer_obj, trace, total, ghosts


def generate_quiz(
    retriever: HybridRetriever, topic: str, n: int = 5
) -> tuple[Quiz, PathTrace]:
    client = get_client()
    trace = PathTrace()
    t0 = time.perf_counter()

    results = retriever.retrieve(topic, top_k=min(8, max(4, n)))
    trace.tool_calls.append(f"retrieve({topic!r})")
    trace.retrieved_chunk_ids.update(r.chunk_id for r in results)
    trace.steps += 1

    user_prompt = f"Тема: {topic}\nКоличество вопросов: {n}\n\nЧанки:\n{_format_chunks(results)}"

    quiz_obj = None
    last_error = None
    raw = chat_json(client, QUIZ_SYSTEM_PROMPT, user_prompt, usage_sink=trace.usage_log)
    for attempt in range(MAX_VALIDATION_RETRIES + 1):
        try:
            quiz_obj = Quiz(**raw)
            break
        except ValidationError as exc:
            last_error = exc
            trace.validation_retries += 1
            fix_prompt = (
                f"JSON не прошёл валидацию:\n{exc}\nИсправь и верни валидный JSON "
                f"той же структуры (topic + questions)."
            )
            raw = chat_json(client, QUIZ_SYSTEM_PROMPT, fix_prompt, usage_sink=trace.usage_log)

    if quiz_obj is None:
        raise RuntimeError(f"Не удалось получить валидный Quiz: {last_error}")

    # ловим вопросы, где source_chunk_id — ghost (не из retrieved пула)
    ghost_questions = sum(
        1 for q in quiz_obj.questions if q.source_chunk_id not in trace.retrieved_chunk_ids
    )
    trace.latency_s = round(time.perf_counter() - t0, 2)
    return quiz_obj, trace, ghost_questions
