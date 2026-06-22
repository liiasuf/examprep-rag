from __future__ import annotations

from dataclasses import dataclass

from llm_client import chat_json, get_client

PERSONAS = [
    {
        "name": "Зубрит_в_ночь",
        "style": "паникует, формулирует вопросы коротко и сумбурно, ночь перед экзаменом",
        "topics": ["функция потерь VAE", "KL-дивергенция"],
    },
    {
        "name": "Путается_в_матане",
        "style": "просит объяснить формулу простыми словами, переспрашивает про обозначения",
        "topics": ["байесовская формулировка VAE", "градиенты в PyTorch"],
    },
    {
        "name": "Быстрое_освежение",
        "style": "хочет короткое резюме раздела, формулирует вопрос как 'кратко напомни про X'",
        "topics": ["архитектура трансформера", "пулинг в CNN"],
    },
    {
        "name": "Глубокое_понимание",
        "style": "задаёт вопросы на сравнение и причинно-следственные связи, на грани материала",
        "topics": ["agent-режим vs baseline-режим", "механизм внимания"],
    },
    {
        "name": "Готовится_к_коду",
        "style": "спрашивает про конкретные фрагменты кода и API",
        "topics": ["аугментация данных в CNN", "инструмент поиска через OpenAlex"],
    },
]

# офлайн fallback: 15 вопросов, по 3 на персону, в её стиле
SEED_QUESTIONS = [
    {"persona": "Зубрит_в_ночь", "topic": "функция потерь VAE", "question": "что вообще такое L_KL блин объясни быстро"},
    {"persona": "Зубрит_в_ночь", "topic": "функция потерь VAE", "question": "из чего состоит лосс в VAE, два слагаемых какие"},
    {"persona": "Зубрит_в_ночь", "topic": "KL-дивергенция", "question": "KL-дивергенция это вообще про что, на пальцах"},
    {"persona": "Путается_в_матане", "topic": "байесовская формулировка VAE", "question": "почему P(z|x) нельзя посчитать напрямую, что мешает?"},
    {"persona": "Путается_в_матане", "topic": "байесовская формулировка VAE", "question": "что такое Q(z|x) и зачем оно вообще нужно вместо настоящего распределения"},
    {"persona": "Путается_в_матане", "topic": "градиенты в PyTorch", "question": "как PyTorch считает градиент функции по x, какие шаги"},
    {"persona": "Быстрое_освежение", "topic": "архитектура трансформера", "question": "кратко: из чего состоит encoder и decoder в трансформере"},
    {"persona": "Быстрое_освежение", "topic": "архитектура трансформера", "question": "напомни в двух словах про позиционное кодирование"},
    {"persona": "Быстрое_освежение", "topic": "пулинг в CNN", "question": "разница между max pooling и average pooling одной фразой"},
    {"persona": "Глубокое_понимание", "topic": "agent-режим vs baseline-режим", "question": "по каким метрикам agent-режим обходит baseline и почему именно по ним"},
    {"persona": "Глубокое_понимание", "topic": "agent-режим vs baseline-режим", "question": "в каких случаях agent-режим может проигрывать baseline по latency"},
    {"persona": "Глубокое_понимание", "topic": "механизм внимания", "question": "почему multi-head attention лучше одного attention-блока с тем же числом параметров"},
    {"persona": "Готовится_к_коду", "topic": "аугментация данных в CNN", "question": "какие конкретно трансформации входят в пайплайн аугментации в лабе"},
    {"persona": "Готовится_к_коду", "topic": "инструмент поиска через OpenAlex", "question": "как устроена функция преобразования abstract_inverted_index в текст"},
    {"persona": "Готовится_к_коду", "topic": "инструмент поиска через OpenAlex", "question": "какой API используется для поиска публикаций и что он возвращает"},
]

PERSONA_SYSTEM_PROMPT = """Ты симулируешь студента-персону со следующим стилем: {style}.
Сгенерируй {n} вопросов по теме "{topic}", которые такой студент мог бы задать \
ассистенту, готовясь к экзамену. Верни JSON: {{"questions": ["...", "..."]}}.
Вопросы должны звучать живо и соответствовать описанному стилю, а не быть сухими \
формулировками из учебника."""


@dataclass
class PersonaQuestion:
    persona: str
    topic: str
    question: str


def generate_eval_set(n_per_topic: int = 1, use_llm: bool = True) -> list[PersonaQuestion]:
    """Генерирует eval-сет через LLM; при сбое — откатывается на SEED_QUESTIONS."""
    if not use_llm:
        return [PersonaQuestion(**q) for q in SEED_QUESTIONS]

    try:
        client = get_client()
        out: list[PersonaQuestion] = []
        for persona in PERSONAS:
            for topic in persona["topics"]:
                result = chat_json(
                    client,
                    "Ты генератор тестовых вопросов для синтетических персон.",
                    PERSONA_SYSTEM_PROMPT.format(
                        style=persona["style"], n=n_per_topic, topic=topic
                    ),
                )
                for q in result.get("questions", [])[:n_per_topic]:
                    out.append(PersonaQuestion(persona=persona["name"], topic=topic, question=q))
        if len(out) < 15:
            raise RuntimeError("LLM сгенерировал меньше 15 вопросов")
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"[personas] LLM недоступен ({exc}), использую офлайн seed-вопросы")
        return [PersonaQuestion(**q) for q in SEED_QUESTIONS]


if __name__ == "__main__":
    qs = generate_eval_set(use_llm=False)
    print(f"Вопросов в eval-сете: {len(qs)}")
    for q in qs:
        print(f"  [{q.persona}] ({q.topic}) {q.question}")
