from __future__ import annotations

import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def get_client() -> OpenAI:
    return OpenAI(
        base_url=os.environ.get("LLM_BASE_URL"),
        api_key=os.environ.get("LLM_API_KEY", "not-needed"),
    )


def get_model() -> str:
    return os.environ.get("LLM_MODEL", "gpt-4o-mini")


def chat_json(
    client: OpenAI,
    system: str,
    user: str,
    max_retries: int = 2,
    usage_sink: list[dict] | None = None,
) -> dict:
    """Чат-запрос, возвращающий валидный JSON.
    Не использует response_format (несовместим с рядом локальных моделей) —
    вместо этого просим JSON в системном промпте и парсим руками."""
    messages = [
        {"role": "system", "content": system + "\n\nОТВЕЧАЙ ТОЛЬКО ВАЛИДНЫМ JSON БЕЗ MARKDOWN-ОБЁРТКИ."},
        {"role": "user", "content": user},
    ]
    last_error = None
    for attempt in range(max_retries + 1):
        resp = client.chat.completions.create(
            model=get_model(),
            messages=messages,
            temperature=0.3,
        )
        if usage_sink is not None and getattr(resp, "usage", None) is not None:
            usage_sink.append({
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            })
        raw = resp.choices[0].message.content
        # убираем возможные ```json ... ``` обёртки
        clean = re.sub(r"^```(?:json)?\s*", "", raw.strip())
        clean = re.sub(r"\s*```$", "", clean)
        try:
            return json.loads(clean)
        except json.JSONDecodeError as exc:
            last_error = exc
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"Это не валидный JSON ({exc}). Верни ТОЛЬКО валидный JSON, без markdown и пояснений.",
            })
    raise RuntimeError(f"Не удалось получить валидный JSON за {max_retries + 1} попыток: {last_error}")
