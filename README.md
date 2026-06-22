# ExamPrep RAG — ассистент подготовки к экзамену по конспектам

RAG-ассистент, который отвечает на вопросы по загруженным конспектам и
генерирует квизы для самопроверки. Использует гибридный retrieval
(BM25 + dense embeddings), ReAct-агент с инструментами, LLM-as-judge
и синтетические персоны студентов для eval.

**Результаты eval (deepseek-chat, 15 вопросов):**
pass-rate **0.933** · avg correctness **4.8/5** · latency **3.9 с** · ghost-citations **0/29**

---

## Быстрый запуск

```bash
bash run.sh
```

Скрипт сам создаст venv, установит зависимости и запустит ассистента.
При первом запуске попросит вписать API ключ в `.env`.

## Добавить свои конспекты

Поддерживаются `.docx`, `.pptx`, `.jpg`/`.png`:

```bash
cp мой_конспект.docx input/
bash run.sh   # автоматически переиндексирует
```

## Все команды

```bash
# интерактивный диалог
bash run.sh

# один вопрос
bash run.sh "что такое KL-дивергенция?"

# квиз по теме
bash run.sh --quiz "архитектура трансформера"
bash run.sh --quiz "VAE" --n 3

# eval — прогон 15 вопросов, метрики правильности и пути
source venv/bin/activate && python3 eval.py
```

Внутри диалога: пиши вопрос → `/quiz <тема>` для квиза → `/exit` для выхода.

---

## Структура проекта

```
examprep_rag/
├── run.sh              ← точка входа: venv + deps + запуск
├── main.py             ← интерактивный CLI-ассистент
├── ingest.py           ← docx/pptx/image → heading-aware чанки
├── rag.py              ← BM25 + dense embeddings (ChromaDB), RRF
├── schema.py           ← Pydantic-схемы + field_validator + ghost-citation детектор
├── agent.py            ← ReAct-агент с инструментами (без LangChain)
├── judge.py            ← LLM-as-judge
├── personas.py         ← синтетические персоны студентов + eval-сет
├── eval.py             ← eval-харнесс: метрики правильности и пути
├── llm_client.py       ← OpenAI-совместимый клиент с JSON retry
├── requirements.txt
├── .env.example
├── input/              ← конспекты (docx/pptx/jpg)
└── output/
    ├── chunks.json         ← индекс чанков
    ├── eval_results.csv    ← таблица eval
    ├── eval_results.json   ← eval + summary
    └── trace.json          ← трасса прогона
```

## Техники курса

| Техника | Реализация |
|---|---|
| RAG | BM25 + sentence-transformers + ChromaDB, Reciprocal Rank Fusion |
| Агент с инструментами | ReAct-цикл вручную, `retrieve(query)` до 3 шагов |
| LLM-as-judge | correctness / groundedness / completeness (0–5) |
| Синтетические персоны | 5 типов студентов, 15 вопросов eval-сета |

## Настройка .env

```bash
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=sk-xxxxxxxxxxxxxxxx
LLM_MODEL=deepseek-v4-flash

```
