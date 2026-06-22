from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CHUNKS_PATH = Path("output/chunks.json")
INPUT_DIR = Path("input")


def ensure_index():
    """Переиндексирует если input/ изменился с момента последней индексации."""
    supported = {".docx", ".pptx", ".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    input_files = sorted([p for p in INPUT_DIR.iterdir() if p.suffix.lower() in supported])

    # считаем fingerprint входных файлов (имена + размеры)
    fingerprint = {p.name: p.stat().st_size for p in input_files}
    fingerprint_path = Path("output/.index_fingerprint.json")

    needs_reindex = True
    if CHUNKS_PATH.exists() and fingerprint_path.exists():
        old = json.loads(fingerprint_path.read_text(encoding="utf-8"))
        needs_reindex = old != fingerprint

    if needs_reindex:
        print("📚 Индексирую файлы из input/...")
        from ingest import ingest_directory
        CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
        chunks = ingest_directory(INPUT_DIR)
        import dataclasses
        CHUNKS_PATH.write_text(
            json.dumps([dataclasses.asdict(c) for c in chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        fingerprint_path.write_text(json.dumps(fingerprint, ensure_ascii=False), encoding="utf-8")
        print(f"✅ Проиндексировано {len(chunks)} чанков из {len(input_files)} файлов\n")
    else:
        count = len(json.loads(CHUNKS_PATH.read_text(encoding="utf-8")))
        print(f"✅ Индекс актуален: {count} чанков из {len(input_files)} файлов\n")


def ask(retriever, question: str):
    from agent import answer_question
    from schema import check_citations_grounded

    print(f"\n🤔 Думаю...")
    answer_obj, trace, total_cit, ghost_cit = answer_question(retriever, question)

    print(f"\n💬 Ответ:\n{answer_obj.answer}")
    print(f"\n📎 Источники:")
    if answer_obj.citations:
        for c in answer_obj.citations:
            chunk = retriever.id_to_chunk.get(c.chunk_id, {})
            heading = chunk.get("heading_path", "—")
            print(f"   • {c.source} → {heading}")
    else:
        print("   (источники не указаны)")

    print(f"\n📊 Уверенность: {answer_obj.confidence:.0%} | "
          f"Шагов: {trace.steps} | "
          f"Токенов: {trace.total_tokens} | "
          f"Ghost-цитат: {ghost_cit}/{total_cit}")


def quiz(retriever, topic: str, n: int = 5):
    from agent import generate_quiz

    print(f"\n📝 Генерирую квиз по теме: «{topic}»...")
    quiz_obj, trace, ghost_questions = generate_quiz(retriever, topic, n=n)

    print(f"\n{'='*60}")
    for i, q in enumerate(quiz_obj.questions, 1):
        print(f"\nВопрос {i} [{q.difficulty}]: {q.question}")
        for j, opt in enumerate(q.options, 1):
            print(f"  {j}. {opt}")
        input("  → Нажми Enter чтобы увидеть ответ...")
        print(f"  ✅ Правильный ответ: {q.correct_answer}")
        print(f"  💡 {q.explanation}")
    print(f"\n{'='*60}")
    print(f"📊 Вопросов: {len(quiz_obj.questions)} | Ghost source_chunk_id: {ghost_questions}")


def interactive_loop(retriever):
    print("💬 Задавай вопросы по конспектам. Команды: /quiz <тема> | /exit\n")
    while True:
        try:
            user_input = input("Ты: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nПока!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("/exit", "exit", "quit", "выход"):
            print("Пока!")
            break
        if user_input.lower().startswith("/quiz"):
            topic = user_input[5:].strip() or "общие вопросы"
            quiz(retriever, topic)
        else:
            ask(retriever, user_input)


def main():
    parser = argparse.ArgumentParser(description="ExamPrep RAG — ассистент подготовки к экзамену")
    parser.add_argument("question", nargs="?", help="Задать один вопрос и выйти")
    parser.add_argument("--quiz", metavar="ТЕМА", help="Сгенерировать квиз по теме")
    parser.add_argument("--n", type=int, default=5, help="Число вопросов в квизе (по умолчанию 5)")
    args = parser.parse_args()

    ensure_index()

    from rag import HybridRetriever
    retriever = HybridRetriever(CHUNKS_PATH)

    if args.quiz:
        quiz(retriever, args.quiz, n=args.n)
    elif args.question:
        ask(retriever, args.question)
    else:
        interactive_loop(retriever)


if __name__ == "__main__":
    main()
