from __future__ import annotations

import csv
import json
from pathlib import Path

from agent import answer_question
from personas import generate_eval_set
from judge import judge_answer
from rag import HybridRetriever

CHUNKS_PATH = Path("output/chunks.json")
RESULTS_CSV = Path("output/eval_results.csv")
RESULTS_JSON = Path("output/eval_results.json")


def run_eval(use_llm_personas: bool = True) -> list[dict]:
    if not CHUNKS_PATH.exists():
        raise SystemExit("Сначала запусти: python ingest.py input output/chunks.json")

    retriever = HybridRetriever(CHUNKS_PATH)
    eval_set = generate_eval_set(use_llm=use_llm_personas)
    print(f"Eval-сет: {len(eval_set)} вопросов от {len(set(q.persona for q in eval_set))} персон\n")

    rows: list[dict] = []
    for i, item in enumerate(eval_set, 1):
        print(f"[{i}/{len(eval_set)}] [{item.persona}] {item.question[:70]}...")
        try:
            answer_obj, trace, total_cit, ghost_cit = answer_question(retriever, item.question)
            context = "\n\n".join(
                retriever.id_to_chunk[cid]["text"]
                for cid in trace.retrieved_chunk_ids
                if cid in retriever.id_to_chunk
            )
            verdict, judge_tokens = judge_answer(item.question, context, answer_obj.answer)

            rows.append(
                {
                    "persona": item.persona,
                    "topic": item.topic,
                    "question": item.question,
                    "answer": answer_obj.answer,
                    "confidence": answer_obj.confidence,
                    "steps": trace.steps,
                    "tool_calls": len(trace.tool_calls),
                    "validation_retries": trace.validation_retries,
                    "latency_s": trace.latency_s,
                    "agent_tokens": trace.total_tokens,
                    "judge_tokens": judge_tokens,
                    "citations_total": total_cit,
                    "citations_ghost": ghost_cit,
                    "judge_correctness": verdict.correctness,
                    "judge_groundedness": verdict.groundedness,
                    "judge_completeness": verdict.completeness,
                    "judge_verdict": verdict.verdict,
                    "judge_reasoning": verdict.reasoning,
                    "error": "",
                }
            )
        except Exception as exc:  # noqa: BLE001 — фиксируем провал как данные, не падаем
            print(f"  ОШИБКА: {exc}")
            rows.append(
                {
                    "persona": item.persona,
                    "topic": item.topic,
                    "question": item.question,
                    "error": str(exc),
                }
            )

    return rows


def summarize(rows: list[dict]) -> dict:
    ok_rows = [r for r in rows if not r.get("error")]
    n = len(rows)
    n_ok = len(ok_rows)
    passed = sum(1 for r in ok_rows if r.get("judge_verdict") == "pass")
    total_cit = sum(r.get("citations_total", 0) for r in ok_rows)
    ghost_cit = sum(r.get("citations_ghost", 0) for r in ok_rows)

    return {
        "total_questions": n,
        "completed_without_error": n_ok,
        "pass_rate": round(passed / n_ok, 3) if n_ok else 0.0,
        "avg_steps": round(sum(r["steps"] for r in ok_rows) / n_ok, 2) if n_ok else 0.0,
        "avg_tool_calls": round(sum(r["tool_calls"] for r in ok_rows) / n_ok, 2) if n_ok else 0.0,
        "avg_latency_s": round(sum(r["latency_s"] for r in ok_rows) / n_ok, 2) if n_ok else 0.0,
        "avg_validation_retries": round(sum(r["validation_retries"] for r in ok_rows) / n_ok, 2) if n_ok else 0.0,
        "avg_agent_tokens": round(sum(r["agent_tokens"] for r in ok_rows) / n_ok, 1) if n_ok else 0.0,
        "avg_judge_tokens": round(sum(r["judge_tokens"] for r in ok_rows) / n_ok, 1) if n_ok else 0.0,
        "total_tokens_all_run": sum(r["agent_tokens"] + r["judge_tokens"] for r in ok_rows),
        "citations_total": total_cit,
        "citations_ghost": ghost_cit,
        "ghost_citation_rate": round(ghost_cit / total_cit, 3) if total_cit else 0.0,
    }


def save_results(rows: list[dict], summary: dict) -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    all_keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in all_keys:
                all_keys.append(k)
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import sys

    use_llm = "--offline-personas" not in sys.argv
    results = run_eval(use_llm_personas=use_llm)
    summary = summarize(results)
    save_results(results, summary)

    print("\n=== ИТОГ ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nСохранено: {RESULTS_CSV}, {RESULTS_JSON}")
