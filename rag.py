from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RRF_K = 60  # стандартная константа сглаживания для Reciprocal Rank Fusion


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[а-яёa-z0-9]+", text.lower())


@dataclass
class RetrievedChunk:
    chunk_id: str
    source: str
    heading_path: str
    text: str
    score: float
    rank_dense: int | None
    rank_sparse: int | None


class HybridRetriever:
    def __init__(self, chunks_path: Path):
        self.chunks: list[dict] = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.id_to_chunk = {c["chunk_id"]: c for c in self.chunks}

        # --- sparse (BM25) — всегда доступен, без внешних зависимостей
        corpus_tokens = [_tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

        # --- dense (sentence-transformers + chroma) — опционально
        self.dense_available = False
        try:
            from sentence_transformers import SentenceTransformer
            import chromadb

            self.model = SentenceTransformer(EMBEDDING_MODEL)
            client = chromadb.Client()
            self.collection = client.get_or_create_collection("exam_prep_chunks")
            if self.collection.count() == 0:
                embeddings = self.model.encode(
                    [c["text"] for c in self.chunks], show_progress_bar=False
                ).tolist()
                self.collection.add(
                    ids=[c["chunk_id"] for c in self.chunks],
                    embeddings=embeddings,
                    documents=[c["text"] for c in self.chunks],
                )
            self.dense_available = True
        except Exception as exc:  # noqa: BLE001 — намеренно широкий fallback
            print(f"[rag] dense index недоступен, работаю на чистом BM25: {exc}")

    def _sparse_ranks(self, query: str, top_k: int) -> dict[str, int]:
        scores = self.bm25.get_scores(_tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return {self.chunks[i]["chunk_id"]: rank for rank, i in enumerate(order)}

    def _dense_ranks(self, query: str, top_k: int) -> dict[str, int]:
        if not self.dense_available:
            return {}
        q_emb = self.model.encode([query]).tolist()
        res = self.collection.query(query_embeddings=q_emb, n_results=top_k)
        ids = res["ids"][0]
        return {cid: rank for rank, cid in enumerate(ids)}

    def retrieve(self, query: str, top_k: int = 5, pool_k: int = 20) -> list[RetrievedChunk]:
        sparse_ranks = self._sparse_ranks(query, pool_k)
        dense_ranks = self._dense_ranks(query, pool_k)

        all_ids = set(sparse_ranks) | set(dense_ranks)
        fused: list[tuple[str, float]] = []
        for cid in all_ids:
            rrf = 0.0
            if cid in sparse_ranks:
                rrf += 1.0 / (RRF_K + sparse_ranks[cid] + 1)
            if cid in dense_ranks:
                rrf += 1.0 / (RRF_K + dense_ranks[cid] + 1)
            fused.append((cid, rrf))

        fused.sort(key=lambda x: x[1], reverse=True)
        results = []
        for cid, score in fused[:top_k]:
            c = self.id_to_chunk[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    source=c["source"],
                    heading_path=c["heading_path"],
                    text=c["text"],
                    score=round(score, 5),
                    rank_dense=dense_ranks.get(cid),
                    rank_sparse=sparse_ranks.get(cid),
                )
            )
        return results


if __name__ == "__main__":
    retriever = HybridRetriever(Path("output/chunks.json"))
    for q in ["что такое KL-дивергенция", "механизм внимания в трансформере", "как работает агентный baseline"]:
        print(f"\n=== Запрос: {q} ===")
        for r in retriever.retrieve(q, top_k=3):
            print(f"  [{r.score}] {r.source} :: {r.heading_path}")
            print(f"    {r.text[:120].replace(chr(10), ' ')}...")
