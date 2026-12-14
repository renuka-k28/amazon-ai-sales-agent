"""Hybrid knowledge base retriever over Amazon's structured product & policy catalog."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import BASE_DIR


class KnowledgeRetriever:
    """Fast, zero-hallucination hybrid retriever over Amazon catalog & policies."""

    def __init__(self, kb_path: Path | None = None) -> None:
        self.kb_path = kb_path or (BASE_DIR / "data" / "knowledge_base.json")
        with open(self.kb_path, "r", encoding="utf-8") as f:
            self.documents: list[dict[str, Any]] = json.load(f)

        corpus = [
            f"{doc['title']} {doc['product']} {doc['category']} {' '.join(doc.get('keywords', []))} {doc['content']}"
            for doc in self.documents
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def search(
        self, query: str, category: str | None = None, top_k: int = 4
    ) -> list[dict[str, Any]]:
        if not query.strip():
            return self.documents[:top_k]

        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.tfidf_matrix).flatten()

        q_lower = query.lower()
        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, doc in enumerate(self.documents):
            if category and doc.get("category") != category:
                continue
            kw_hits = sum(1 for kw in doc.get("keywords", []) if kw.lower() in q_lower)
            prod_hit = 0.25 if doc.get("product", "").lower() in q_lower else 0.0
            score = float(sims[idx]) + 0.12 * kw_hits + prod_hit
            scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, doc in scored[:top_k]:
            results.append(
                {
                    "id": doc["id"],
                    "category": doc["category"],
                    "product": doc["product"],
                    "title": doc["title"],
                    "content": doc["content"],
                    "relevance_score": round(score, 4),
                }
            )
        return results


@lru_cache(maxsize=1)
def get_retriever() -> KnowledgeRetriever:
    return KnowledgeRetriever()
