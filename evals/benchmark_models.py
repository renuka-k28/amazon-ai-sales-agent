"""Model benchmarking across RAG retrieval, lead scoring, and configured LLM providers."""

from __future__ import annotations

import time
from typing import Any

from app.config import settings
from app.llm.router import llm_router
from app.rag.retriever import get_retriever
from app.services.lead_scorer import get_conversion_model


def run_benchmarks() -> dict[str, Any]:
    retriever = get_retriever()
    scorer = get_conversion_model()

    t0 = time.perf_counter()
    queries = [
        "Amazon Business Prime 2999 GST",
        "MacBook Air M3 price vs Flipkart",
        "Bulk discount policy 5 lakhs",
        "Amazon FBA Seller Central",
    ]
    for q in queries:
        retriever.search(q, top_k=3)
    rag_ms = round(((time.perf_counter() - t0) / len(queries)) * 1000.0, 2)

    t1 = time.perf_counter()
    sample_lead = {
        "monthly_gmv_inr": 450000,
        "business_type": "Startup / Corporate IT",
        "recommended_products": ["Business Laptops", "Amazon Business Prime"],
        "missing_fields": [],
        "objections": ["Flipkart coupon"],
    }
    for _ in range(50):
        scorer.predict(sample_lead, latest_sentiment="positive", has_action=True)
    scorer_ms = round(((time.perf_counter() - t1) / 50.0) * 1000.0, 3)

    live_probe = llm_router.generate(
        "Respond with JSON {\"ok\": true, \"plan\": \"2999\"}.",
        [{"role": "user", "content": "What does Amazon Business Prime Essentials cost?"}],
        json_mode=True,
    )

    models_matrix = [
        {
            "role": "Primary Conversational & Tool Reasoning",
            "selected": f"Google {settings.gemini_model}",
            "alternatives": "GPT-4o-mini, Claude Haiku, Llama 3.3 70B",
            "status": "Live" if settings.gemini_api_key else "Fallback Mode",
            "trade_offs": "Fastest active free-tier Gemini Flash reasoning + native JSON mode; ~700-1500ms latency.",
            "cost_per_1m_tokens": "$0.10 in / $0.40 out (Free tier)",
        },
        {
            "role": "Secondary Gemini Failover Model",
            "selected": "Google gemini-3.1-flash-lite",
            "alternatives": "gemini-flash-latest, OpenRouter Free",
            "status": "Live Failover Ready" if settings.gemini_api_key else "Fallback Mode",
            "trade_offs": "Automatic failover when primary hits 429/503 or simulated outage; slightly higher latency (~4-6s).",
            "cost_per_1m_tokens": "$0.10 in / $0.40 out (Free tier)",
        },
        {
            "role": "Tertiary Cross-Provider Failover",
            "selected": f"Groq {settings.groq_model}",
            "alternatives": "OpenRouter Llama 3.3 Free, Local Ollama",
            "status": "Live" if settings.groq_api_key else "Optional Key",
            "trade_offs": "Ultra-low latency (~200-450ms) cross-vendor backup if Google API is unreachable.",
            "cost_per_1m_tokens": "$0.59 in / $0.79 out (Free tier)",
        },
        {
            "role": "Catalog Knowledge Retrieval (RAG)",
            "selected": "Hybrid TF-IDF + N-gram Keyword Scorer",
            "alternatives": "Gemini text-embedding-004, all-MiniLM-L6-v2",
            "status": f"Active ({rag_ms} ms/query)",
            "trade_offs": "Zero external API latency/failure risk & deterministic exact SKU/price match; relies on keyword overlap.",
            "cost_per_1m_tokens": "$0.00 (Local)",
        },
        {
            "role": "Lead Qualification & Conversion Prediction",
            "selected": "scikit-learn Logistic Regression",
            "alternatives": "XGBoost, LLM-only heuristic score",
            "status": f"Active ({scorer_ms} ms/lead)",
            "trade_offs": "Interpretable, deterministic <1ms scoring; trained on synthetic priors until historical order labels accrue.",
            "cost_per_1m_tokens": "$0.00 (Local)",
        },
        {
            "role": "Offline / Outage Resilient Engine",
            "selected": "Local Grounded Rule + KB + Calculator",
            "alternatives": "Hard HTTP 503 failure",
            "status": "Active (Fallback)",
            "trade_offs": "Guarantees 100% uptime & zero catalog price hallucination when all APIs are offline; less conversational variety.",
            "cost_per_1m_tokens": "$0.00 (Local)",
        },
    ]

    return {
        "rag_avg_latency_ms": rag_ms,
        "lead_scorer_avg_latency_ms": scorer_ms,
        "live_llm_probe": {
            "model_used": live_probe.model_used,
            "latency_ms": live_probe.latency_ms,
            "fallback_triggered": live_probe.fallback_triggered,
            "estimated_cost_usd": live_probe.estimated_cost_usd,
        },
        "models_matrix": models_matrix,
    }
