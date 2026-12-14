# Amazon End-to-End AI Sales Agent (FDE Assignment)

An autonomous, multi-model AI Sales Specialist for **Amazon & Amazon Business** built end-to-end across lead ingestion, consultative discovery, grounded RAG + tool execution, checkout conversion driving, autonomous follow-ups, automated BI & daily management reporting, and AI evaluation.

## Key Capabilities

- **End-to-End Consultative Sales Agent:** Multi-turn, multi-session memory for returning buyers, dynamic tool execution (`search_knowledge_base`, `calculate_pricing_estimate`, `update_lead_profile`, `generate_onboarding_link`, `book_callback_or_demo`, `escalate_to_human`, `record_opt_out`), and strict guardrails (no unauthorized ad-hoc discounts on orders under ₹5L / <10 units; immediate opt-out compliance).
- **Multi-Model Architecture with Failover:** Primary `gemini-flash-lite-latest` -> Secondary `gemini-3.1-flash-lite` -> Groq `llama-3.3-70b-versatile` -> OpenRouter `:free` -> Local Grounded Resilient Engine, plus `scikit-learn` Logistic Regression lead conversion prediction and hybrid TF-IDF RAG.
- **Autonomous Follow-up Engine:** Evaluates buyer temperature, cadence, consent/opt-outs, max attempts (3), and bulk order (≥₹5L) Account Manager escalation.
- **Automated BI & Daily Management Reports:** Live executive KPIs, funnel metrics, catalog demand, top objections, lost-sale analysis, AI latency/cost unit economics, and auto-generated daily reports (`reports/latest_daily_report.md`).
- **Automated Evals & Benchmarking:** 7-scenario automated regression suite measuring accuracy, hallucination rate (0%), guardrail adherence, and failure recovery.

## Quick Start (Local)

```bash
pip install -r requirements.txt
cp .env.example .env   # Add free GEMINI_API_KEY and/or GROQ_API_KEY
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser.
