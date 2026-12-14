# 02. System Architecture

```mermaid
flowchart TD
    Buyer["Customer (Web / Email / WhatsApp)"] --> API["FastAPI Backend (app/main.py)"]
    API --> Agent["Sales Agent (app/agent/sales_agent.py)"]
    Agent --> Guard["Deterministic Guardrails (Opt-Out, <₹5L Discount Policy, Contradictions)"]
    Agent --> RAG["Hybrid TF-IDF Retriever (app/rag/retriever.py)"]
    RAG --> KB["Amazon Catalog & Policy KB (data/knowledge_base.json)"]
    Agent --> Router["Multi-Model Router (Gemini Flash-Lite -> Gemini 3.1 -> Groq -> Local)"]
    Agent --> Tools["Tool Registry (app/agent/tools.py)"]
    Tools --> Scorer["scikit-learn Conversion Predictor"]
    Tools --> DB[("SQLite CRM & Telemetry")]
    DB --> Followups["Autonomous Follow-ups"]
    DB --> BI["Automated BI & Daily Reports"]
    DB --> Evals["Eval Suite & Feedback Loop"]
```
