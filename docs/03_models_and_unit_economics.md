# 03. Model Selection, Benchmarks & Unit Economics

- **Primary Reasoning:** Google `gemini-flash-lite-latest` (~$0.10/$0.40 per 1M tok).
- **Secondary Failover:** Google `gemini-3.1-flash-lite` (automatic failover on 429/503 or simulated outage).
- **Tertiary Cross-Provider Backup:** Groq `llama-3.3-70b-versatile` / `llama-3.1-8b-instant`.
- **Knowledge Retrieval:** Hybrid TF-IDF + N-gram Keyword Boost (local CPU, <15ms, $0.00).
- **Conversion Scoring:** `scikit-learn` Logistic Regression (local CPU, <1ms, $0.00).
- **Estimated Unit Economics:** ~$0.70 per 1,000 leads (~$0.00070/lead; ~$0.0039 per conversion at 18% conversion rate).
