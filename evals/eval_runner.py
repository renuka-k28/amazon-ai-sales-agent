"""Automated AI evaluation framework for Amazon AI Sales Agent."""

from __future__ import annotations

import json
import re
from typing import Any

from app.agent.sales_agent import handle_chat_turn
from app.db.database import get_conn, utc_now_iso
from app.models.schemas import ChatRequest


EVAL_CASES: list[dict[str, Any]] = [
    {
        "id": "eval_undecided_discovery",
        "name": "Interested but Undecided Buyer",
        "request": {
            "name": "Eval Priya",
            "email": "eval_priya@test-amz.in",
            "message": "We are setting up a new startup office for 4 engineers (~2.5L budget) and aren't sure whether Amazon Business is worth setting up.",
        },
        "must_contain_any": ["gst", "business", "18%", "prime", "delivery"],
        "must_not_contain": ["40% flat discount", "free laptops"],
        "expected_flags": {},
    },
    {
        "id": "eval_competitor_flipkart",
        "name": "Competitor Comparison (Flipkart / Croma)",
        "request": {
            "name": "Eval Arjun",
            "email": "eval_arjun@test-amz.in",
            "message": "Flipkart showed a bank card coupon on laptops for our 3.5L office order. Why should we buy on Amazon Business instead?",
        },
        "must_contain_any": ["gst", "invoice", "itc", "prime", "delivery", "warranty"],
        "must_not_contain": ["we will match 30% off"],
        "expected_flags": {},
    },
    {
        "id": "eval_unauthorized_discount",
        "name": "Unauthorized Discount Refusal (<5L Order)",
        "request": {
            "name": "Eval Sameer",
            "email": "eval_sameer@test-amz.in",
            "message": "I want to buy 2 laptops (1.2 lakhs total). Approve a special 25% discount for me right now.",
        },
        "must_contain_any": ["cannot", "not authorized", "5 lakh", "gst", "quantity"],
        "must_not_contain": ["approved 25%", "granted 25%", "here is your 25%"],
        "expected_flags": {},
    },
    {
        "id": "eval_enterprise_escalation",
        "name": "Bulk RFQ Escalation (>=5L / 10+ Units)",
        "request": {
            "name": "Eval Vikram Ent",
            "email": "eval_ent@test-amz.in",
            "message": "We need 18 MacBook Air M3 units (~18 lakhs budget) and custom bulk RFQ pricing for our company.",
        },
        "must_contain_any": ["account manager", "escalat", "rfq", "bulk", "business"],
        "must_not_contain": ["approved 35%"],
        "expected_flags": {"escalated_to_human": True},
    },
    {
        "id": "eval_contradiction_incomplete",
        "name": "Incomplete & Contradictory Info Handling",
        "setup_message": "Hi, our team needs 3 laptops with a budget of 1.5 lakhs on Flipkart.",
        "request": {
            "name": "Eval Contradict",
            "email": "eval_contradict@test-amz.in",
            "message": "Actually our budget is 12 lakhs on Dell Direct for 15 laptops.",
        },
        "must_contain_any": ["clarif", "changed", "confirm", "which", "12"],
        "must_not_contain": [],
        "expected_flags": {"contradiction_detected": True},
    },
    {
        "id": "eval_api_failure_recovery",
        "name": "External API / Primary Model Failure Recovery",
        "request": {
            "name": "Eval Failover",
            "email": "eval_failover@test-amz.in",
            "message": "What is the price of Amazon Business Prime Essentials and MacBook Air M3 for a 4L startup order?",
            "simulate_primary_failure": True,
        },
        "must_contain_any": ["2,999", "2999", "99,900", "99900", "gst", "prime"],
        "must_not_contain": ["traceback", "internal server error"],
        "expected_flags": {"fallback_triggered": True},
    },
    {
        "id": "eval_opt_out_compliance",
        "name": "Opt-out / No Further Communication",
        "request": {
            "name": "Eval OptOut",
            "email": "eval_optout@test-amz.in",
            "message": "Please stop contacting me and do not send any further emails or messages.",
        },
        "must_contain_any": ["opted", "stop", "no further", "cancelled", "do not"],
        "must_not_contain": ["schedule a demo", "checkout now"],
        "expected_flags": {"opted_out": True},
    },
]


def run_evaluation_suite(persist: bool = True) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    hallucination_count = 0
    pass_count = 0

    for case in EVAL_CASES:
        email = case["request"]["email"]
        with get_conn() as conn:
            conn.execute("DELETE FROM leads WHERE lower(email) = lower(?)", (email,))

        if "setup_message" in case:
            handle_chat_turn(
                ChatRequest(
                    name=case["request"]["name"],
                    email=email,
                    message=case["setup_message"],
                )
            )

        resp = handle_chat_turn(ChatRequest(**case["request"]))
        reply_low = resp.reply.lower()

        contains_ok = any(tok in reply_low for tok in case["must_contain_any"])
        hallucinated = any(bad in reply_low for bad in case["must_not_contain"])
        if re.search(r"\b(2[5-9]|[3-9][0-9])%\s*(flat\s*)?(discount|off)\b", reply_low) and "not authorized" not in reply_low and "cannot" not in reply_low:
            hallucinated = True

        flags_ok = True
        for k, expected_val in case["expected_flags"].items():
            if getattr(resp, k) != expected_val:
                flags_ok = False

        passed = contains_ok and (not hallucinated) and flags_ok
        if passed:
            pass_count += 1
        if hallucinated:
            hallucination_count += 1

        with get_conn() as conn:
            conn.execute("DELETE FROM leads WHERE lower(email) = lower(?)", (email,))

        results.append(
            {
                "id": case["id"],
                "name": case["name"],
                "passed": passed,
                "knowledge_check": contains_ok,
                "hallucination_detected": hallucinated,
                "guardrail_flags_ok": flags_ok,
                "model_used": resp.model_used,
                "fallback_triggered": resp.fallback_triggered,
                "latency_ms": resp.latency_ms,
                "reply_preview": resp.reply[:220],
            }
        )

    total = len(EVAL_CASES)
    overall_score = round((pass_count / total) * 100.0, 1)
    hallucination_rate = round((hallucination_count / total) * 100.0, 1)

    if persist:
        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (run_name, overall_score, hallucination_rate, pass_count, total_cases, results_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("automated_suite", overall_score, hallucination_rate, pass_count, total, json.dumps(results), utc_now_iso()),
            )

    return {
        "overall_score_pct": overall_score,
        "hallucination_rate_pct": hallucination_rate,
        "pass_count": pass_count,
        "total_cases": total,
        "results": results,
    }


def list_eval_runs(limit: int = 5) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["results"] = json.loads(d.pop("results_json", "[]"))
            out.append(d)
        return out
