"""Automated Business Intelligence & Daily Management Report generator for Amazon."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import numpy as np

from app.config import BASE_DIR
from app.db.database import get_conn, list_leads, utc_now_iso
from app.llm.router import llm_router


def compute_bi_metrics() -> dict[str, Any]:
    leads = list_leads()
    total_leads = len(leads)

    status_counts = Counter(l.get("status", "active") for l in leads)
    disposition_counts = Counter(l.get("disposition", "Unknown") for l in leads)

    product_demand: Counter[str] = Counter()
    objection_counts: Counter[str] = Counter()
    lost_reasons: Counter[str] = Counter()

    for l in leads:
        for p in l.get("recommended_products") or []:
            product_demand[p] += 1
        for o in l.get("objections") or []:
            objection_counts[o] += 1
        if l.get("status") in {"lost", "opted_out"}:
            reasons = l.get("objections") or [l.get("opt_out_reason") or "Unresponsive / Price mismatch"]
            for r in reasons:
                lost_reasons[r] += 1

    with get_conn() as conn:
        msg_rows = conn.execute(
            "SELECT * FROM messages WHERE role = 'assistant' ORDER BY id DESC"
        ).fetchall()
        total_msgs = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        followups_sent = conn.execute("SELECT COUNT(*) FROM followups WHERE status = 'sent'").fetchone()[0]
        flagged_rows = conn.execute(
            "SELECT id, lead_id, content, human_rating, issue_tag, correction_note FROM messages WHERE human_rating IS NOT NULL AND human_rating <= 3 ORDER BY id DESC LIMIT 10"
        ).fetchall()

    latencies = [float(r["latency_ms"]) for r in msg_rows if float(r["latency_ms"] or 0) > 0]
    fallbacks = sum(1 for r in msg_rows if r["fallback_triggered"])
    total_cost = sum(float(r["estimated_cost_usd"] or 0) for r in msg_rows)
    total_tokens = sum(int(r["prompt_tokens"] or 0) + int(r["completion_tokens"] or 0) for r in msg_rows)
    model_usage = Counter(r["model_used"] or "unknown" for r in msg_rows)

    converted = status_counts.get("converted", 0)
    escalated = status_counts.get("escalated", 0)
    qualified = sum(1 for l in leads if l.get("monthly_gmv_inr") and l.get("business_type"))

    conv_rate = round((converted / total_leads) * 100.0, 1) if total_leads else 0.0
    avg_latency = round(float(np.mean(latencies)), 1) if latencies else 0.0
    p95_latency = round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0
    fallback_rate = round((fallbacks / len(msg_rows)) * 100.0, 1) if msg_rows else 0.0
    cost_per_interaction = round(total_cost / max(len(msg_rows), 1), 6)
    cost_per_conversion = round(total_cost / max(converted, 1), 5)

    recommendations: list[str] = []
    if objection_counts:
        top_obj, top_cnt = objection_counts.most_common(1)[0]
        recommendations.append(
            f"Top recurring objection ({top_cnt} {'lead' if top_cnt == 1 else 'leads'}): '{top_obj}'. Lead pitches with 18% GST Input Tax Credit + Quantity Discount net cost before comparing sticker prices."
        )
    if product_demand:
        top_prod, prod_cnt = product_demand.most_common(1)[0]
        recommendations.append(
            f"Highest catalog demand: {top_prod} ({prod_cnt} {'lead' if prod_cnt == 1 else 'leads'}). Feature bundle quotes and Prime 1-2 day SLA upfront."
        )
    if escalated > 0:
        recommendations.append(
            f"{escalated} Enterprise bulk RFQ lead(s) escalated — maintain <4h Amazon Business Account Manager SLA to win multi-unit deals."
        )
    if not recommendations:
        recommendations.append("Pipeline healthy; continue automated follow-ups on active warm/hot prospects.")

    return {
        "generated_at": utc_now_iso(),
        "funnel": {
            "total_leads": total_leads,
            "qualified_leads": qualified,
            "converted_leads": converted,
            "escalated_leads": escalated,
            "active_nurture": status_counts.get("active", 0),
            "opted_out": status_counts.get("opted_out", 0),
            "lost": status_counts.get("lost", 0),
            "conversion_rate_pct": conv_rate,
        },
        "dispositions": dict(disposition_counts),
        "product_demand": dict(product_demand.most_common()),
        "top_objections": dict(objection_counts.most_common(6)),
        "lost_sale_reasons": dict(lost_reasons.most_common(5)),
        "ai_metrics": {
            "total_messages": total_msgs,
            "assistant_turns": len(msg_rows),
            "followups_sent": followups_sent,
            "avg_latency_ms": avg_latency,
            "p95_latency_ms": p95_latency,
            "fallback_rate_pct": fallback_rate,
            "total_tokens": total_tokens,
            "total_cost_usd": round(total_cost, 6),
            "cost_per_interaction_usd": cost_per_interaction,
            "cost_per_conversion_usd": cost_per_conversion,
            "model_distribution": dict(model_usage),
        },
        "recommendations": recommendations,
        "lead_summaries": [
            {
                "id": l["id"],
                "name": l["name"],
                "company": l.get("company"),
                "business_type": l.get("business_type"),
                "monthly_gmv_inr": l.get("monthly_gmv_inr"),
                "temperature": l.get("lead_temperature"),
                "conversion_probability": l.get("conversion_probability"),
                "disposition": l.get("disposition"),
                "recommended_products": l.get("recommended_products"),
                "objections": l.get("objections"),
                "summary": l.get("summary"),
            }
            for l in leads
        ],
        "improvement_queue": [dict(r) for r in flagged_rows],
    }


def generate_daily_management_report() -> dict[str, Any]:
    metrics = compute_bi_metrics()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    exec_insight = ""
    llm_res = llm_router.generate(
        "You are an Amazon Business VP writing 3 sharp executive bullet insights from sales metrics.",
        [{"role": "user", "content": f"Summarize patterns, risks, and actions from:\n{json.dumps(metrics['funnel'])} {json.dumps(metrics['top_objections'])} {json.dumps(metrics['ai_metrics'])}"}],
        json_mode=False,
        prefer_fast=True,
    )
    if llm_res.content.strip():
        exec_insight = llm_res.content.strip()
    else:
        exec_insight = "\n".join(f"- {r}" for r in metrics["recommendations"])

    f = metrics["funnel"]
    ai = metrics["ai_metrics"]
    generated_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    prod_bullets = (
        "\n".join(f"  - {k}: {v} {'lead' if v == 1 else 'leads'}" for k, v in metrics["product_demand"].items())
        or "  - None logged yet"
    )
    obj_bullets = "\n".join(f"  - {k}: {v}" for k, v in metrics["top_objections"].items()) or "  - None logged yet"
    lost_bullets = "\n".join(f"  - {k}: {v}" for k, v in metrics["lost_sale_reasons"].items()) or "  - None logged yet"

    md_lines = [
        f"# Amazon AI Sales Agent — Automated Daily Management Report ({today})",
        f"_Generated at {generated_ts}_",
        "",
        "## 1. Executive Funnel Snapshot",
        f"- **Total Leads Ingested:** {f['total_leads']} | **Qualified:** {f['qualified_leads']} | **Converted:** {f['converted_leads']} (**{f['conversion_rate_pct']}%**)",
        f"- **Escalated to Account Manager:** {f['escalated_leads']} | **Active Nurture:** {f['active_nurture']} | **Opted Out:** {f['opted_out']} | **Lost:** {f['lost']}",
        "",
        "## 2. Catalog Demand & Top Objections",
        "- **Product Demand:**",
        prod_bullets,
        "- **Top Objections:**",
        obj_bullets,
        "- **Lost / Non-Conversion Reasons:**",
        lost_bullets,
        "",
        "## 3. AI Performance & Unit Economics",
        f"- **Assistant Turns:** {ai['assistant_turns']} | **Autonomous Follow-ups Sent:** {ai['followups_sent']}",
        f"- **Latency:** Avg `{ai['avg_latency_ms']} ms` | P95 `{ai['p95_latency_ms']} ms` | **Fallback Rate:** `{ai['fallback_rate_pct']}%`",
        f"- **Cost:** Total `${ai['total_cost_usd']}` | Per Interaction `${ai['cost_per_interaction_usd']}` | Per Conversion `${ai['cost_per_conversion_usd']}`",
        "",
        "## 4. Actionable Management Insights",
        exec_insight,
    ]
    md = "\n".join(md_lines)

    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO daily_reports (report_date, summary_markdown, metrics_json, recommendations_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (today, md, json.dumps(metrics), json.dumps(metrics["recommendations"]), utc_now_iso()),
        )
        report_id = int(cur.lastrowid)

    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "latest_daily_report.md").write_text(md, encoding="utf-8")

    return {
        "report_id": report_id,
        "report_date": today,
        "summary_markdown": md,
        "metrics": metrics,
    }


def list_daily_reports(limit: int = 10) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, report_date, summary_markdown, created_at FROM daily_reports ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
