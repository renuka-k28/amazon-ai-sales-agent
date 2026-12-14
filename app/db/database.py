"""SQLite persistence layer for Amazon leads, conversations, follow-ups, actions, evals, and BI."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

from app.config import settings


def utc_now_iso(offset_hours: int = 0) -> str:
    dt = datetime.now(timezone.utc) + timedelta(hours=offset_hours)
    return dt.replace(microsecond=0).isoformat()


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(settings.database_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if missing and seed initial realistic Amazon prospects."""
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS leads (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                company TEXT,
                phone TEXT,
                business_type TEXT,
                monthly_gmv_inr REAL,
                avg_ticket_inr REAL,
                current_provider TEXT,
                recommended_products TEXT DEFAULT '[]',
                pain_points TEXT DEFAULT '[]',
                objections TEXT DEFAULT '[]',
                missing_fields TEXT DEFAULT '[]',
                contradictions TEXT DEFAULT '[]',
                preferred_channel TEXT DEFAULT 'web',
                consent_marketing INTEGER DEFAULT 1,
                opted_out INTEGER DEFAULT 0,
                opt_out_reason TEXT,
                lead_temperature TEXT DEFAULT 'warm',
                conversion_probability REAL DEFAULT 0.35,
                disposition TEXT DEFAULT 'New Lead',
                status TEXT DEFAULT 'active',
                escalated_to_human INTEGER DEFAULT 0,
                escalation_reason TEXT,
                onboarding_link TEXT,
                callback_slot TEXT,
                followup_attempts INTEGER DEFAULT 0,
                next_followup_at TEXT,
                last_interaction_at TEXT,
                summary TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lead_id TEXT NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                channel TEXT DEFAULT 'web',
                content TEXT NOT NULL,
                intent TEXT,
                sentiment TEXT,
                objection_type TEXT,
                model_used TEXT,
                fallback_triggered INTEGER DEFAULT 0,
                latency_ms REAL DEFAULT 0,
                prompt_tokens INTEGER DEFAULT 0,
                completion_tokens INTEGER DEFAULT 0,
                estimated_cost_usd REAL DEFAULT 0,
                tool_calls TEXT DEFAULT '[]',
                contradiction_detected INTEGER DEFAULT 0,
                human_rating INTEGER,
                issue_tag TEXT,
                correction_note TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lead_id TEXT NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
                action_type TEXT NOT NULL,
                payload TEXT NOT NULL,
                status TEXT DEFAULT 'completed',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS followups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lead_id TEXT NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
                channel TEXT NOT NULL,
                scheduled_for TEXT NOT NULL,
                executed_at TEXT,
                status TEXT DEFAULT 'sent',
                message_content TEXT NOT NULL,
                decision_reason TEXT NOT NULL,
                stop_reason TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS daily_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_date TEXT NOT NULL,
                summary_markdown TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                recommendations_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS eval_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_name TEXT NOT NULL,
                overall_score REAL NOT NULL,
                hallucination_rate REAL NOT NULL,
                pass_count INTEGER NOT NULL,
                total_cases INTEGER NOT NULL,
                results_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

    seed_demo_data_if_empty()


def seed_demo_data_if_empty() -> None:
    """Seed realistic synthetic Amazon prospects for returning-user, follow-up, and BI demos."""
    with get_conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
        if count > 0:
            return

        now = utc_now_iso()
        leads_seed = [
            {
                "id": "lead_b2b_ananya",
                "name": "Ananya Verma",
                "email": "ananya@koralabs.in",
                "company": "Kora Labs (IT Procurement)",
                "phone": "+91-9820111222",
                "business_type": "Startup IT & Hardware",
                "monthly_gmv_inr": 450000.0,
                "avg_ticket_inr": 58000.0,
                "current_provider": "Flipkart",
                "recommended_products": json.dumps(["Business Laptops", "Amazon Business Prime"]),
                "pain_points": json.dumps(["Needs GST ITC invoices", "Pan-India remote employee delivery"]),
                "objections": json.dumps(["Flipkart coupon looked slightly cheaper"]),
                "missing_fields": json.dumps([]),
                "contradictions": json.dumps([]),
                "preferred_channel": "email",
                "consent_marketing": 1,
                "opted_out": 0,
                "lead_temperature": "hot",
                "conversion_probability": 0.79,
                "disposition": "Qualified - Quote Sent",
                "status": "active",
                "escalated_to_human": 0,
                "followup_attempts": 1,
                "next_followup_at": utc_now_iso(-2),
                "last_interaction_at": utc_now_iso(-26),
                "summary": "Kora Labs procurement lead evaluating 7 Lenovo ThinkPads (~₹4.5L) + Business Prime for 18% GST ITC & pan-India shipping.",
            },
            {
                "id": "lead_prime_rohan",
                "name": "Rohan Kulkarni",
                "email": "rohan@stackpulse.io",
                "company": "StackPulse Studio",
                "phone": "+91-9886044551",
                "business_type": "Creative Agency / Hybrid Team",
                "monthly_gmv_inr": 240000.0,
                "avg_ticket_inr": 26990.0,
                "current_provider": "Croma",
                "recommended_products": json.dumps(["Office Monitors & Headphones", "Amazon Business Prime"]),
                "pain_points": json.dumps(["Consolidated billing for remote engineers"]),
                "objections": json.dumps(["Delivery speed to Tier-2 cities"]),
                "missing_fields": json.dumps([]),
                "contradictions": json.dumps([]),
                "preferred_channel": "web",
                "consent_marketing": 1,
                "opted_out": 0,
                "lead_temperature": "hot",
                "conversion_probability": 0.87,
                "disposition": "Converted - Checkout Link Sent",
                "status": "converted",
                "escalated_to_human": 0,
                "onboarding_link": "https://business.amazon.in/checkout?ref=ai_sales_lead_prime_rohan",
                "followup_attempts": 1,
                "next_followup_at": None,
                "last_interaction_at": utc_now_iso(-12),
                "summary": "Converted after GST ITC breakdown + 1-2 day Prime delivery guarantee for Sony XM5s & Samsung monitors.",
            },
            {
                "id": "lead_ent_vikram",
                "name": "Vikram Nair",
                "email": "vikram@craftbazaar.co",
                "company": "CraftBazaar Tech",
                "phone": "+91-9845099887",
                "business_type": "Enterprise Bulk Hardware",
                "monthly_gmv_inr": 1800000.0,
                "avg_ticket_inr": 99900.0,
                "current_provider": "Dell Direct",
                "recommended_products": json.dumps(["Business Laptops", "Amazon Business Prime"]),
                "pain_points": json.dumps(["OEM 3-week shipping delay", "Needs multi-user PO approvals"]),
                "objections": json.dumps(["Requested bulk RFQ quote for 18 MacBooks"]),
                "missing_fields": json.dumps([]),
                "contradictions": json.dumps([]),
                "preferred_channel": "phone",
                "consent_marketing": 1,
                "opted_out": 0,
                "lead_temperature": "hot",
                "conversion_probability": 0.76,
                "disposition": "Escalated to Amazon Business AM",
                "status": "escalated",
                "escalated_to_human": 1,
                "escalation_reason": "Bulk order ₹18L (18 units) qualifies for Enterprise RFQ custom tier + Business Prime Enterprise.",
                "callback_slot": "Tomorrow 11:30 AM IST",
                "followup_attempts": 0,
                "next_followup_at": None,
                "last_interaction_at": utc_now_iso(-5),
                "summary": "Enterprise order for 18 MacBook Air M3s (₹18L) escalated to Amazon Business Account Manager for custom RFQ.",
            },
            {
                "id": "lead_seller_meera",
                "name": "Meera Joshi",
                "email": "meera@skillbridge-goods.in",
                "company": "SkillBridge Home Goods",
                "phone": "+91-9711033445",
                "business_type": "D2C Brand / Seller",
                "monthly_gmv_inr": 190000.0,
                "avg_ticket_inr": 15000.0,
                "current_provider": "Own Website Only",
                "recommended_products": json.dumps(["Amazon FBA & Seller Central", "Amazon Devices (Echo & Kindle)"]),
                "pain_points": json.dumps(["Slow self-shipping", "Needs Prime badge conversion boost"]),
                "objections": json.dumps(["Unsure about FBA onboarding & GST requirement"]),
                "missing_fields": json.dumps(["gstin_readiness"]),
                "contradictions": json.dumps([]),
                "preferred_channel": "whatsapp",
                "consent_marketing": 1,
                "opted_out": 0,
                "lead_temperature": "warm",
                "conversion_probability": 0.58,
                "disposition": "Nurture - Follow-up Scheduled",
                "status": "active",
                "escalated_to_human": 0,
                "followup_attempts": 1,
                "next_followup_at": utc_now_iso(-1),
                "last_interaction_at": utc_now_iso(-30),
                "summary": "D2C brand evaluating Fulfillment by Amazon (FBA) to unlock Prime 1-2 day shipping badge.",
            },
            {
                "id": "lead_lost_kabir",
                "name": "Kabir Mehta",
                "email": "kabir@quickretail.in",
                "company": "QuickRetail",
                "phone": "+91-9900122334",
                "business_type": "Consumer Electronics Buyer",
                "monthly_gmv_inr": 95000.0,
                "avg_ticket_inr": 47500.0,
                "current_provider": "Reliance Digital",
                "recommended_products": json.dumps(["Business Laptops"]),
                "pain_points": json.dumps(["Tight single-unit budget"]),
                "objections": json.dumps(["Demanded unauthorized 25% flat discount", "Opted out"]),
                "missing_fields": json.dumps([]),
                "contradictions": json.dumps([]),
                "preferred_channel": "email",
                "consent_marketing": 0,
                "opted_out": 1,
                "opt_out_reason": "Customer requested no further communication.",
                "lead_temperature": "cold",
                "conversion_probability": 0.04,
                "disposition": "Opted Out - Do Not Contact",
                "status": "opted_out",
                "escalated_to_human": 0,
                "followup_attempts": 2,
                "next_followup_at": None,
                "last_interaction_at": utc_now_iso(-48),
                "summary": "Small-order buyer insisted on unauthorized 25% discount and opted out.",
            },
        ]

        for l in leads_seed:
            conn.execute(
                """
                INSERT INTO leads (
                    id, name, email, company, phone, business_type, monthly_gmv_inr,
                    avg_ticket_inr, current_provider, recommended_products, pain_points,
                    objections, missing_fields, contradictions, preferred_channel,
                    consent_marketing, opted_out, opt_out_reason, lead_temperature,
                    conversion_probability, disposition, status, escalated_to_human,
                    escalation_reason, onboarding_link, callback_slot, followup_attempts,
                    next_followup_at, last_interaction_at, summary, created_at, updated_at
                ) VALUES (
                    :id, :name, :email, :company, :phone, :business_type, :monthly_gmv_inr,
                    :avg_ticket_inr, :current_provider, :recommended_products, :pain_points,
                    :objections, :missing_fields, :contradictions, :preferred_channel,
                    :consent_marketing, :opted_out, :opt_out_reason, :lead_temperature,
                    :conversion_probability, :disposition, :status, :escalated_to_human,
                    :escalation_reason, :onboarding_link, :callback_slot, :followup_attempts,
                    :next_followup_at, :last_interaction_at, :summary, :created_at, :updated_at
                )
                """,
                {
                    "opt_out_reason": None,
                    "escalation_reason": None,
                    "onboarding_link": None,
                    "callback_slot": None,
                    **l,
                    "created_at": utc_now_iso(-72),
                    "updated_at": now,
                },
            )

        messages_seed = [
            (
                "lead_b2b_ananya",
                "user",
                "web",
                "Hi, we need 7 business laptops (~4.5L budget) for remote hires. Flipkart showed a small card coupon—why should we buy on Amazon Business?",
                "competitor_comparison",
                "curious",
                "competitor_pricing",
                "gemini-flash-lite-latest",
                0,
                840.0,
                420,
                160,
                0.00011,
                "[]",
                -27,
            ),
            (
                "lead_b2b_ananya",
                "assistant",
                "web",
                "Great fit! On **Amazon Business**, your ₹4.5L ThinkPad order unlocks a 5% Quantity Discount plus ~18% **GST Input Tax Credit** (saving ~₹68,600 in tax credit), pan-India 1–2 day Prime delivery directly to remote hires, and A-to-Z replacement warranty. Want me to calculate the net post-GST cost or send your Business checkout link?",
                "value_pitch",
                "positive",
                "competitor_pricing",
                "gemini-flash-lite-latest",
                0,
                1050.0,
                640,
                195,
                0.00014,
                json.dumps([{"tool_name": "search_knowledge_base", "arguments": {"query": "Amazon Business GST Flipkart"}}]),
                -26,
            ),
            (
                "lead_prime_rohan",
                "user",
                "web",
                "Need 4 Sony XM5 headphones and 4 Samsung 27-inch monitors for our studio with consolidated GST billing.",
                "pricing_inquiry",
                "positive",
                "none",
                "gemini-flash-lite-latest",
                0,
                710.0,
                390,
                120,
                0.00009,
                "[]",
                -13,
            ),
            (
                "lead_prime_rohan",
                "assistant",
                "web",
                "That bundle qualifies for 5% Quantity Discounts + 18% GST Input Tax Credit and 1–2 day Prime delivery via **Amazon Business Prime**. Here is your tracked Business checkout & activation link!",
                "onboarding_ready",
                "positive",
                "none",
                "gemini-flash-lite-latest",
                0,
                940.0,
                560,
                170,
                0.00012,
                json.dumps([{"tool_name": "generate_onboarding_link", "arguments": {"lead_id": "lead_prime_rohan"}}]),
                -12,
            ),
        ]

        for m in messages_seed:
            conn.execute(
                """
                INSERT INTO messages (
                    lead_id, role, channel, content, intent, sentiment, objection_type,
                    model_used, fallback_triggered, latency_ms, prompt_tokens,
                    completion_tokens, estimated_cost_usd, tool_calls, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (*m[:-1], utc_now_iso(m[-1])),
            )

        conn.execute(
            """
            INSERT INTO followups (lead_id, channel, scheduled_for, executed_at, status, message_content, decision_reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "lead_b2b_ananya",
                "email",
                utc_now_iso(-24),
                utc_now_iso(-24),
                "sent",
                "Hi Ananya, following up on Kora Labs' 7-laptop quote (₹4.5L) — happy to share your net post-GST savings breakdown and Amazon Business checkout link.",
                "Hot undecided B2B lead after 24h; carried forward GST ITC + Quantity Discount context.",
                utc_now_iso(-24),
            ),
        )


def new_lead_id(prefix: str = "lead") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def get_lead_by_id(lead_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
        return _deserialize_lead(dict(row)) if row else None


def get_lead_by_email(email: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM leads WHERE lower(email) = lower(?)", (email.strip(),)).fetchone()
        return _deserialize_lead(dict(row)) if row else None


def _deserialize_lead(row: dict[str, Any]) -> dict[str, Any]:
    for key in ("recommended_products", "pain_points", "objections", "missing_fields", "contradictions"):
        try:
            row[key] = json.loads(row.get(key) or "[]")
        except Exception:
            row[key] = []
    row["consent_marketing"] = bool(row.get("consent_marketing"))
    row["opted_out"] = bool(row.get("opted_out"))
    row["escalated_to_human"] = bool(row.get("escalated_to_human"))
    return row


def list_leads() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM leads ORDER BY updated_at DESC").fetchall()
        return [_deserialize_lead(dict(r)) for r in rows]


def get_lead_messages(lead_id: str, limit: int = 30) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE lead_id = ? ORDER BY id ASC LIMIT ?",
            (lead_id, limit),
        ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            try:
                d["tool_calls"] = json.loads(d.get("tool_calls") or "[]")
            except Exception:
                d["tool_calls"] = []
            d["fallback_triggered"] = bool(d.get("fallback_triggered"))
            d["contradiction_detected"] = bool(d.get("contradiction_detected"))
            result.append(d)
        return result
