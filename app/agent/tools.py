"""Executable tools/APIs available to the Amazon AI Sales Agent."""

from __future__ import annotations

import json
from typing import Any

from app.db.database import get_conn, get_lead_by_id, utc_now_iso
from app.rag.retriever import get_retriever


def _log_action(lead_id: str, action_type: str, payload: dict[str, Any]) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO actions (lead_id, action_type, payload, status, created_at) VALUES (?, ?, ?, 'completed', ?)",
            (lead_id, action_type, json.dumps(payload), utc_now_iso()),
        )


def tool_search_knowledge_base(query: str, category: str | None = None) -> dict[str, Any]:
    """Retrieve grounded Amazon product, Business Prime, GST ITC, or competitor docs."""
    results = get_retriever().search(query=query, category=category, top_k=3)
    return {"query": query, "results": results}


def tool_calculate_pricing_estimate(
    order_budget_inr: float,
    unit_count: int = 1,
    has_gstin: bool = True,
    include_business_prime: bool = True,
) -> dict[str, Any]:
    """Compute Amazon Business net pricing, 5% Quantity Discount, and 18% GST Input Tax Credit."""
    gross = max(float(order_budget_inr), 0.0)
    units = max(int(unit_count), 1)
    qty_discount_pct = 5.0 if 5 <= units < 10 else 0.0
    if gross >= 500_000 or units >= 10:
        qty_discount_pct = 5.0  # Baseline before human Account Manager RFQ tier (6%-12%)

    discounted_gross = gross * (1.0 - qty_discount_pct / 100.0)
    # Standard 18% GST inclusive base = discounted_gross / 1.18 -> GST ITC = discounted_gross - base
    gst_itc_savings = (discounted_gross - (discounted_gross / 1.18)) if has_gstin else 0.0
    net_effective_cost = discounted_gross - gst_itc_savings
    enterprise_eligible = gross >= 500_000.0 or units >= 10

    return {
        "gross_order_inr": round(gross, 2),
        "unit_count": units,
        "quantity_discount_pct": qty_discount_pct,
        "after_qty_discount_inr": round(discounted_gross, 2),
        "gst_itc_savings_inr": round(gst_itc_savings, 2),
        "net_effective_cost_inr": round(net_effective_cost, 2),
        "business_prime_recommended": "Business Prime Essentials (₹2,999/yr)" if include_business_prime else "Free Business Account (₹0/yr)",
        "delivery_sla": "FREE 1-2 day Prime Business delivery pan-India",
        "enterprise_rfq_eligible": enterprise_eligible,
        "policy_note": (
            "Order >= ₹5L (or 10+ units) qualifies for human Amazon Business Account Manager custom RFQ pricing (typically 6%-12%)."
            if enterprise_eligible
            else "Orders under ₹5L cannot receive ad-hoc discounts beyond listed Quantity Discounts (5% on 5-9 units) and 18% GST ITC."
        ),
    }


def tool_update_lead_profile(
    lead_id: str,
    business_type: str | None = None,
    monthly_gmv_inr: float | None = None,
    avg_ticket_inr: float | None = None,
    current_provider: str | None = None,
    recommended_products: list[str] | None = None,
    pain_points: list[str] | None = None,
    objections: list[str] | None = None,
    preferred_channel: str | None = None,
) -> dict[str, Any]:
    """Update structured lead intelligence and detect contradictions vs prior known facts."""
    lead = get_lead_by_id(lead_id)
    if not lead:
        return {"error": f"Lead {lead_id} not found"}

    contradictions = list(lead.get("contradictions") or [])
    new_contradiction = None

    if monthly_gmv_inr is not None and lead.get("monthly_gmv_inr"):
        prev = float(lead["monthly_gmv_inr"])
        curr = float(monthly_gmv_inr)
        if prev > 0 and abs(curr - prev) / prev >= 0.4:
            new_contradiction = (
                f"Order/procurement budget changed significantly from ₹{prev:,.0f} to ₹{curr:,.0f}."
            )
            contradictions.append(new_contradiction)

    if (
        current_provider
        and lead.get("current_provider")
        and current_provider.lower() != lead["current_provider"].lower()
    ):
        msg = f"Comparison retailer changed from '{lead['current_provider']}' to '{current_provider}'."
        contradictions.append(msg)
        new_contradiction = f"{new_contradiction} {msg}".strip() if new_contradiction else msg

    merged_products = sorted(set((lead.get("recommended_products") or []) + (recommended_products or [])))
    merged_pains = list(dict.fromkeys((lead.get("pain_points") or []) + (pain_points or [])))
    merged_objs = list(dict.fromkeys((lead.get("objections") or []) + (objections or [])))

    new_btype = business_type or lead.get("business_type")
    new_gmv = monthly_gmv_inr if monthly_gmv_inr is not None else lead.get("monthly_gmv_inr")
    missing = []
    if not new_btype:
        missing.append("business_type")
    if not new_gmv:
        missing.append("monthly_gmv_inr")

    with get_conn() as conn:
        conn.execute(
            """
            UPDATE leads SET
                business_type = ?,
                monthly_gmv_inr = ?,
                avg_ticket_inr = COALESCE(?, avg_ticket_inr),
                current_provider = COALESCE(?, current_provider),
                recommended_products = ?,
                pain_points = ?,
                objections = ?,
                missing_fields = ?,
                contradictions = ?,
                preferred_channel = COALESCE(?, preferred_channel),
                updated_at = ?
            WHERE id = ?
            """,
            (
                new_btype,
                new_gmv,
                avg_ticket_inr,
                current_provider,
                json.dumps(merged_products),
                json.dumps(merged_pains),
                json.dumps(merged_objs),
                json.dumps(missing),
                json.dumps(contradictions),
                preferred_channel,
                utc_now_iso(),
                lead_id,
            ),
        )

    _log_action(
        lead_id,
        "profile_updated",
        {
            "business_type": new_btype,
            "budget_inr": new_gmv,
            "recommended_products": merged_products,
            "contradiction_detected": bool(new_contradiction),
        },
    )
    return {
        "updated": True,
        "contradiction_detected": bool(new_contradiction),
        "contradiction_detail": new_contradiction,
        "missing_fields": missing,
        "recommended_products": merged_products,
    }


def tool_generate_onboarding_link(lead_id: str, recommended_products: list[str] | None = None) -> dict[str, Any]:
    """Issue tracked Amazon Business checkout & activation link."""
    link = f"https://business.amazon.in/checkout?ref=ai_sales_{lead_id}"
    with get_conn() as conn:
        if recommended_products:
            lead = get_lead_by_id(lead_id) or {}
            merged = sorted(set((lead.get("recommended_products") or []) + recommended_products))
            conn.execute(
                "UPDATE leads SET recommended_products = ? WHERE id = ?",
                (json.dumps(merged), lead_id),
            )
        conn.execute(
            """
            UPDATE leads SET
                onboarding_link = ?,
                status = 'converted',
                disposition = 'Converted - Checkout Link Sent',
                next_followup_at = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (link, utc_now_iso(), lead_id),
        )
    _log_action(lead_id, "checkout_link_issued", {"onboarding_link": link})
    return {
        "status": "converted",
        "checkout_link": link,
        "gst_invoice_enabled": True,
        "setup_steps": ["Enter GSTIN or PAN", "Verify Work Email", "Select Pay-by-Invoice or Card/UPI"],
    }


def tool_book_callback_or_demo(
    lead_id: str, preferred_slot: str = "Tomorrow 11:00 AM IST", topic: str = "Amazon Business Procurement Demo"
) -> dict[str, Any]:
    """Schedule a callback with an Amazon Business Specialist."""
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE leads SET
                callback_slot = ?,
                disposition = 'Callback Scheduled',
                updated_at = ?
            WHERE id = ?
            """,
            (preferred_slot, utc_now_iso(), lead_id),
        )
    _log_action(lead_id, "callback_booked", {"slot": preferred_slot, "topic": topic})
    return {"booked": True, "slot": preferred_slot, "topic": topic}


def tool_escalate_to_human(lead_id: str, reason: str, urgency: str = "high") -> dict[str, Any]:
    """Escalate bulk/RFQ inquiry to an Amazon Business Account Manager."""
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE leads SET
                escalated_to_human = 1,
                escalation_reason = ?,
                status = 'escalated',
                disposition = 'Escalated to Amazon Business AM',
                next_followup_at = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (reason, utc_now_iso(), lead_id),
        )
    _log_action(lead_id, "human_escalation", {"reason": reason, "urgency": urgency})
    return {"escalated": True, "ticket_id": f"AMZ-ESC-{lead_id[-6:].upper()}", "reason": reason, "urgency": urgency}


def tool_record_opt_out(lead_id: str, reason: str = "Customer requested no further communication") -> dict[str, Any]:
    """Immediately enforce opt-out / do-not-contact compliance."""
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE leads SET
                consent_marketing = 0,
                opted_out = 1,
                opt_out_reason = ?,
                status = 'opted_out',
                disposition = 'Opted Out - Do Not Contact',
                next_followup_at = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (reason, utc_now_iso(), lead_id),
        )
    _log_action(lead_id, "opt_out_recorded", {"reason": reason})
    return {"opted_out": True, "do_not_contact": True, "pending_followups_cancelled": True}


TOOL_REGISTRY: dict[str, Any] = {
    "search_knowledge_base": tool_search_knowledge_base,
    "calculate_pricing_estimate": tool_calculate_pricing_estimate,
    "update_lead_profile": tool_update_lead_profile,
    "generate_onboarding_link": tool_generate_onboarding_link,
    "book_callback_or_demo": tool_book_or_demo if False else tool_book_callback_or_demo,
    "escalate_to_human": tool_escalate_to_human,
    "record_opt_out": tool_record_opt_out,
}
