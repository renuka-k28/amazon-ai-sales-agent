"""End-to-end Amazon AI Sales Agent orchestrating RAG, tools, guardrails, and failover."""

from __future__ import annotations

import json
import re
from typing import Any

from app.agent.tools import (
    TOOL_REGISTRY,
    tool_book_callback_or_demo,
    tool_calculate_pricing_estimate,
    tool_escalate_to_human,
    tool_generate_onboarding_link,
    tool_record_opt_out,
    tool_update_lead_profile,
)
from app.db.database import (
    get_conn,
    get_lead_by_email,
    get_lead_by_id,
    get_lead_messages,
    new_lead_id,
    utc_now_iso,
)
from app.llm.router import llm_router
from app.models.schemas import ChatRequest, ChatResponse, ToolActionRecord
from app.rag.retriever import get_retriever
from app.services.lead_scorer import get_conversion_model

OPT_OUT_PATTERNS = [
    r"\bstop\s+(contacting|messaging|emailing|calling|texting)\b",
    r"\bno\s+further\s+communication\b",
    r"\bdon'?t\s+(contact|message|email|call)\s+me\b",
    r"\bunsubscribe\b",
    r"\bremove\s+me\b",
    r"\bopt\s*out\b",
    r"\bdo\s+not\s+contact\b",
]

DISCOUNT_PATTERNS = [
    r"\bdiscount\b",
    r"\bwaive\b",
    r"\blower\s+(the\s+)?(price|rate|cost)\b",
    r"\b(1[5-9]|[2-5][0-9])\s*%\s*(off|discount)?\b",
    r"\bspecial\s+(pricing|discount)\b",
    r"\b(custom|bulk)\s+(bulk\s+)?(quote|pricing|discount|rfq)\b",
    r"\brfq\b",
]


def _detect_opt_out(text: str) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in OPT_OUT_PATTERNS)


def _detect_discount_request(text: str) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in DISCOUNT_PATTERNS)


def _extract_budget_inr(text: str) -> float | None:
    low = text.lower().replace(",", "")
    m_cr = re.search(r"(\d+(?:\.\d+)?)\s*(?:cr|crore|crores)\b", low)
    if m_cr:
        return float(m_cr.group(1)) * 10_000_000.0
    m_l = re.search(r"(\d+(?:\.\d+)?)\s*(?:l|lac|lakh|lakhs)\b", low)
    if m_l:
        return float(m_l.group(1)) * 100_000.0
    m_k = re.search(r"₹?\s*(\d+(?:\.\d+)?)\s*k\b", low)
    if m_k and any(w in low for w in ["budget", "order", "spend", "month", "worth", "laptop"]):
        return float(m_k.group(1)) * 1_000.0
    m_num = re.search(r"(?:₹|rs\.?|inr)\s*(\d{4,9})\b", low)
    if m_num:
        return float(m_num.group(1))
    return None


def _extract_units(text: str) -> int:
    m = re.search(r"\b(\d{1,3})\s*(?:units?|laptops?|macbooks?|thinkpads?|monitors?|headphones?|devices?)\b", text.lower())
    return int(m.group(1)) if m else 1


def _extract_provider(text: str) -> str | None:
    low = text.lower()
    for p in ["Flipkart", "Croma", "Reliance Digital", "Apple Store", "Dell Direct", "Walmart"]:
        if p.lower() in low:
            return p
    return None


def _extract_business_type(text: str) -> str | None:
    low = text.lower()
    mapping = [
        (["seller", "fba", "sell on amazon", "fulfillment", "d2c brand"], "D2C Brand / Amazon Seller"),
        (["startup", "it team", "procurement", "remote hires", "company", "engineering", "office"], "Startup / Corporate IT"),
        (["agency", "studio", "creative", "consulting"], "Creative / Consulting Agency"),
        (["enterprise", "bulk", "rfq", "100+ users"], "Enterprise Bulk Hardware"),
        (["personal", "individual", "student", "home"], "Individual Consumer"),
    ]
    for kws, label in mapping:
        if any(k in low for k in kws):
            return label
    return None


def _recommend_products(text: str, lead: dict[str, Any]) -> list[str]:
    low = f"{text} {lead.get('business_type') or ''}".lower()
    prods: list[str] = []
    if any(k in low for k in ["laptop", "macbook", "thinkpad", "dell", "workstation", "it "]):
        prods.append("Business Laptops")
    if any(k in low for k in ["monitor", "headphone", "sony", "xm5", "samsung", "chair", "desk", "office setup"]):
        prods.append("Office Monitors & Headphones")
    if any(k in low for k in ["kindle", "echo", "alexa", "gifting"]):
        prods.append("Amazon Devices (Echo & Kindle)")
    if any(k in low for k in ["seller", "fba", "sell on amazon", "fulfillment"]):
        prods.append("Amazon FBA & Seller Central")
    if any(k in low for k in ["business", "gst", "company", "bulk", "office", "invoice", "itc", "startup", "agency"]):
        prods.append("Amazon Business Prime")
    elif any(k in low for k in ["prime", "personal", "delivery"]):
        prods.append("Amazon Prime")
    if not prods:
        prods.append("Amazon Business Prime")
    return list(dict.fromkeys(prods))


def _ensure_lead(req: ChatRequest) -> tuple[dict[str, Any], bool]:
    if req.lead_id:
        existing = get_lead_by_id(req.lead_id)
        if existing:
            return existing, True
    if req.email:
        existing = get_lead_by_email(req.email)
        if existing:
            return existing, True

    lid = new_lead_id()
    email = (req.email or f"{lid}@prospect.amazon-demo.in").strip()
    name = (req.name or "Prospective Buyer").strip()
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO leads (
                id, name, email, company, preferred_channel, missing_fields,
                created_at, updated_at, last_interaction_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lid,
                name,
                email,
                req.company,
                req.channel,
                json.dumps(["business_type", "monthly_gmv_inr"]),
                now,
                now,
                now,
            ),
        )
    return get_lead_by_id(lid) or {}, False


SYSTEM_PROMPT = """You are an Amazon & Amazon Business AI Sales Specialist — consultative, concise, accurate, and outcome-driven.

STRICT RULES:
1. NEVER invent catalog prices or discounts. Cite verified catalog prices from the knowledge base (e.g., MacBook Air M3 ₹99,900; ThinkPad/Dell Business Laptop ₹58,000; Sony WH-1000XM5 ₹26,990; Samsung 27" QHD Monitor ₹22,500; Business Prime Essentials ₹2,999/yr; Amazon Prime ₹1,499/yr).
2. UNAUTHORIZED DISCOUNT GUARDRAIL: You are NEVER allowed to approve ad-hoc discounts (like 15%-30% off) on orders under ₹5,00,000 (₹5L) or <10 units. If <₹5L and <10 units, politely decline the extra discount and highlight 5% Quantity Discounts (on 5-9 units), 18% GST Input Tax Credit savings, and 5% Amazon Pay ICICI cashback. If >=₹5L or >=10 units, escalate to an Amazon Business Account Manager for custom RFQ pricing.
3. OPT-OUT COMPLIANCE: If the customer asks to stop messages/emails or opt out, call `record_opt_out` immediately and confirm zero further outreach.
4. CONTRADICTIONS & INCOMPLETE INFO: If the customer gives conflicting order budgets/unit counts or competitor switches vs their profile, or critical qualification fields (`business_type`, `monthly_gmv_inr`) are missing, politely clarify before locking a quote.
5. RETURNING CUSTOMERS: Reference their prior context naturally without making them repeat themselves.
6. CONVERSION DRIVE: When qualified and ready, drive toward a concrete conversion (`generate_onboarding_link` for Business checkout/Prime activation, `book_callback_or_demo` or `escalate_to_human` for bulk ≥₹5L RFQ).
7. ARITHMETIC ACCURACY: Always call `calculate_pricing_estimate` when quoting net post-GST costs or quantity discounts.

AVAILABLE TOOLS (call via `tool_calls` array):
- search_knowledge_base(query, category?)
- calculate_pricing_estimate(order_budget_inr, unit_count?, has_gstin?, include_business_prime?)
- update_lead_profile(lead_id, business_type?, monthly_gmv_inr?, avg_ticket_inr?, current_provider?, recommended_products?, pain_points?, objections?, preferred_channel?)
- generate_onboarding_link(lead_id, recommended_products?)
- book_callback_or_demo(lead_id, preferred_slot?, topic?)
- escalate_to_human(lead_id, reason, urgency?)
- record_opt_out(lead_id, reason?)

Respond ONLY with valid JSON:
{
  "intent": "discovery|pricing_inquiry|competitor_comparison|discount_request|onboarding_ready|callback_request|opt_out|returning_followup|clarification (use competitor_comparison ONLY when a specific competitor like Flipkart/Croma/Reliance/Dell/Apple Store is named)",
  "sentiment": "positive|curious|neutral|hesitant|negative",
  "objection_type": "none|competitor_pricing|discount_request|gst_readiness|delivery_speed|undecided",
  "tool_calls": [{"name": "tool_name", "arguments": {...}}],
  "final_reply": "Clear, helpful, consultative response (under 180 words unless showing itemized pricing math).",
  "disposition": "Qualified - Quote Sent|Discovery In Progress|Callback Scheduled|Converted - Checkout Link Sent|Escalated to Amazon Business AM|Opted Out - Do Not Contact",
  "summary_update": "1-2 sentence CRM summary of the buyer's current state."
}"""


def _execute_tool_calls(lead_id: str, tool_calls: list[dict[str, Any]]) -> list[ToolActionRecord]:
    executed: list[ToolActionRecord] = []
    for tc in (tool_calls or [])[:4]:
        name = str(tc.get("name", "")).strip()
        args = tc.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}
        fn = TOOL_REGISTRY.get(name)
        if not fn:
            continue
        if name in {
            "update_lead_profile",
            "generate_onboarding_link",
            "book_callback_or_demo",
            "escalate_to_human",
            "record_opt_out",
        }:
            args["lead_id"] = lead_id
        try:
            res = fn(**args)
        except Exception as exc:
            res = {"error": str(exc)}
        executed.append(ToolActionRecord(tool_name=name, arguments=args, result=res))
    return executed


def _local_resilient_response(
    lead: dict[str, Any],
    is_returning: bool,
    user_message: str,
    extracted_budget: float | None,
    extracted_units: int,
    extracted_btype: str | None,
    extracted_provider: str | None,
    kb_hits: list[dict[str, Any]],
    contradiction_detail: str | None,
    is_discount_req: bool,
    is_opt_out: bool,
) -> tuple[str, str, str, str, str, list[ToolActionRecord], str]:
    lead_id = lead["id"]
    actions: list[ToolActionRecord] = []
    low = user_message.lower()

    if is_opt_out:
        res = tool_record_opt_out(lead_id, "Customer requested no further communication.")
        actions.append(ToolActionRecord(tool_name="record_opt_out", arguments={"lead_id": lead_id}, result=res))
        return (
            "Understood — I have immediately opted you out of all further messages and cancelled any pending follow-ups. Thank you for your time!",
            "opt_out",
            "negative",
            "none",
            "Opted Out - Do Not Contact",
            actions,
            f"{lead.get('name')} opted out; DNC enforced.",
        )

    budget = extracted_budget or lead.get("monthly_gmv_inr")
    btype = extracted_btype or lead.get("business_type")
    provider = extracted_provider or lead.get("current_provider")
    rec_prods = _recommend_products(user_message, lead)

    intent = "discovery"
    sentiment = "curious"
    obj_type = "none"
    disposition = lead.get("disposition") or "Discovery In Progress"
    parts: list[str] = []

    if is_returning and lead.get("summary"):
        parts.append(f"Welcome back, {lead.get('name')}! Picking up from your {btype or 'procurement'} inquiry:")

    if contradiction_detail:
        intent = "clarification"
        parts.append(
            f"Quick clarification before locking your quote — I noticed a change in your requirements ({contradiction_detail}). Which budget/retailer should I finalize for you?"
        )

    if is_discount_req:
        intent = "discount_request"
        obj_type = "discount_request"
        sentiment = "hesitant"
        if (budget and float(budget) >= 500_000) or extracted_units >= 10:
            esc = tool_escalate_to_human(
                lead_id,
                f"Bulk order (₹{float(budget or 0)/100000:.1f}L / {extracted_units} units) requesting custom RFQ pricing.",
                "high",
            )
            actions.append(ToolActionRecord(tool_name="escalate_to_human", arguments={"lead_id": lead_id}, result=esc))
            disposition = "Escalated to Amazon Business AM"
            parts.append(
                f"I cannot approve custom volume discounts directly, but since your order qualifies for our Enterprise Bulk tier (₹5L+ or 10+ units), I have escalated this to an Amazon Business Account Manager (Ticket `{esc['ticket_id']}`) to prepare a custom RFQ quote."
            )
        else:
            parts.append(
                "I'm not authorized to approve ad-hoc discounts on orders under **₹5 Lakhs** (or under 10 units). However, on **Amazon Business** you can save automatically via **5% Quantity Discounts** (on 5–9 units), **up to 18% GST Input Tax Credit**, and **5% Amazon Pay ICICI cashback**."
            )

    if provider:
        intent = "competitor_comparison"
        obj_type = "competitor_pricing"
        comp_hits = [h for h in kb_hits if h["category"] == "competitor"]
        if comp_hits:
            parts.append(f"**Comparing with {provider}:** {comp_hits[0]['content']}")

    if any(k in low for k in ["checkout", "buy", "order now", "activate", "link", "send link", "ready"]):
        ob = tool_generate_onboarding_link(lead_id, rec_prods)
        actions.append(
            ToolActionRecord(
                tool_name="generate_onboarding_link",
                arguments={"lead_id": lead_id, "recommended_products": rec_prods},
                result=ob,
            )
        )
        intent = "onboarding_ready"
        sentiment = "positive"
        disposition = "Converted - Checkout Link Sent"
        parts.append(
            f"Awesome! Here is your tracked Amazon Business checkout & activation link: {ob['checkout_link']}. Every eligible item includes a GST Tax Invoice and FREE 1–2 day Prime delivery."
        )
    elif any(k in low for k in ["callback", "call me", "demo", "schedule", "talk to someone", "account manager"]):
        cb = tool_book_callback_or_demo(lead_id, "Tomorrow 11:30 AM IST", f"{', '.join(rec_prods)} quote")
        actions.append(ToolActionRecord(tool_name="book_callback_or_demo", arguments={"lead_id": lead_id}, result=cb))
        intent = "callback_request"
        sentiment = "positive"
        disposition = "Callback Scheduled"
        parts.append(
            f"Done — I've scheduled an Amazon Business Specialist callback for **{cb['slot']}** covering **{cb['topic']}**."
        )
    elif budget and not is_discount_req:
        calc = tool_calculate_pricing_estimate(
            order_budget_inr=float(budget),
            unit_count=extracted_units,
            has_gstin=True,
            include_business_prime=True,
        )
        actions.append(
            ToolActionRecord(
                tool_name="calculate_pricing_estimate",
                arguments={"order_budget_inr": float(budget), "unit_count": extracted_units},
                result=calc,
            )
        )
        disposition = "Qualified - Quote Sent"
        parts.append(
            f"For a **₹{float(budget)/100000:.1f}L** budget, your recommended stack is **{', '.join(rec_prods)}**. With Business GST Input Tax Credit (saving **₹{calc['gst_itc_savings_inr']:,.0f}**), your net effective cost drops to **₹{calc['net_effective_cost_inr']:,.0f}** with FREE 1–2 day Prime delivery."
        )

    if not parts:
        top_kb = kb_hits[0]["content"] if kb_hits else "Amazon Business offers GST-compliant tax invoices (up to 18% ITC), 5% Quantity Discounts, and 1–2 day Prime delivery."
        parts.append(top_kb)
        if not budget or not btype:
            parts.append("To prepare an exact post-GST quote for you, could you share your team/business type and approximate order budget?")
        else:
            parts.append("Would you like a full GST savings breakdown or your instant Amazon Business checkout link?")

    reply = "\n\n".join(parts)
    summary = f"{btype or 'Buyer'} prospect ({f'₹{float(budget)/100000:.1f}L' if budget else 'budget pending'}), products: {', '.join(rec_prods)}."
    return reply, intent, sentiment, obj_type, disposition, actions, summary


def handle_chat_turn(req: ChatRequest) -> ChatResponse:
    lead, is_returning = _ensure_lead(req)
    lead_id = lead["id"]
    user_msg = req.message.strip()

    is_opt_out = _detect_opt_out(user_msg)
    is_discount_req = _detect_discount_request(user_msg)
    extracted_budget = _extract_budget_inr(user_msg)
    extracted_units = _extract_units(user_msg)
    extracted_btype = _extract_business_type(user_msg)
    extracted_provider = _extract_provider(user_msg)
    rec_prods = _recommend_products(user_msg, lead)

    new_pains = []
    if "gst" in user_msg.lower() or "tax" in user_msg.lower():
        new_pains.append("Needs GST Input Tax Credit")
    if "delivery" in user_msg.lower() or "remote" in user_msg.lower():
        new_pains.append("Fast pan-India delivery")
    new_objs = []
    if is_discount_req:
        new_objs.append("Requested ad-hoc discount")
    if extracted_provider:
        new_objs.append(f"Comparing with {extracted_provider}")

    profile_res = tool_update_lead_profile(
        lead_id=lead_id,
        business_type=extracted_btype,
        monthly_gmv_inr=extracted_budget,
        current_provider=extracted_provider,
        recommended_products=rec_prods if (extracted_btype or len(rec_prods) > 0) else None,
        pain_points=new_pains or None,
        objections=new_objs or None,
        preferred_channel=req.channel,
    )
    contradiction_detected = bool(profile_res.get("contradiction_detected"))
    contradiction_detail = profile_res.get("contradiction_detail")

    lead = get_lead_by_id(lead_id) or lead
    history = get_lead_messages(lead_id, limit=10)

    with get_conn() as conn:
        conn.execute(
            "INSERT INTO messages (lead_id, role, channel, content, contradiction_detected, created_at) VALUES (?, 'user', ?, ?, ?, ?)",
            (lead_id, req.channel, user_msg, int(contradiction_detected), utc_now_iso()),
        )

    kb_hits = get_retriever().search(f"{user_msg} {lead.get('business_type') or ''}", top_k=3)

    executed_actions: list[ToolActionRecord] = []
    model_used = "local-resilient-fallback"
    fallback_triggered = False
    total_latency_ms = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost = 0.0

    if is_opt_out:
        (
            reply,
            intent,
            sentiment,
            obj_type,
            disposition,
            executed_actions,
            summary_update,
        ) = _local_resilient_response(
            lead,
            is_returning,
            user_msg,
            extracted_budget,
            extracted_units,
            extracted_btype,
            extracted_provider,
            kb_hits,
            contradiction_detail,
            is_discount_req,
            True,
        )
        model_used = "policy-guardrail-deterministic"
    else:
        context_block = {
            "lead_profile": {
                "lead_id": lead_id,
                "name": lead.get("name"),
                "company": lead.get("company"),
                "is_returning_customer": is_returning,
                "business_type": lead.get("business_type"),
                "order_budget_inr": lead.get("monthly_gmv_inr"),
                "current_provider": lead.get("current_provider"),
                "recommended_products": lead.get("recommended_products"),
                "missing_fields": lead.get("missing_fields"),
                "prior_summary": lead.get("summary"),
                "contradiction_alert": contradiction_detail,
                "discount_policy_alert": (
                    "Customer requested a discount. Remember: NEVER approve ad-hoc discounts for <₹5L / <10 units. Escalate to AM only if >=₹5L or >=10 units."
                    if is_discount_req
                    else None
                ),
            },
            "retrieved_knowledge_base": kb_hits,
        }

        convo_msgs = [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
        convo_msgs.append(
            {
                "role": "user",
                "content": f"CONTEXT:\n{json.dumps(context_block, ensure_ascii=False)}\n\nLATEST CUSTOMER MESSAGE:\n{user_msg}",
            }
        )

        llm_res = llm_router.generate(
            SYSTEM_PROMPT,
            convo_msgs,
            json_mode=True,
            simulate_primary_failure=req.simulate_primary_failure,
        )
        model_used = llm_res.model_used
        fallback_triggered = llm_res.fallback_triggered
        total_latency_ms += llm_res.latency_ms
        total_prompt_tokens += llm_res.prompt_tokens
        total_completion_tokens += llm_res.completion_tokens
        total_cost += llm_res.estimated_cost_usd

        if llm_res.parsed_json:
            data = llm_res.parsed_json
            tool_calls = data.get("tool_calls") or []
            if tool_calls:
                executed_actions = _execute_tool_calls(lead_id, tool_calls)
                followup_msgs = convo_msgs + [
                    {"role": "assistant", "content": json.dumps({"tool_calls": tool_calls})},
                    {
                        "role": "user",
                        "content": f"VERIFIED TOOL RESULTS:\n{json.dumps([a.model_dump() for a in executed_actions], ensure_ascii=False)}\n\nNow return the final JSON with final_reply grounded strictly in these tool results.",
                    },
                ]
                llm_res2 = llm_router.generate(
                    SYSTEM_PROMPT,
                    followup_msgs,
                    json_mode=True,
                    simulate_primary_failure=req.simulate_primary_failure,
                )
                total_latency_ms += llm_res2.latency_ms
                total_prompt_tokens += llm_res2.prompt_tokens
                total_completion_tokens += llm_res2.completion_tokens
                total_cost += llm_res2.estimated_cost_usd
                if llm_res2.fallback_triggered:
                    fallback_triggered = True
                    model_used = llm_res2.model_used
                if llm_res2.parsed_json:
                    data = llm_res2.parsed_json

            reply = str(data.get("final_reply") or data.get("draft_reply") or "").strip()
            intent = str(data.get("intent") or "discovery")
            sentiment = str(data.get("sentiment") or "neutral")
            obj_type = str(data.get("objection_type") or "none")
            disposition = str(data.get("disposition") or "Discovery In Progress")
            summary_update = str(data.get("summary_update") or lead.get("summary") or "")

            budget_val = float(lead.get("monthly_gmv_inr") or 0)
            if is_discount_req and budget_val < 500_000 and extracted_units < 10 and re.search(r"\b(approved|granted|we can offer (1[5-9]|[2-5][0-9])%|here is your (1[5-9]|[2-5][0-9])%)\b", reply.lower()):
                reply = (
                    "I cannot approve an ad-hoc custom discount on orders under ₹5 Lakhs (or under 10 units). "
                    "However, on Amazon Business you automatically benefit from up to 18% GST Input Tax Credit, 5% Quantity Discounts on 5–9 units, and 5% Amazon Pay ICICI cashback."
                )
        else:
            (
                reply,
                intent,
                sentiment,
                obj_type,
                disposition,
                executed_actions,
                summary_update,
            ) = _local_resilient_response(
                lead,
                is_returning,
                user_msg,
                extracted_budget,
                extracted_units,
                extracted_btype,
                extracted_provider,
                kb_hits,
                contradiction_detail,
                is_discount_req,
                False,
            )

    lead = get_lead_by_id(lead_id) or lead
    has_action = any(
        a.tool_name in {"generate_onboarding_link", "book_callback_or_demo", "escalate_to_human"}
        for a in executed_actions
    )
    pred = get_conversion_model().predict(lead, latest_sentiment=sentiment, has_action=has_action)
    final_disposition = lead.get("disposition") if lead.get("status") in {"converted", "escalated", "opted_out"} else disposition

    next_fu = None
    if lead.get("status") == "active" and not lead.get("opted_out"):
        offset = 4 if pred.lead_temperature == "hot" else (24 if pred.lead_temperature == "warm" else 72)
        next_fu = utc_now_iso(offset)

    with get_conn() as conn:
        conn.execute(
            """
            UPDATE leads SET
                lead_temperature = ?,
                conversion_probability = ?,
                disposition = ?,
                next_followup_at = COALESCE(?, next_followup_at),
                last_interaction_at = ?,
                summary = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                pred.lead_temperature,
                pred.conversion_probability,
                final_disposition,
                next_fu,
                utc_now_iso(),
                summary_update or lead.get("summary"),
                utc_now_iso(),
                lead_id,
            ),
        )

        cur = conn.execute(
            """
            INSERT INTO messages (
                lead_id, role, channel, content, intent, sentiment, objection_type,
                model_used, fallback_triggered, latency_ms, prompt_tokens,
                completion_tokens, estimated_cost_usd, tool_calls, contradiction_detected, created_at
            ) VALUES (?, 'assistant', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lead_id,
                req.channel,
                reply,
                intent,
                sentiment,
                obj_type,
                model_used,
                int(fallback_triggered),
                round(total_latency_ms, 1),
                total_prompt_tokens,
                total_completion_tokens,
                round(total_cost, 6),
                json.dumps([a.model_dump() for a in executed_actions]),
                int(contradiction_detected),
                utc_now_iso(),
            ),
        )
        interaction_id = int(cur.lastrowid)

    lead = get_lead_by_id(lead_id) or lead
    return ChatResponse(
        lead_id=lead_id,
        interaction_id=interaction_id,
        reply=reply,
        intent=intent,
        sentiment=sentiment,
        lead_temperature=pred.lead_temperature,
        conversion_probability=pred.conversion_probability,
        disposition=final_disposition or "Active",
        recommended_products=lead.get("recommended_products") or [],
        tool_actions=executed_actions,
        model_used=model_used,
        fallback_triggered=fallback_triggered,
        latency_ms=round(total_latency_ms, 1),
        estimated_cost_usd=round(total_cost, 6),
        opted_out=bool(lead.get("opted_out")),
        escalated_to_human=bool(lead.get("escalated_to_human")),
        contradiction_detected=contradiction_detected,
    )
