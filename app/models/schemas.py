"""Pydantic schemas for API requests, responses, agent tools, and reporting."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class LeadCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    email: str = Field(..., min_length=3, max_length=160)
    company: str | None = None
    phone: str | None = None
    business_type: str | None = None
    monthly_gmv_inr: float | None = None
    current_provider: str | None = None
    preferred_channel: Literal["web", "email", "whatsapp", "phone"] = "web"
    consent_marketing: bool = True
    initial_message: str | None = None


class ChatRequest(BaseModel):
    lead_id: str | None = None
    email: str | None = None
    name: str | None = None
    company: str | None = None
    channel: Literal["web", "email", "whatsapp"] = "web"
    message: str = Field(..., min_length=1, max_length=4000)
    simulate_primary_failure: bool | None = None


class RuntimeConfigUpdate(BaseModel):
    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    openrouter_api_key: str | None = None
    simulate_primary_failure: bool | None = None


class FollowupRunRequest(BaseModel):
    hours_ahead: int = Field(default=24, ge=0, le=720)
    dry_run: bool = False


class InteractionFeedback(BaseModel):
    interaction_id: int
    human_rating: int = Field(..., ge=1, le=5)
    issue_tag: str | None = None
    correction_note: str | None = None


class ToolActionRecord(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


class ChatResponse(BaseModel):
    lead_id: str
    interaction_id: int
    reply: str
    intent: str
    sentiment: str
    lead_temperature: str
    conversion_probability: float
    disposition: str
    recommended_products: list[str]
    tool_actions: list[ToolActionRecord]
    model_used: str
    fallback_triggered: bool
    latency_ms: float
    estimated_cost_usd: float
    opted_out: bool
    escalated_to_human: bool
    contradiction_detected: bool
