"""FastAPI entrypoint for the Amazon End-to-End AI Sales Agent."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.agent.sales_agent import handle_chat_turn
from app.config import BASE_DIR, settings
from app.db.database import (
    get_conn,
    get_lead_by_id,
    get_lead_messages,
    init_db,
    list_leads,
    new_lead_id,
    seed_demo_data_if_empty,
    utc_now_iso,
)
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    FollowupRunRequest,
    InteractionFeedback,
    LeadCreate,
    RuntimeConfigUpdate,
)
from app.services.followup_engine import list_followups, run_autonomous_followups
from app.services.reporting_service import (
    compute_bi_metrics,
    generate_daily_management_report,
    list_daily_reports,
)
from evals.benchmark_models import run_benchmarks
from evals.eval_runner import list_eval_runs, run_evaluation_suite

STATIC_DIR = Path(__file__).resolve().parent / "static"


async def _background_scheduler() -> None:
    interval_sec = max(settings.auto_report_interval_minutes, 5) * 60
    while True:
        await asyncio.sleep(interval_sec)
        try:
            generate_daily_management_report()
        except Exception:
            pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    if not list_daily_reports(limit=1):
        generate_daily_management_report()
    task = asyncio.create_task(_background_scheduler())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "app": settings.app_name,
        "gemini_configured": bool(settings.gemini_api_key),
        "groq_configured": bool(settings.groq_api_key),
        "openrouter_configured": bool(settings.openrouter_api_key),
        "simulate_primary_failure": settings.simulate_primary_failure,
    }


@app.post("/api/config")
def update_config(payload: RuntimeConfigUpdate) -> dict[str, Any]:
    settings.update_runtime_keys(
        gemini_api_key=payload.gemini_api_key,
        groq_api_key=payload.groq_api_key,
        openrouter_api_key=payload.openrouter_api_key,
        simulate_primary_failure=payload.simulate_primary_failure,
    )
    return health_check()


@app.post("/api/demo/reset")
def api_reset_demo() -> dict[str, Any]:
    with get_conn() as conn:
        conn.executescript(
            """
            DELETE FROM followups;
            DELETE FROM actions;
            DELETE FROM messages;
            DELETE FROM leads;
            DELETE FROM daily_reports;
            """
        )
    seed_demo_data_if_empty()
    generate_daily_management_report()
    return {"reset": True, "leads_count": len(list_leads())}


@app.get("/api/leads")
def api_list_leads() -> list[dict[str, Any]]:
    return list_leads()


@app.post("/api/leads")
def api_create_lead(payload: LeadCreate) -> dict[str, Any]:
    lid = new_lead_id()
    now = utc_now_iso()
    with get_conn() as conn:
        try:
            conn.execute(
                """
                INSERT INTO leads (
                    id, name, email, company, phone, business_type, monthly_gmv_inr,
                    current_provider, preferred_channel, consent_marketing, next_followup_at,
                    last_interaction_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lid,
                    payload.name,
                    payload.email,
                    payload.company,
                    payload.phone,
                    payload.business_type,
                    payload.monthly_gmv_inr,
                    payload.current_provider,
                    payload.preferred_channel,
                    int(payload.consent_marketing),
                    utc_now_iso(2),
                    now,
                    now,
                    now,
                ),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not create lead: {exc}")

    if payload.initial_message:
        handle_chat_turn(
            ChatRequest(
                lead_id=lid,
                email=payload.email,
                name=payload.name,
                company=payload.company,
                channel=payload.preferred_channel if payload.preferred_channel != "phone" else "web",
                message=payload.initial_message,
            )
        )
    return get_lead_by_id(lid) or {"id": lid}


@app.get("/api/leads/{lead_id}")
def api_get_lead(lead_id: str) -> dict[str, Any]:
    lead = get_lead_by_id(lead_id)
    if not lead:
        raise HTTPException(status_code=404, detail="Lead not found")
    return {
        "lead": lead,
        "messages": get_lead_messages(lead_id, limit=50),
    }


@app.post("/api/chat", response_model=ChatResponse)
def api_chat(req: ChatRequest) -> ChatResponse:
    return handle_chat_turn(req)


@app.post("/api/feedback")
def api_feedback(payload: InteractionFeedback) -> dict[str, Any]:
    with get_conn() as conn:
        conn.execute(
            "UPDATE messages SET human_rating = ?, issue_tag = ?, correction_note = ? WHERE id = ?",
            (payload.human_rating, payload.issue_tag, payload.correction_note, payload.interaction_id),
        )
    return {"saved": True, "interaction_id": payload.interaction_id}


@app.get("/api/followups")
def api_list_followups() -> list[dict[str, Any]]:
    return list_followups()


@app.post("/api/followups/run")
def api_run_followups(payload: FollowupRunRequest) -> dict[str, Any]:
    return run_autonomous_followups(hours_ahead=payload.hours_ahead, dry_run=payload.dry_run)


@app.get("/api/reports/bi")
def api_bi_metrics() -> dict[str, Any]:
    return compute_bi_metrics()


@app.get("/api/reports/daily")
def api_list_daily_reports() -> list[dict[str, Any]]:
    return list_daily_reports()


@app.post("/api/reports/daily/generate")
def api_generate_daily_report() -> dict[str, Any]:
    return generate_daily_management_report()


@app.get("/api/reports/daily/latest.md")
def api_latest_report_md() -> PlainTextResponse:
    path = BASE_DIR / "reports" / "latest_daily_report.md"
    if not path.exists():
        generate_daily_management_report()
    return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown")


@app.get("/api/evals")
def api_get_evals() -> list[dict[str, Any]]:
    return list_eval_runs()


@app.post("/api/evals/run")
def api_run_evals() -> dict[str, Any]:
    return run_evaluation_suite(persist=True)


@app.get("/api/benchmarks")
def api_benchmarks() -> dict[str, Any]:
    return run_benchmarks()
