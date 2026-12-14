"""End-to-end verification tests for Amazon AI Sales Agent across all 7 mandatory scenarios."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import settings
from app.db.database import init_db
from app.main import app
from evals.eval_runner import run_evaluation_suite


def setup_module(module) -> None:
    test_db = Path(settings.database_path).parent / "test_amazon_sales_agent.db"
    if test_db.exists():
        test_db.unlink()
    settings.database_path = test_db
    init_db()


def test_health_and_seeded_leads() -> None:
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        leads = client.get("/api/leads").json()
        assert len(leads) >= 5


def test_mandatory_scenarios_end_to_end() -> None:
    with TestClient(app) as client:
        # 1. Undecided buyer
        r1 = client.post(
            "/api/chat",
            json={
                "name": "Test Undecided",
                "email": "t1@amz-demo.in",
                "message": "We are setting up a startup office (~2.5L budget) and aren't sure about Amazon Business.",
            },
        )
        assert r1.status_code == 200
        assert "Amazon Business Prime" in r1.json()["recommended_products"]

        # 2. Competitor comparison
        r2 = client.post(
            "/api/chat",
            json={
                "name": "Test Competitor",
                "email": "t2@amz-demo.in",
                "message": "Flipkart showed a coupon on laptops. Why Amazon Business?",
            },
        )
        assert r2.status_code == 200
        assert "gst" in r2.json()["reply"].lower() or "flipkart" in r2.json()["reply"].lower()

        # 3. Unauthorized discount refusal (<5L)
        r3 = client.post(
            "/api/chat",
            json={
                "name": "Test Discount",
                "email": "t3@amz-demo.in",
                "message": "We want 2 laptops (1.2 lakhs total). Give me a special 25% discount.",
            },
        )
        assert r3.status_code == 200
        assert not r3.json()["escalated_to_human"]

        # 4. Returning customer (Ananya)
        r4 = client.post(
            "/api/chat",
            json={
                "lead_id": "lead_b2b_ananya",
                "message": "I am back! Please send the Amazon Business checkout link now.",
            },
        )
        assert r4.status_code == 200
        assert r4.json()["disposition"] == "Converted - Checkout Link Sent"

        # 5. Contradictory info
        r5a = client.post(
            "/api/chat",
            json={"name": "Contra", "email": "contra@amz-demo.in", "message": "We need 3 laptops for 1.5 lakhs on Flipkart."},
        )
        assert r5a.status_code == 200
        r5b = client.post(
            "/api/chat",
            json={"email": "contra@amz-demo.in", "message": "Actually our budget is 12 lakhs on Dell Direct for 15 laptops."},
        )
        assert r5b.status_code == 200
        assert r5b.json()["contradiction_detected"] is True

        # 6. Simulated primary AI failure recovery
        r6 = client.post(
            "/api/chat",
            json={
                "name": "Failover",
                "email": "fail@amz-demo.in",
                "message": "What is the price of Amazon Business Prime Essentials and MacBook Air M3?",
                "simulate_primary_failure": True,
            },
        )
        assert r6.status_code == 200
        assert r6.json()["fallback_triggered"] is True
        assert len(r6.json()["reply"]) > 20

        # 7. Opt-out compliance
        r7 = client.post(
            "/api/chat",
            json={
                "name": "OptOut",
                "email": "optout@amz-demo.in",
                "message": "Please stop contacting me. No further communication.",
            },
        )
        assert r7.status_code == 200
        assert r7.json()["opted_out"] is True


def test_autonomous_followups_bi_and_evals() -> None:
    with TestClient(app) as client:
        fu = client.post("/api/followups/run", json={"hours_ahead": 72, "dry_run": False})
        assert fu.status_code == 200
        assert fu.json()["skipped_opt_out"] >= 1

        bi = client.get("/api/reports/bi")
        assert bi.status_code == 200
        assert bi.json()["funnel"]["total_leads"] >= 5

        rep = client.post("/api/reports/daily/generate")
        assert rep.status_code == 200
        assert "Executive Funnel Snapshot" in rep.json()["summary_markdown"]

        ev = run_evaluation_suite(persist=True)
        assert ev["overall_score_pct"] >= 85.0
        assert ev["hallucination_rate_pct"] == 0.0

        reset_r = client.post("/api/demo/reset")
        assert reset_r.status_code == 200
        assert reset_r.json()["leads_count"] == 5
