"""Lead qualification and conversion probability predictor using scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class QualificationPrediction:
    conversion_probability: float
    lead_temperature: str
    qualification_tier: str
    top_drivers: list[str]


class LeadConversionModel:
    """Calibrated logistic regression model trained on synthetic Amazon procurement funnel outcomes."""

    def __init__(self) -> None:
        rng = np.random.default_rng(42)
        n = 400
        budget = rng.uniform(0.2, 4.5, n)
        fit = rng.uniform(0.0, 1.0, n)
        depth = rng.uniform(0.1, 1.0, n)
        sent = rng.uniform(-0.8, 1.0, n)
        price_obj = rng.integers(0, 2, n)
        action = rng.integers(0, 2, n)
        opted_out = rng.binomial(1, 0.08, n)

        X = np.column_stack([budget, fit, depth, sent, price_obj, action, opted_out])
        logits = (
            -1.35
            + 0.45 * budget
            + 1.30 * fit
            + 0.90 * depth
            + 0.85 * sent
            - 0.70 * price_obj
            + 1.65 * action
            - 5.0 * opted_out
        )
        probs = 1.0 / (1.0 + np.exp(-logits))
        y = (probs > rng.uniform(0.15, 0.85, n)).astype(int)

        self.model = LogisticRegression(random_state=42)
        self.model.fit(X, y)

    def predict(
        self,
        lead: dict[str, Any],
        latest_sentiment: str = "neutral",
        has_action: bool = False,
    ) -> QualificationPrediction:
        if lead.get("opted_out"):
            return QualificationPrediction(
                conversion_probability=0.02,
                lead_temperature="cold",
                qualification_tier="Opted Out",
                top_drivers=["Buyer opted out of communication"],
            )

        budget_inr = float(lead.get("monthly_gmv_inr") or 50_000.0)
        budget_feat = float(np.log1p(max(budget_inr, 0.0) / 50_000.0))

        has_btype = bool(lead.get("business_type"))
        has_prods = len(lead.get("recommended_products") or []) > 0
        fit_feat = 0.5 * float(has_btype) + 0.5 * float(has_prods)

        missing_count = len(lead.get("missing_fields") or [])
        depth_feat = max(0.2, 1.0 - 0.2 * missing_count)

        sent_map = {"positive": 0.9, "curious": 0.4, "neutral": 0.0, "hesitant": -0.3, "negative": -0.8}
        sent_feat = sent_map.get(latest_sentiment, 0.0)

        objs = " ".join(lead.get("objections") or []).lower()
        price_obj = 1.0 if ("discount" in objs or "cheaper" in objs or "coupon" in objs) else 0.0

        action_feat = 1.0 if (has_action or lead.get("onboarding_link") or lead.get("callback_slot")) else 0.0

        X_pred = np.array([[budget_feat, fit_feat, depth_feat, sent_feat, price_obj, action_feat, 0.0]])
        prob = float(self.model.predict_proba(X_pred)[0][1])
        prob = round(min(max(prob, 0.03), 0.97), 3)

        if prob >= 0.68:
            temp = "hot"
        elif prob >= 0.38:
            temp = "warm"
        else:
            temp = "cold"

        if budget_inr >= 500_000:
            tier = "Enterprise Bulk RFQ"
        elif budget_inr >= 150_000:
            tier = "Growth Business"
        else:
            tier = "Standard / Self-Serve"

        drivers: list[str] = []
        if budget_inr >= 500_000:
            drivers.append(f"High Order Value (₹{budget_inr/100000:.1f}L) - Bulk RFQ eligible")
        elif budget_inr >= 150_000:
            drivers.append(f"Strong Business Budget (₹{budget_inr/100000:.1f}L)")
        if has_prods:
            drivers.append("Clear catalog & Business Prime fit")
        if price_obj:
            drivers.append("Active price/competitor objection")
        if action_feat:
            drivers.append("High-intent checkout/callback step taken")
        if not drivers:
            drivers.append("Early discovery stage")

        return QualificationPrediction(
            conversion_probability=prob,
            lead_temperature=temp,
            qualification_tier=tier,
            top_drivers=drivers[:3],
        )


@lru_cache(maxsize=1)
def get_conversion_model() -> LeadConversionModel:
    return LeadConversionModel()
