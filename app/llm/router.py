"""Multi-model LLM router with automatic failover, cost/latency tracking, and failure simulation."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import settings

MODEL_COST_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-flash-lite-latest": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "meta-llama/llama-3.3-70b-instruct:free": (0.0, 0.0),
    "local-resilient-fallback": (0.0, 0.0),
}


@dataclass
class LLMCallResult:
    content: str
    parsed_json: dict[str, Any] | None
    model_used: str
    fallback_triggered: bool
    failure_reason: str | None
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = MODEL_COST_PER_1M.get(model, (0.15, 0.50))
    cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return round(cost, 6)


def _extract_json_block(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


class MultiModelRouter:
    """Routes LLM calls across Gemini Flash-Lite -> Gemini 3.1 Flash-Lite -> Groq -> OpenRouter -> local fallback."""

    def __init__(self, timeout_seconds: float = 20.0) -> None:
        self.timeout_seconds = timeout_seconds

    def _call_gemini(
        self, system_prompt: str, messages: list[dict[str, str]], json_mode: bool = True, model_override: str | None = None, timeout_override: float | None = None
    ) -> tuple[str, int, int]:
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY not configured")
        model = model_override or settings.gemini_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "X-goog-api-key": settings.gemini_api_key,
        }
        contents = []
        for m in messages:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})

        gen_cfg: dict[str, Any] = {"temperature": 0.35, "maxOutputTokens": 900}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        with httpx.Client(timeout=timeout_override or self.timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:250]}")
            data = resp.json()

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned no candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        usage = data.get("usageMetadata", {})
        return (
            text,
            int(usage.get("promptTokenCount", max(1, len(system_prompt) // 4))),
            int(usage.get("candidatesTokenCount", max(1, len(text) // 4))),
        )

    def _call_openai_compat(
        self,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        messages: list[dict[str, str]],
        json_mode: bool = True,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[str, int, int]:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        if extra_headers:
            headers.update(extra_headers)
        full_msgs = [{"role": "system", "content": system_prompt}] + messages
        payload: dict[str, Any] = {
            "model": model,
            "messages": full_msgs,
            "temperature": 0.35,
            "max_tokens": 900,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"{model} HTTP {resp.status_code}: {resp.text[:250]}")
            data = resp.json()

        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return (
            text,
            int(usage.get("prompt_tokens", max(1, len(system_prompt) // 4))),
            int(usage.get("completion_tokens", max(1, len(text) // 4))),
        )

    def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        json_mode: bool = True,
        prefer_fast: bool = False,
        simulate_primary_failure: bool | None = None,
        timeout_override: float | None = None,
    ) -> LLMCallResult:
        fail_sim = (
            settings.simulate_primary_failure
            if simulate_primary_failure is None
            else simulate_primary_failure
        )

        chain: list[tuple[str, str]] = []
        if prefer_fast:
            if settings.groq_api_key:
                chain.append(("groq", settings.groq_fast_model))
            if settings.gemini_api_key:
                chain.append(("gemini", settings.gemini_model))
        else:
            if settings.gemini_api_key:
                chain.append(("gemini", settings.gemini_model))
                if settings.gemini_model != "gemini-3.1-flash-lite":
                    chain.append(("gemini", "gemini-3.1-flash-lite"))
            if settings.groq_api_key:
                chain.append(("groq", settings.groq_model))
        if settings.openrouter_api_key:
            chain.append(("openrouter", settings.openrouter_model))

        failures: list[str] = []
        start = time.perf_counter()

        for idx, (provider, model_name) in enumerate(chain):
            try:
                if idx == 0 and fail_sim:
                    raise RuntimeError(f"Simulated outage on primary provider ({provider}/{model_name})")

                if provider == "gemini":
                    text, pt, ct = self._call_gemini(
                        system_prompt, messages, json_mode=json_mode, model_override=model_name, timeout_override=timeout_override
                    )
                elif provider == "groq":
                    text, pt, ct = self._call_openai_compat(
                        "https://api.groq.com/openai/v1",
                        settings.groq_api_key,
                        model_name,
                        system_prompt,
                        messages,
                        json_mode=json_mode,
                    )
                else:
                    text, pt, ct = self._call_openai_compat(
                        "https://openrouter.ai/api/v1",
                        settings.openrouter_api_key,
                        model_name,
                        system_prompt,
                        messages,
                        json_mode=json_mode,
                        extra_headers={"HTTP-Referer": "https://amazon-ai-sales-agent.local"},
                    )

                latency = round((time.perf_counter() - start) * 1000.0, 1)
                parsed = _extract_json_block(text) if json_mode else None
                return LLMCallResult(
                    content=text,
                    parsed_json=parsed,
                    model_used=model_name,
                    fallback_triggered=bool(failures),
                    failure_reason="; ".join(failures) if failures else None,
                    latency_ms=latency,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    estimated_cost_usd=estimate_cost(model_name, pt, ct),
                )
            except Exception as exc:
                failures.append(f"{provider}({model_name}): {exc}")
                continue

        latency = round((time.perf_counter() - start) * 1000.0, 1)
        reason = "; ".join(failures) if failures else "No external LLM API keys configured"
        return LLMCallResult(
            content="",
            parsed_json=None,
            model_used="local-resilient-fallback",
            fallback_triggered=True,
            failure_reason=reason,
            latency_ms=latency,
            prompt_tokens=0,
            completion_tokens=0,
            estimated_cost_usd=0.0,
        )


llm_router = MultiModelRouter()
