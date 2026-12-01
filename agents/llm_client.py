"""Compact JSON-only LLM client (Google ADK/Gemini with deterministic offline fallback)."""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, Optional

from agents.budget import DiskLLMCache, TokenBudget
from config import Settings, get_settings


def estimate_tokens(obj: Any) -> int:
    text = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
    return max(1, len(text) // 4)


def compact_truncate(payload: Dict[str, Any], max_items: int = 8) -> Dict[str, Any]:
    """Keep agent context compact by capping list fields."""
    out: Dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, list):
            out[k] = v[:max_items]
        elif isinstance(v, dict):
            out[k] = compact_truncate(v, max_items=max_items)
        else:
            out[k] = v
    return out


class ResilientLLMClient:
    """Calls Gemini Flash/Pro via google-genai (and ADK when available), else rule-based fallback."""

    def __init__(
        self,
        budget: TokenBudget,
        cache: Optional[DiskLLMCache] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.budget = budget
        self.cache = cache or DiskLLMCache(self.settings.cache_dir)

    def _can_use_gemini(self) -> bool:
        return bool(self.settings.gemini_api_key) and not self.settings.demo_mode

    def call_json_agent(
        self,
        agent_name: str,
        system_instruction: str,
        payload: Dict[str, Any],
        fallback_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        use_pro: bool = False,
    ) -> Dict[str, Any]:
        compact = compact_truncate(payload)
        model = self.settings.gemini_model_pro if use_pro else self.settings.gemini_model_flash

        # 1. Disk cache check (0 billable tokens)
        cached = self.cache.get(agent_name, model, compact)
        if cached is not None:
            self.budget.record(agent_name, model, 0, 0, cached=True, fallback=False)
            return cached

        est_prompt = estimate_tokens(system_instruction) + estimate_tokens(compact)
        est_total = est_prompt + self.settings.max_output_tokens

        # 2. Online Gemini path (only if key present, demo_mode=False, and within TokenBudget)
        if self._can_use_gemini() and self.budget.can_spend(agent_name, est_total):
            try:
                from google import genai  # type: ignore
                from google.genai import types  # type: ignore

                client = genai.Client(api_key=self.settings.gemini_api_key)
                prompt_str = (
                    f"{system_instruction}\n"
                    f"Respond ONLY with valid compact JSON including a short 'reason' field.\n"
                    f"INPUT: {json.dumps(compact, separators=(',', ':'))}"
                )
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt_str,
                    config=types.GenerateContentConfig(
                        max_output_tokens=self.settings.max_output_tokens,
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
                parsed = json.loads(resp.text)
                if "reason" not in parsed:
                    parsed["reason"] = "Gemini response synthesized from compact telemetry."
                usage = getattr(resp, "usage_metadata", None)
                p_tok = int(getattr(usage, "prompt_token_count", est_prompt) or est_prompt)
                o_tok = int(getattr(usage, "candidates_token_count", estimate_tokens(parsed)) or estimate_tokens(parsed))
                self.budget.record(agent_name, model, p_tok, o_tok, cached=False, fallback=False)
                self.cache.set(agent_name, model, compact, parsed)
                return parsed
            except Exception:
                pass

        # 3. Deterministic rule-based fallback (works 100% offline / on quota exhaustion)
        result = fallback_fn(compact)
        if "reason" not in result:
            result["reason"] = "Rule-based offline assessment."
        self.budget.record(
            agent_name,
            f"rule-fallback({model})",
            prompt_tokens=0,
            output_tokens=0,
            cached=False,
            fallback=True,
        )
        self.cache.set(agent_name, model, compact, result)
        return result
