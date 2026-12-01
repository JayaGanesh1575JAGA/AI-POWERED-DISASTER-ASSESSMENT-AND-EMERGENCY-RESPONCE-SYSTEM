"""TokenBudget enforcement, usage.json logging, and SHA-256 disk cache for LLM calls."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TokenBudget:
    per_agent_cap: int = 800
    per_run_cap: int = 3500
    usage_path: Path = Path("outputs/usage.json")
    tokens_by_agent: Dict[str, int] = field(default_factory=dict)
    total_tokens: int = 0
    calls: List[Dict[str, Any]] = field(default_factory=list)

    def can_spend(self, agent_name: str, estimated_tokens: int) -> bool:
        agent_used = self.tokens_by_agent.get(agent_name, 0)
        return (
            (agent_used + estimated_tokens) <= self.per_agent_cap
            and (self.total_tokens + estimated_tokens) <= self.per_run_cap
        )

    def remaining_for_agent(self, agent_name: str) -> int:
        return max(
            0,
            min(
                self.per_agent_cap - self.tokens_by_agent.get(agent_name, 0),
                self.per_run_cap - self.total_tokens,
            ),
        )

    def record(
        self,
        agent_name: str,
        model: str,
        prompt_tokens: int,
        output_tokens: int,
        cached: bool = False,
        fallback: bool = False,
    ) -> Dict[str, Any]:
        billable = 0 if (cached or fallback) else (prompt_tokens + output_tokens)
        self.tokens_by_agent[agent_name] = self.tokens_by_agent.get(agent_name, 0) + billable
        self.total_tokens += billable
        entry = {
            "agent": agent_name,
            "model": model,
            "prompt_tokens": int(prompt_tokens),
            "output_tokens": int(output_tokens),
            "billable_tokens": int(billable),
            "cached": cached,
            "fallback": fallback,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.calls.append(entry)
        self.save()
        return entry

    def summary(self) -> Dict[str, Any]:
        return {
            "per_agent_cap": self.per_agent_cap,
            "per_run_cap": self.per_run_cap,
            "total_tokens": self.total_tokens,
            "tokens_by_agent": dict(self.tokens_by_agent),
            "num_calls": len(self.calls),
            "calls": list(self.calls),
        }

    def save(self) -> None:
        self.usage_path.parent.mkdir(parents=True, exist_ok=True)
        self.usage_path.write_text(json.dumps(self.summary(), indent=2))


class DiskLLMCache:
    """Content-addressed JSON disk cache keyed by SHA-256 of (agent, model, input)."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(agent_name: str, model: str, payload: Dict[str, Any]) -> str:
        raw = json.dumps({"agent": agent_name, "model": model, "payload": payload}, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, agent_name: str, model: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path = self.cache_dir / f"{self._key(agent_name, model, payload)}.json"
        if path.exists():
            try:
                return json.loads(path.read_text())
            except Exception:
                return None
        return None

    def set(self, agent_name: str, model: str, payload: Dict[str, Any], value: Dict[str, Any]) -> None:
        path = self.cache_dir / f"{self._key(agent_name, model, payload)}.json"
        path.write_text(json.dumps(value, indent=2))
