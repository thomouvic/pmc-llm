"""OpenRouter client for the PMC-Patients benchmark. Self-contained; no cross-paper imports."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import httpx
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()


@dataclass
class Completion:
    model: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_s: float
    raw: dict[str, Any]


class OpenRouter:
    def __init__(self, api_key: str | None = None, timeout: float = 120.0) -> None:
        self.api_key = api_key or os.environ["OPENROUTER_API_KEY"]
        self.base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.referer = os.environ.get("OPENROUTER_REFERER", "")
        self.title = os.environ.get("OPENROUTER_TITLE", "PMC-Patients Benchmark")
        self.client = httpx.Client(timeout=timeout)

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    def complete(
        self,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        extra: dict[str, Any] | None = None,
    ) -> Completion:
        t0 = time.time()
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if extra:
            payload.update(extra)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.referer,
            "X-Title": self.title,
        }
        r = self.client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
        r.raise_for_status()
        data = r.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return Completion(
            model=model,
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            cost_usd=float(usage.get("cost", 0.0)),
            latency_s=time.time() - t0,
            raw=data,
        )

    def close(self) -> None:
        self.client.close()
