"""
llm_client.py — Unified OpenAI-compatible LLM client for LLM4SD
Supports GapGPT, OpenAI, and any OpenAI-compatible endpoint.
"""
from __future__ import annotations
import os, time, json, logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("Please install openai>=1.0:  pip install openai")

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────
@dataclass
class LLMConfig:
    api_key: str = ""
    base_url: str = "https://api.gapgpt.app/v1"   # default → GapGPT
    model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens: int = 2000
    request_timeout: int = 180
    max_retries: int = 5
    retry_delay: float = 10.0
    retry_backoff: float = 1.5
    summarize_max_tokens: int = 4096
    codegen_max_tokens: int = 2000

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LLMConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def from_json(cls, path: str) -> "LLMConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> Dict[str, Any]:
        import dataclasses
        return dataclasses.asdict(self)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

# ── Client ────────────────────────────────────────────────────────
class LLMClient:
    def __init__(self, config: LLMConfig):
        self.config = config
        if not config.api_key:
            raise ValueError("API key is empty. Pass it via LLMConfig(api_key=...)")
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.request_timeout,
        )

    def chat(self, prompt: str, *, system: Optional[str] = None,
             temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> str:
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self._call_with_retry(dict(
            model=self.config.model, messages=messages,
            temperature=temperature if temperature is not None else self.config.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens,
        ))

    def chat_messages(self, messages: List[Dict[str, str]], *,
                      temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> str:
        return self._call_with_retry(dict(
            model=self.config.model, messages=messages,
            temperature=temperature if temperature is not None else self.config.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens,
        ))

    def _call_with_retry(self, kwargs: Dict[str, Any]) -> str:
        delay = self.config.retry_delay
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                response = self._client.chat.completions.create(**kwargs)
                return response.choices[0].message.content.strip()
            except Exception as exc:
                last_exc = exc
                wait = delay * 2 if "rate" in str(exc).lower() or "429" in str(exc) else delay
                logger.warning(f"[LLMClient] attempt {attempt}/{self.config.max_retries}: {exc}. Sleeping {wait:.0f}s")
                time.sleep(wait)
                delay *= self.config.retry_backoff
        raise RuntimeError(f"LLMClient: all {self.config.max_retries} attempts failed. Last: {last_exc}")

def make_client(api_key: str, base_url: str = "https://api.gapgpt.app/v1",
                model: str = "gpt-4o-mini", **kwargs) -> LLMClient:
    return LLMClient(LLMConfig(api_key=api_key, base_url=base_url, model=model, **kwargs))
