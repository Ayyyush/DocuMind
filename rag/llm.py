"""Thin, provider-specific LLM wrapper. Swapping models is a `.env` change, not a code change."""
from __future__ import annotations

import json
import re
from typing import Iterator, Literal

from groq import BadRequestError, Groq

from .config import Settings

Tier = Literal["main", "fast"]


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, settings: Settings):
        if not settings.groq_api_key:
            raise LLMError("GROQ_API_KEY is not set. Add it to the .env file in the project root.")
        self.settings = settings
        # The SDK retries 429/5xx with exponential backoff; bump it for bulk ingestion.
        self.client = Groq(api_key=settings.groq_api_key, max_retries=5, timeout=120)

    # ------------------------------------------------------------------ helpers
    def model_for(self, tier: Tier) -> str:
        return self.settings.llm_main_model if tier == "main" else self.settings.llm_fast_model


    def _reasoning(self, tier: Tier) -> str:
        return self.settings.llm_main_reasoning if tier == "main" else self.settings.llm_fast_reasoning

    def _params(self, tier: Tier, messages: list[dict], max_tokens: int, temperature: float, json_mode: bool) -> dict:
        params = dict(
            model=self.model_for(tier),
            messages=messages,
            temperature=temperature,
            # Reasoning tokens count against this budget on gpt-oss, so keep it generous.
            max_completion_tokens=max_tokens,
        )
        if "gpt-oss" in params["model"]:
            params["reasoning_effort"] = self._reasoning(tier)
        if json_mode:
            params["response_format"] = {"type": "json_object"}
        return params

    @staticmethod
    def _messages(prompt: str, system: str | None) -> list[dict]:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        return messages

    # --------------------------------------------------------------------- API
    def complete(
        self,
        prompt: str,
        *,
        tier: Tier = "main",
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        params = self._params(tier, self._messages(prompt, system), max_tokens, temperature, json_mode)
        try:
            response = self.client.chat.completions.create(**params)
        except BadRequestError:
            if not json_mode:
                raise
            # JSON mode can be rejected when the model fails to emit valid JSON; retry in plain mode.
            params.pop("response_format", None)
            response = self.client.chat.completions.create(**params)
        content = response.choices[0].message.content or ""
        if not content.strip():
            raise LLMError("The model returned an empty response (token budget may be too small).")
        return content.strip()

    def complete_json(self, prompt: str, *, tier: Tier = "fast", system: str | None = None, max_tokens: int = 2048) -> dict:
        text = self.complete(prompt, tier=tier, system=system, max_tokens=max_tokens, temperature=0.0, json_mode=True)
        return parse_json_object(text)

    def stream(
        self,
        prompt: str,
        *,
        tier: Tier = "main",
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        params = self._params(tier, self._messages(prompt, system), max_tokens, temperature, json_mode=False)
        for chunk in self.client.chat.completions.create(stream=True, **params):
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


_LIMIT_NAMES = {
    "RPM": "per-minute request", "RPD": "daily request", "TPM": "per-minute token", "TPD": "daily token",
}


def describe_error(exc: BaseException) -> str:
    """A short, actionable message for the UI instead of a raw API error dump."""
    from groq import APIConnectionError, AuthenticationError, RateLimitError

    if isinstance(exc, RateLimitError):
        text = str(exc)
        model = re.search(r"for model `([^`]+)`", text)
        kind = re.search(r"\((RPM|RPD|TPM|TPD)\)", text)
        wait = re.search(r"try again in (\d[\dhms.]*?)\.?(?:\s|$)", text)
        limit = _LIMIT_NAMES.get(kind.group(1), "") if kind else ""
        message = f"Groq's {limit + ' ' if limit else ''}limit"
        message += f" for `{model.group(1)}` is used up." if model else " is used up."
        if wait:
            message += f" Try again in {wait.group(1)}."
        if kind and kind.group(1) in ("RPD", "TPD"):
            message += " To spread the load, set LLM_MAIN_MODEL or LLM_FAST_MODEL in .env to another Groq model."
        return message
    if isinstance(exc, AuthenticationError):
        return "Groq rejected the API key. Check GROQ_API_KEY in the .env file, then restart the app."
    if isinstance(exc, APIConnectionError):
        return "Couldn't reach Groq. Check your internet connection and try again."
    if isinstance(exc, LLMError):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


def parse_json_object(text: str) -> dict:
    """Parse a JSON object, tolerating code fences or stray prose around it."""
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise LLMError(f"Expected a JSON object, got: {text[:200]!r}")
    value = json.loads(match.group())
    if not isinstance(value, dict):
        raise LLMError("Expected a JSON object.")
    return value
