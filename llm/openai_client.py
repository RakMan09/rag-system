"""OpenAI implementation of the LLM client abstraction."""

from __future__ import annotations

import os
import time

from openai import OpenAI

from config import LLM_MAX_RETRIES, LLM_TIMEOUT_SECONDS, OPENAI_MODEL
from llm.client import LLMClient


class OpenAILLMClient(LLMClient):
    """Simple OpenAI chat-completions wrapper with retries."""

    def __init__(self, model: str | None = None, temperature: float = 0.1):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        self.model = model or OPENAI_MODEL
        self.temperature = temperature
        self.client = OpenAI(api_key=api_key, timeout=LLM_TIMEOUT_SECONDS)

    def generate(self, prompt: str) -> str:
        last_error: Exception | None = None
        for attempt in range(LLM_MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a rigorous research assistant that only uses provided evidence.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                )
                return (response.choices[0].message.content or "").strip()
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < LLM_MAX_RETRIES - 1:
                    time.sleep(1.5**attempt)
        raise RuntimeError(f"OpenAI generation failed: {last_error}")
