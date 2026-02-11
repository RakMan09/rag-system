"""LLM client abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMClient(ABC):
    """Minimal LLM interface for synthesis."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate model output for the given prompt."""
        raise NotImplementedError
