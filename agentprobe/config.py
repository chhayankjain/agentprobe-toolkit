"""Centralized configuration for AgentProbe loaded from environment variables.

Usage::

    from agentprobe.config import settings

    # Access a setting
    url = settings.ollama_base_url

    # Fail fast when a key is required
    key = settings.require_openai()
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Settings:
    """Immutable configuration derived from environment variables.

    All fields have safe defaults; optional keys are ``str | None``.
    Use :meth:`require_openai` / :meth:`require_anthropic` at call-sites
    that actually need a key so the error surface is clear and local.
    """

    openai_api_key: str | None = field(repr=False)
    anthropic_api_key: str | None = field(repr=False)
    ollama_base_url: str
    otlp_endpoint: str | None
    no_console_trace: bool
    prometheus_port: int

    @classmethod
    def from_env(cls) -> Settings:
        """Build a :class:`Settings` instance from the current environment."""
        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            otlp_endpoint=os.getenv("AGENTPROBE_OTLP_ENDPOINT"),
            no_console_trace=os.getenv("AGENTPROBE_NO_CONSOLE_TRACE") == "1",
            prometheus_port=_port(os.getenv("AGENTPROBE_PROMETHEUS_PORT", "8000")),
        )

    def require_openai(self) -> str:
        """Return the OpenAI API key or raise :exc:`RuntimeError`."""
        if not self.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required but not set. Add it to your environment or .env file."
            )
        return self.openai_api_key

    def require_anthropic(self) -> str:
        """Return the Anthropic API key or raise :exc:`RuntimeError`."""
        if not self.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is required but not set. "
                "Add it to your environment or .env file."
            )
        return self.anthropic_api_key


def _port(raw: str) -> int:
    try:
        port = int(raw)
    except ValueError:
        port = -1
    if not 0 <= port <= 65535:
        raise ValueError(f"AGENTPROBE_PROMETHEUS_PORT must be a port number, got {raw!r}")
    return port


_settings: Settings | None = None


def __getattr__(name: str) -> Any:
    """``settings`` is read from the environment on first use, not at import: a
    bad environment variable must not make ``import agentprobe.config`` fail."""
    global _settings
    if name == "settings":
        if _settings is None:
            _settings = Settings.from_env()
        return _settings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
