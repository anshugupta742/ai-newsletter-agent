"""LLM factory: one place to switch between Gemini, OpenAI, Claude and Ollama."""
from __future__ import annotations

import os
from typing import Any

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-5-5",
    "ollama": "llama3.1",
}
API_KEY_ENV = {
    "gemini": "GOOGLE_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "ollama": None,
}

_OVERRIDE: Any = None  # lets tests inject a fake LLM


def set_llm_override(llm: Any) -> None:
    global _OVERRIDE
    _OVERRIDE = llm


def default_config() -> dict:
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    return {
        "provider": provider,
        "model": os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider],
        "api_key": None,
        "temperature": 0.3,
    }


def get_llm(cfg: dict | None = None):
    """Return a LangChain chat model for the given config dict."""
    if _OVERRIDE is not None:
        return _OVERRIDE
    cfg = {**default_config(), **(cfg or {})}
    provider = cfg["provider"].lower()
    model = cfg.get("model") or DEFAULT_MODELS[provider]
    key = cfg.get("api_key") or (os.getenv(API_KEY_ENV[provider]) if API_KEY_ENV[provider] else None)
    temp = cfg.get("temperature", 0.3)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, google_api_key=key, temperature=temp)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, api_key=key, temperature=temp)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, api_key=key, temperature=temp, max_tokens=4096)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=temp,
                          base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    raise ValueError(f"Unknown provider: {provider}")