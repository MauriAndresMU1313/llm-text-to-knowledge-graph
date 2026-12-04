"""
textToKnowledgeGraph/llm_backend.py   (t2tg-fix branch)

Selectable LLM backend. The published package hard-wires OpenAI; this module lets
the same pipeline run on a local Ollama model (free) or Anthropic.

Backend is chosen from environment variables so no CLI changes are required:
    TTKG_BACKEND : "ollama" (default) | "anthropic" | "openai"
    TTKG_MODEL   : model name; overrides the `model` passed in by the caller
    OLLAMA_HOST  : Ollama server URL (default http://localhost:11434)

Ollama is local and needs no key. Anthropic/OpenAI take the key from the `api_key`
argument, or from ANTHROPIC_API_KEY / OPENAI_API_KEY in the environment.
"""
import os

_DEFAULTS = {
    "ollama": "gpt-oss",
    "anthropic": "claude-3-5-sonnet-latest",
    "openai": "gpt-4o-mini",
}


def get_chat_model(api_key=None, model=None, temperature=0):
    backend = os.getenv("TTKG_BACKEND", "ollama").lower()
    model = os.getenv("TTKG_MODEL") or model or _DEFAULTS.get(backend)

    if backend == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model,
            temperature=temperature,
            base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        )

    if backend == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model,
            temperature=temperature,
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY"),
        )

    if backend == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
        )

    raise ValueError(f"Unknown TTKG_BACKEND: {backend!r} (use ollama|anthropic|openai)")
