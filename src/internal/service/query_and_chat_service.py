"""Route-free logic behind the search router."""

from __future__ import annotations

import os


def _build_flow_classifier_llm():
    """Build the env-configured LLM for search-flow classification, or None.

    Returns ``None`` when no LLM is configured so the endpoint can safely default
    to chat instead of guessing. (The prior implementation hardcoded a stub that
    always returned ``"search"``, making the endpoint constant.)
    """
    api_key = os.environ.get("GEN_AI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    from src.internal.core.language_model.interfaces import LLMConfig
    from src.internal.core.language_model.providers import OpenAICompatibleLLM

    return OpenAICompatibleLLM(
        LLMConfig(
            model_provider=os.environ.get("GEN_AI_MODEL_PROVIDER", "openai"),
            model_name=os.environ.get("GEN_AI_MODEL_VERSION", "gpt-4o-mini"),
            api_key=api_key,
            api_base=os.environ.get("GEN_AI_API_BASE"),
            max_input_tokens=int(os.environ.get("GEN_AI_MAX_INPUT_TOKENS", "8192")),
        )
    )
