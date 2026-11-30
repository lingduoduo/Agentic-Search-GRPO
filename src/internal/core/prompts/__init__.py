"""Prompt templates for Agentic Search LLM calls."""

from src.internal.core.prompts.query_expansion import KEYWORD_EXPANSION_PROMPT
from src.internal.core.prompts.query_expansion import QUERY_TYPE_PROMPT
from src.internal.core.prompts.search_flow_classification import CHAT_CLASS
from src.internal.core.prompts.search_flow_classification import SEARCH_CHAT_PROMPT
from src.internal.core.prompts.search_flow_classification import SEARCH_CLASS

__all__ = [
    "CHAT_CLASS",
    "KEYWORD_EXPANSION_PROMPT",
    "QUERY_TYPE_PROMPT",
    "SEARCH_CHAT_PROMPT",
    "SEARCH_CLASS",
]
