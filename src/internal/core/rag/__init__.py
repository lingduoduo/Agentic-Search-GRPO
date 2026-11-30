"""Search-context, prompt, chat, and answer-generation helpers."""

from src.internal.core.rag.enums import AgentBehavior
from src.internal.core.rag.enums import AnswerStyle
from src.internal.core.rag.enums import QueryType
from src.internal.core.rag.enums import SearchType
from src.internal.core.rag.models import AgentBehaviorConfig
from src.internal.core.rag.models import AnswerClaim
from src.internal.core.rag.models import AnswerDraft
from src.internal.core.rag.models import AnswerGenerationRequest
from src.internal.core.rag.models import AnswerGenerationResult
from src.internal.core.rag.models import ChatMessage
from src.internal.core.rag.models import ContextDocument
from src.internal.core.rag.models import ContextSection
from src.internal.core.rag.models import ClaimVerdict
from src.internal.core.rag.models import EvidenceSource
from src.internal.core.rag.models import EvidenceSnippet
from src.internal.core.rag.models import GroundedGenerationConfig
from src.internal.core.rag.models import LLMClient
from src.internal.core.rag.models import LLMResponse
from src.internal.core.rag.models import LLMTimeoutError
from src.internal.core.rag.models import ModelUnavailableError
from src.internal.core.rag.models import PromptBundle
from src.internal.core.rag.models import SearchContextBundle
from src.internal.core.rag.models import SearchFilters
from src.internal.core.rag.models import SearchRequest
from src.internal.core.rag.models import VerificationResult
from src.internal.core.rag.models import VerificationStatus
from src.internal.core.rag.retrieval_pipeline import answer_with_retrieval
from src.internal.core.rag.retrieval_pipeline import generate_answer
from src.internal.core.rag.retrieval_pipeline import rank_evidence_snippets
from src.internal.core.rag.retrieval_pipeline import retrieve_context
from src.internal.core.rag.retrieval_pipeline import synthesize_answer_from_context
from src.internal.core.rag.prompts import build_agent_behavior_prompt
from src.internal.core.rag.prompts import build_answer_prompt
from src.internal.core.rag.prompts import build_chat_prompt
from src.internal.core.rag.prompts import build_corrective_answer_prompt
from src.internal.core.rag.prompts import build_retrieval_prompt
from src.internal.core.rag.prompts import build_structured_answer_prompt
from src.internal.core.rag.safety import CANONICAL_ABSTENTION
from src.internal.core.rag.safety import TIMEOUT_DEGRADED_ANSWER
from src.internal.core.rag.safety import evidence_from_context
from src.internal.core.rag.safety import parse_answer_draft
from src.internal.core.rag.safety import render_verified_answer
from src.internal.core.rag.safety import verify_answer_draft
from src.internal.core.rag.structured_output import SchemaUnsupportedError
from src.internal.core.rag.structured_output import StructuredCompletionMetadata
from src.internal.core.rag.structured_output import StructuredOutputCapability
from src.internal.core.rag.structured_output import StructuredOutputRequest
from src.internal.core.rag.structured_output import answer_draft_json_schema
from src.internal.core.rag.tool_evidence import ToolDescriptor
from src.internal.core.rag.tool_evidence import ToolRegistry
from src.internal.core.rag.tool_evidence import ToolRequest
from src.internal.core.rag.tool_evidence import ToolSafety
from src.internal.core.rag.tool_evidence import ToolSelector
from src.internal.core.rag.tool_evidence import collect_tool_evidence
from src.internal.core.rag.utils import build_context_bundle
from src.internal.core.rag.utils import documents_from_search_results
from src.internal.core.rag.utils import extract_citations
from src.internal.core.rag.utils import merge_adjacent_documents

__all__ = [
    "AgentBehavior",
    "AgentBehaviorConfig",
    "AnswerClaim",
    "AnswerDraft",
    "AnswerGenerationRequest",
    "AnswerGenerationResult",
    "AnswerStyle",
    "ChatMessage",
    "ContextDocument",
    "ContextSection",
    "ClaimVerdict",
    "EvidenceSource",
    "EvidenceSnippet",
    "GroundedGenerationConfig",
    "LLMClient",
    "LLMResponse",
    "LLMTimeoutError",
    "ModelUnavailableError",
    "PromptBundle",
    "QueryType",
    "SearchContextBundle",
    "SearchFilters",
    "SearchRequest",
    "SearchType",
    "SchemaUnsupportedError",
    "StructuredCompletionMetadata",
    "StructuredOutputCapability",
    "StructuredOutputRequest",
    "ToolDescriptor",
    "ToolRegistry",
    "ToolRequest",
    "ToolSafety",
    "ToolSelector",
    "VerificationResult",
    "VerificationStatus",
    "CANONICAL_ABSTENTION",
    "TIMEOUT_DEGRADED_ANSWER",
    "answer_with_retrieval",
    "answer_draft_json_schema",
    "build_agent_behavior_prompt",
    "build_answer_prompt",
    "build_chat_prompt",
    "build_corrective_answer_prompt",
    "build_context_bundle",
    "build_retrieval_prompt",
    "build_structured_answer_prompt",
    "collect_tool_evidence",
    "documents_from_search_results",
    "extract_citations",
    "evidence_from_context",
    "generate_answer",
    "merge_adjacent_documents",
    "parse_answer_draft",
    "rank_evidence_snippets",
    "retrieve_context",
    "render_verified_answer",
    "synthesize_answer_from_context",
    "verify_answer_draft",
]
