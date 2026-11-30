"""Search-context, prompt, chat, and answer-generation helpers."""

from src.context.enums import AgentBehavior
from src.context.enums import AnswerStyle
from src.context.enums import QueryType
from src.context.enums import SearchType
from src.context.models import AgentBehaviorConfig
from src.context.models import AnswerClaim
from src.context.models import AnswerDraft
from src.context.models import AnswerGenerationRequest
from src.context.models import AnswerGenerationResult
from src.context.models import ChatMessage
from src.context.models import ContextDocument
from src.context.models import ContextSection
from src.context.models import ClaimVerdict
from src.context.models import EvidenceSource
from src.context.models import EvidenceSnippet
from src.context.models import GroundedGenerationConfig
from src.context.models import LLMClient
from src.context.models import LLMResponse
from src.context.models import LLMTimeoutError
from src.context.models import ModelUnavailableError
from src.context.models import PromptBundle
from src.context.models import SearchContextBundle
from src.context.models import SearchFilters
from src.context.models import SearchRequest
from src.context.models import VerificationResult
from src.context.models import VerificationStatus
from src.context.pipeline import answer_with_retrieval
from src.context.pipeline import generate_answer
from src.context.pipeline import rank_evidence_snippets
from src.context.pipeline import retrieve_context
from src.context.pipeline import synthesize_answer_from_context
from src.context.prompts import build_agent_behavior_prompt
from src.context.prompts import build_answer_prompt
from src.context.prompts import build_chat_prompt
from src.context.prompts import build_corrective_answer_prompt
from src.context.prompts import build_retrieval_prompt
from src.context.prompts import build_structured_answer_prompt
from src.context.safety import CANONICAL_ABSTENTION
from src.context.safety import TIMEOUT_DEGRADED_ANSWER
from src.context.safety import evidence_from_context
from src.context.safety import parse_answer_draft
from src.context.safety import render_verified_answer
from src.context.safety import verify_answer_draft
from src.context.structured_output import SchemaUnsupportedError
from src.context.structured_output import StructuredCompletionMetadata
from src.context.structured_output import StructuredOutputCapability
from src.context.structured_output import StructuredOutputRequest
from src.context.structured_output import answer_draft_json_schema
from src.context.tool_evidence import ToolDescriptor
from src.context.tool_evidence import ToolRegistry
from src.context.tool_evidence import ToolRequest
from src.context.tool_evidence import ToolSafety
from src.context.tool_evidence import ToolSelector
from src.context.tool_evidence import collect_tool_evidence
from src.context.utils import build_context_bundle
from src.context.utils import documents_from_search_results
from src.context.utils import extract_citations
from src.context.utils import merge_adjacent_documents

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
