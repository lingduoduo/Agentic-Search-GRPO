"""Top-level package for Agentic-Search.

Lightweight runtime loops are imported eagerly so their registry names are
available immediately. Training/data helpers are loaded lazily to avoid pulling
in torch for simple CLI smoke tests.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from src.internal.core.agent.core.base import AgentLoopBase as AgentLoopBase
from src.internal.core.agent.core.base import AgentLoopConfig as AgentLoopConfig
from src.internal.core.agent.core.base import AgentLoopOutput as AgentLoopOutput
from src.internal.core.agent.core.base import RolloutStep as RolloutStep
from src.internal.core.agent.core.base import (
    CANONICAL_AGENT_NAMES as CANONICAL_AGENT_NAMES,
)
from src.internal.core.agent.core.base import (
    get_registered_agent_loop as get_registered_agent_loop,
)
from src.internal.core.agent.core.base import (
    list_registered_agent_loops as list_registered_agent_loops,
)
from src.internal.core.agent.core.base import register as register
from src.internal.core.agent.core.base import resolve_agent_name as resolve_agent_name
from src.internal.core.agent.core.base import simple_timer as simple_timer
from src.internal.core.agent.generation import (
    PlainGenerationLoop as PlainGenerationLoop,
)
from src.internal.core.agent.generation import (
    PlainGenerationLoopConfig as PlainGenerationLoopConfig,
)
from src.internal.core.agent.search import SearchAgentLoop as SearchAgentLoop
from src.internal.core.agent.search import (
    SearchAgentLoopConfig as SearchAgentLoopConfig,
)
from src.internal.core.agent.search import SearchRoundResult as SearchRoundResult
from src.internal.core.agent.search import SearchToolCall as SearchToolCall
from src.internal.core.agent.search import (
    build_search_agent_instruction as build_search_agent_instruction,
)
from src.internal.core.agent.generation import (
    SingleTurnAgentLoop as SingleTurnAgentLoop,
)
from src.internal.core.agent.generation import (
    SingleTurnAgentLoopConfig as SingleTurnAgentLoopConfig,
)
from src.internal.core.agent.core.state import AgentState as AgentState
from src.internal.core.agent.core.state import PerformanceMetrics as PerformanceMetrics
from src.internal.core.agent.core.state import TaskStatus as TaskStatus
from src.internal.core.agent.core.state import (
    ToolExecutionResult as ToolExecutionResult,
)
from src.internal.core.agent.core.state import UserRequest as UserRequest
from src.internal.core.agent.tool import ToolAgentLoop as ToolAgentLoop
from src.internal.core.agent.tool import ToolAgentLoopConfig as ToolAgentLoopConfig
from src.internal.entity.connector_entity import ConnectorFailure as ConnectorFailure
from src.internal.entity.connector_entity import Document as Document
from src.internal.entity.connector_entity import HierarchyNode as HierarchyNode
from src.internal.entity.connector_entity import SlimDocument as SlimDocument
from src.internal.core.rag.retrieval.client import SearchClient as SearchClient
from src.internal.core.rag.retrieval.client import (
    SearchClientConfig as SearchClientConfig,
)
from src.internal.core.rag.search_state import AgentContext as AgentContext
from src.internal.core.rag.search_state import SearchContext as SearchContext
from src.internal.core.rag.search_state import SearchResult as SearchResult
from src.internal.core.indexing.retrieval import SparseRetriever as SparseRetriever
from src.internal.core.indexing.retrieval import (
    SparseRetrieverConfig as SparseRetrieverConfig,
)
from src.internal.core.tools.base import FunctionTool as FunctionTool
from src.internal.core.tools.base import Tool as Tool
from src.internal.core.tools.base import ToolSchema as ToolSchema
from src.internal.core.tools.parsers import FunctionCall as FunctionCall
from src.internal.core.tools.parsers import HermesToolParser as HermesToolParser
from src.internal.core.tools.parsers import JSONToolParser as JSONToolParser
from src.internal.core.tools.parsers import Llama3ToolParser as Llama3ToolParser
from src.internal.core.tools.parsers import ToolParser as ToolParser

# Torch-heavy modules — loaded on first access, never at import time.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # agents.components.result_evaluation (pulls torch transitively — keep lazy)
    "QueryEvaluation": (
        "src.internal.core.agent.components.result_evaluation",
        "QueryEvaluation",
    ),
    "SearchEvaluationConfig": (
        "src.internal.core.agent.components.result_evaluation",
        "SearchEvaluationConfig",
    ),
    "SearchResultEvaluator": (
        "src.internal.core.agent.components.result_evaluation",
        "SearchResultEvaluator",
    ),
    "SearchRoundEvaluation": (
        "src.internal.core.agent.components.result_evaluation",
        "SearchRoundEvaluation",
    ),
    # training.sft (imports torch at module level)
    "SFTExample": ("src.training.post_training.sft.trainer", "SFTExample"),
    "build_search_sft_example": (
        "src.training.post_training.sft.trainer",
        "build_search_sft_example",
    ),
    # training.data
    "DEFAULT_TOOL_SYSTEM_PROMPT": (
        "src.training.post_training.data",
        "DEFAULT_TOOL_SYSTEM_PROMPT",
    ),
    "PromptBatch": ("src.training.post_training.data", "PromptBatch"),
    "PromptOnlyDataset": ("src.training.post_training.data", "PromptOnlyDataset"),
    "PromptSample": ("src.training.post_training.data", "PromptSample"),
    "PromptTrainingExample": (
        "src.training.post_training.data",
        "PromptTrainingExample",
    ),
    "build_prompt_dataloader": (
        "src.training.post_training.data",
        "build_prompt_dataloader",
    ),
    "build_prompt_ids_from_messages": (
        "src.training.post_training.data",
        "build_prompt_ids_from_messages",
    ),
    "build_prompt_messages": (
        "src.training.post_training.data",
        "build_prompt_messages",
    ),
    "build_search_rag_record": (
        "src.training.post_training.data",
        "build_search_rag_record",
    ),
    "build_search_qa_messages": (
        "src.training.post_training.data",
        "build_search_qa_messages",
    ),
    "build_search_qa_prompt": (
        "src.training.post_training.data",
        "build_search_qa_prompt",
    ),
    "build_search_qa_record": (
        "src.training.post_training.data",
        "build_search_qa_record",
    ),
    "collate_prompt_batch": ("src.training.post_training.data", "collate_prompt_batch"),
    "format_rag_reference": ("src.training.post_training.data", "format_rag_reference"),
    "make_search_rag_map_fn": (
        "src.training.post_training.data",
        "make_search_rag_map_fn",
    ),
    "make_search_qa_map_fn": (
        "src.training.post_training.data",
        "make_search_qa_map_fn",
    ),
    "normalize_prompt_training_example": (
        "src.training.post_training.data",
        "normalize_prompt_training_example",
    ),
    "normalize_question_text": (
        "src.training.post_training.data",
        "normalize_question_text",
    ),
    "prompt_batch_to_search_batch": (
        "src.training.post_training.data",
        "prompt_batch_to_search_batch",
    ),
    # training.grpo.algorithms
    "GRPOAdvantageConfig": (
        "src.training.post_training.grpo.algorithms",
        "GRPOAdvantageConfig",
    ),
    "GRPORolloutSample": (
        "src.training.post_training.grpo.algorithms",
        "GRPORolloutSample",
    ),
    "PromptGroupSamplingConfig": (
        "src.training.post_training.grpo.algorithms",
        "PromptGroupSamplingConfig",
    ),
    "ScoredGRPORollout": (
        "src.training.post_training.grpo.algorithms",
        "ScoredGRPORollout",
    ),
    "build_grpo_sampling_params": (
        "src.training.post_training.grpo.algorithms",
        "build_grpo_sampling_params",
    ),
    "compute_grpo_outcome_advantage": (
        "src.training.post_training.grpo.algorithms",
        "compute_grpo_outcome_advantage",
    ),
    "compute_grpo_token_advantages": (
        "src.training.post_training.grpo.core_algos",
        "compute_grpo_token_advantages",
    ),
    "sample_prompt_group": (
        "src.training.post_training.grpo.algorithms",
        "sample_prompt_group",
    ),
    "sample_prompt_batch": (
        "src.training.post_training.grpo.algorithms",
        "sample_prompt_batch",
    ),
    "score_prompt_group": (
        "src.training.post_training.grpo.algorithms",
        "score_prompt_group",
    ),
    "score_prompt_batch": (
        "src.training.post_training.grpo.algorithms",
        "score_prompt_batch",
    ),
    "OnPolicyGRPOConfig": (
        "src.training.post_training.grpo.algorithms",
        "OnPolicyGRPOConfig",
    ),
    "OnPolicyBatchStats": (
        "src.training.post_training.grpo.algorithms",
        "OnPolicyBatchStats",
    ),
    "filter_zero_advantage_groups": (
        "src.training.post_training.grpo.algorithms",
        "filter_zero_advantage_groups",
    ),
    "assemble_on_policy_batch": (
        "src.training.post_training.grpo.algorithms",
        "assemble_on_policy_batch",
    ),
    "compute_on_policy_batch_stats": (
        "src.training.post_training.grpo.algorithms",
        "compute_on_policy_batch_stats",
    ),
    # training.reward
    "BatchJudgeFn": ("src.training.post_training.reward", "BatchJudgeFn"),
    "JudgeFn": ("src.training.post_training.reward", "JudgeFn"),
    "SearchRewardConfig": ("src.training.post_training.reward", "SearchRewardConfig"),
    "SearchRewardFunction": (
        "src.training.post_training.reward",
        "SearchRewardFunction",
    ),
    "normalize_answer_text": (
        "src.training.post_training.reward",
        "normalize_answer_text",
    ),
    "simple_sparse_correctness_reward": (
        "src.training.post_training.reward",
        "simple_sparse_correctness_reward",
    ),
    # model.intent
    "INTENT_LABELS": ("src.training.pre_training.intents", "INTENT_LABELS"),
    "IntentExample": ("src.training.pre_training.intents", "IntentExample"),
    "IntentIndex": ("src.training.pre_training.intents", "IntentIndex"),
    "load_intent_examples": (
        "src.training.pre_training.intents",
        "load_intent_examples",
    ),
    # model.intent.metrics
    "IntentPredictionRecord": (
        "src.training.pre_training.intents.metrics",
        "IntentPredictionRecord",
    ),
    # training.grpo.generation (SearchToolCall excluded — already exported from agents.search)
    "ActorRolloutStep": (
        "src.training.post_training.grpo.generation",
        "ActorRolloutStep",
    ),
    "ContinuationDecision": (
        "src.training.post_training.grpo.generation",
        "ContinuationDecision",
    ),
    "FinalGenBatchOutput": (
        "src.training.post_training.grpo.generation",
        "FinalGenBatchOutput",
    ),
    "GenerationConfig": (
        "src.training.post_training.grpo.generation",
        "GenerationConfig",
    ),
    "GRPOPromptGroupResult": (
        "src.training.post_training.grpo.generation",
        "GRPOPromptGroupResult",
    ),
    "GRPORolloutSafetyConfig": (
        "src.training.post_training.grpo.generation",
        "GRPORolloutSafetyConfig",
    ),
    "GRPOTrainingStepResult": (
        "src.training.post_training.grpo.generation",
        "GRPOTrainingStepResult",
    ),
    "GroupedRolloutBatch": (
        "src.training.post_training.grpo.generation",
        "GroupedRolloutBatch",
    ),
    "LLMGenerationManager": (
        "src.training.post_training.grpo.generation",
        "LLMGenerationManager",
    ),
    "PPOPolicyLossConfig": (
        "src.training.post_training.grpo.generation",
        "PPOPolicyLossConfig",
    ),
    "ReActContextTransition": (
        "src.training.post_training.grpo.generation",
        "ReActContextTransition",
    ),
    "ScoredGroupedRollout": (
        "src.training.post_training.grpo.generation",
        "ScoredGroupedRollout",
    ),
    "SearchBatch": ("src.training.post_training.grpo.generation", "SearchBatch"),
    "SearchDecision": ("src.training.post_training.grpo.generation", "SearchDecision"),
    "SearchStep": ("src.training.post_training.grpo.generation", "SearchStep"),
    "SearchTrajectoryLog": (
        "src.training.post_training.grpo.generation",
        "SearchTrajectoryLog",
    ),
    "apply_rollout_safety_penalties": (
        "src.training.post_training.grpo.generation",
        "apply_rollout_safety_penalties",
    ),
    "apply_safety_penalties_to_scored_rollouts": (
        "src.training.post_training.grpo.generation",
        "apply_safety_penalties_to_scored_rollouts",
    ),
    "assign_group_relative_advantages": (
        "src.training.post_training.grpo.generation",
        "assign_group_relative_advantages",
    ),
    "async_run_grpo_training_step": (
        "src.training.post_training.grpo.training",
        "async_run_grpo_training_step",
    ),
    "async_run_prompt_rollout_group": (
        "src.training.post_training.grpo.generation",
        "async_run_prompt_rollout_group",
    ),
    "compute_trajectory_policy_loss": (
        "src.training.post_training.grpo.generation",
        "compute_trajectory_policy_loss",
    ),
    "compute_reinforce_policy_loss": (
        "src.training.post_training.grpo.core_algos",
        "compute_reinforce_policy_loss",
    ),
    "compute_reinforce_policy_loss_core": (
        "src.training.post_training.grpo.core_algos",
        "compute_reinforce_policy_loss_core",
    ),
    "format_group_rollout": (
        "src.training.post_training.grpo.generation",
        "format_group_rollout",
    ),
    "format_scored_group_rollout": (
        "src.training.post_training.grpo.generation",
        "format_scored_group_rollout",
    ),
    "format_search_trajectory_log": (
        "src.training.post_training.grpo.generation",
        "format_search_trajectory_log",
    ),
    "format_trajectory_batch": (
        "src.training.post_training.grpo.generation",
        "format_trajectory_batch",
    ),
    "save_training_batch_jsonl": (
        "src.training.post_training.grpo.generation",
        "save_training_batch_jsonl",
    ),
    "score_group_rollout": (
        "src.training.post_training.grpo.generation",
        "score_group_rollout",
    ),
    "trajectory_log_prob_pack": (
        "src.training.post_training.grpo.generation",
        "trajectory_log_prob_pack",
    ),
    # servers
    "OnlineSearchConfig": (
        "src.internal.core.retrievers.web_search.google",
        "OnlineSearchConfig",
    ),
    "OnlineSearchEngine": (
        "src.internal.core.retrievers.web_search.google",
        "OnlineSearchEngine",
    ),
    "SerpSearchConfig": (
        "src.internal.core.retrievers.web_search.serp",
        "SerpSearchConfig",
    ),
    "SerpSearchEngine": (
        "src.internal.core.retrievers.web_search.serp",
        "SerpSearchEngine",
    ),
    "RerankerConfig": (
        "src.internal.core.retrievers.sentence_transformer_reranker",
        "RerankerConfig",
    ),
    "create_base_app": ("src.app.http.search_server_common", "create_base_app"),
    "create_search_app": ("src.app.http.search_server_common", "create_search_app"),
    "format_document": (
        "src.internal.core.retrievers.web_search.document_format",
        "format_document",
    ),
    # backend.document_index.index_builder
    "IndexBuilder": ("src.internal.core.indexing.index_builder", "IndexBuilder"),
    "IndexBuilderConfig": (
        "src.internal.core.indexing.index_builder",
        "IndexBuilderConfig",
    ),
    "prepare_texts": ("src.internal.core.indexing.index_builder", "prepare_texts"),
    "resolve_pooling_method": (
        "src.internal.core.indexing.index_builder",
        "resolve_pooling_method",
    ),
    "pooling": ("src.internal.core.indexing.index_builder", "pooling"),
    "set_hnsw_ef_construction": (
        "src.internal.core.indexing.index_builder",
        "set_hnsw_ef_construction",
    ),
    "set_hnsw_ef_search": (
        "src.internal.core.indexing.index_builder",
        "set_hnsw_ef_search",
    ),
    # backend.document_index.retrieval
    "DenseRetriever": ("src.internal.core.indexing.retrieval", "DenseRetriever"),
    "DenseRetrieverConfig": (
        "src.internal.core.indexing.retrieval",
        "DenseRetrieverConfig",
    ),
    # internal.core.retrievers.sentence_transformer_reranker
    "SentenceTransformerReranker": (
        "src.internal.core.retrievers.sentence_transformer_reranker",
        "SentenceTransformerReranker",
    ),
    "get_reranker": (
        "src.internal.core.retrievers.sentence_transformer_reranker",
        "get_reranker",
    ),
    "passage_to_string": (
        "src.internal.core.retrievers.sentence_transformer_reranker",
        "passage_to_string",
    ),
    "string_to_document": (
        "src.internal.core.retrievers.sentence_transformer_reranker",
        "string_to_document",
    ),
    # backend.document_index.text
    "SOS_token": ("src.internal.core.indexing.text", "SOS_token"),
    "EOS_token": ("src.internal.core.indexing.text", "EOS_token"),
    "MAX_LENGTH": ("src.internal.core.indexing.text", "MAX_LENGTH"),
    "normalize_text": ("src.internal.core.indexing.text", "normalize_text"),
    "normalize_document": ("src.internal.core.indexing.text", "normalize_document"),
    "tokenize_text": ("src.internal.core.indexing.text", "tokenize_text"),
    "tokenize_document": ("src.internal.core.indexing.text", "tokenize_document"),
    "build_vocabulary_from_sequences": (
        "src.internal.core.indexing.text",
        "build_vocabulary_from_sequences",
    ),
    "extract_keywords": ("src.internal.core.indexing.text", "extract_keywords"),
    # context
    "AgentBehavior": ("src.internal.core.rag", "AgentBehavior"),
    "AgentBehaviorConfig": ("src.internal.core.rag", "AgentBehaviorConfig"),
    "AnswerGenerationRequest": ("src.internal.core.rag", "AnswerGenerationRequest"),
    "AnswerGenerationResult": ("src.internal.core.rag", "AnswerGenerationResult"),
    "AnswerStyle": ("src.internal.core.rag", "AnswerStyle"),
    "ChatMessage": ("src.internal.core.rag", "ChatMessage"),
    "ContextDocument": ("src.internal.core.rag", "ContextDocument"),
    "ContextSection": ("src.internal.core.rag", "ContextSection"),
    "EvidenceSnippet": ("src.internal.core.rag", "EvidenceSnippet"),
    "LLMResponse": ("src.internal.core.rag", "LLMResponse"),
    "PromptBundle": ("src.internal.core.rag", "PromptBundle"),
    "SearchContextBundle": ("src.internal.core.rag", "SearchContextBundle"),
    "SearchFilters": ("src.internal.core.rag", "SearchFilters"),
    "SearchRequest": ("src.internal.core.rag", "SearchRequest"),
    "SearchType": ("src.internal.core.rag", "SearchType"),
    "answer_with_retrieval": ("src.internal.core.rag", "answer_with_retrieval"),
    "build_answer_prompt": ("src.internal.core.rag", "build_answer_prompt"),
    "build_chat_prompt": ("src.internal.core.rag", "build_chat_prompt"),
    "build_context_bundle": ("src.internal.core.rag", "build_context_bundle"),
    "build_retrieval_prompt": ("src.internal.core.rag", "build_retrieval_prompt"),
    "extract_citations": ("src.internal.core.rag", "extract_citations"),
    "generate_answer": ("src.internal.core.rag", "generate_answer"),
    "rank_evidence_snippets": ("src.internal.core.rag", "rank_evidence_snippets"),
    "retrieve_context": ("src.internal.core.rag", "retrieve_context"),
    "synthesize_answer_from_context": (
        "src.internal.core.rag",
        "synthesize_answer_from_context",
    ),
    # feature_flags
    "EnvFeatureFlagProvider": (
        "src.internal.service.feature_flags",
        "EnvFeatureFlagProvider",
    ),
    "NoOpFeatureFlagProvider": (
        "src.internal.service.feature_flags",
        "NoOpFeatureFlagProvider",
    ),
    "StaticFeatureFlagProvider": (
        "src.internal.service.feature_flags",
        "StaticFeatureFlagProvider",
    ),
    "get_feature_flag_provider": (
        "src.internal.service.feature_flags",
        "get_feature_flag_provider",
    ),
    "is_feature_enabled": ("src.internal.service.feature_flags", "is_feature_enabled"),
    # hooks
    "HookConfig": ("src.internal.service.hooks", "HookConfig"),
    "HookExecutionError": ("src.internal.service.hooks", "HookExecutionError"),
    "HookFailStrategy": ("src.internal.service.hooks", "HookFailStrategy"),
    "HookPoint": ("src.internal.service.hooks", "HookPoint"),
    "HookRegistry": ("src.internal.service.hooks", "HookRegistry"),
    "HookSkipped": ("src.internal.service.hooks", "HookSkipped"),
    "HookSoftFailed": ("src.internal.service.hooks", "HookSoftFailed"),
    "execute_hook": ("src.internal.service.hooks", "execute_hook"),
    # internal.service.store_service
    "AgenticSearchStore": (
        "src.internal.service.store_service",
        "AgenticSearchStore",
    ),
    # internal.entity.record_entity
    "ChatMessageRecord": ("src.internal.entity.record_entity", "ChatMessageRecord"),
    "ChatSessionRecord": ("src.internal.entity.record_entity", "ChatSessionRecord"),
    "GroupRecord": ("src.internal.entity.record_entity", "GroupRecord"),
    "UserRecord": ("src.internal.entity.record_entity", "UserRecord"),
    # training.grpo.training
    "LocalGRPOController": (
        "src.training.post_training.grpo.training",
        "LocalGRPOController",
    ),
    "RolloutResult": ("src.training.post_training.grpo.training", "RolloutResult"),
    # training.ppo.reward_manager
    "PPORewardManager": (
        "src.training.post_training.ppo.reward_manager",
        "PPORewardManager",
    ),
    "qa_exact_match_score": (
        "src.training.post_training.ppo.reward_manager",
        "qa_exact_match_score",
    ),
    "select_reward_score_fn": (
        "src.training.post_training.ppo.reward_manager",
        "select_reward_score_fn",
    ),
    # training.grpo.generation tensor helpers
    "TensorConfig": ("src.training.post_training.grpo.generation", "TensorConfig"),
    "TensorHelper": ("src.training.post_training.grpo.generation", "TensorHelper"),
}

__all__ = sorted(
    [
        n
        for n in globals()
        if not n.startswith("_") and n not in {"import_module", "Any"}
    ]
    + list(_LAZY_EXPORTS)
)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
