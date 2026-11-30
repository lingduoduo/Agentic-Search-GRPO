"""Top-level package for Agentic-Search.

Lightweight runtime loops are imported eagerly so their registry names are
available immediately. Training/data helpers are loaded lazily to avoid pulling
in torch for simple CLI smoke tests.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from src.agents.core.base import AgentLoopBase as AgentLoopBase
from src.agents.core.base import AgentLoopConfig as AgentLoopConfig
from src.agents.core.base import AgentLoopOutput as AgentLoopOutput
from src.agents.core.base import RolloutStep as RolloutStep
from src.agents.core.base import CANONICAL_AGENT_NAMES as CANONICAL_AGENT_NAMES
from src.agents.core.base import get_registered_agent_loop as get_registered_agent_loop
from src.agents.core.base import (
    list_registered_agent_loops as list_registered_agent_loops,
)
from src.agents.core.base import register as register
from src.agents.core.base import resolve_agent_name as resolve_agent_name
from src.agents.core.base import simple_timer as simple_timer
from src.agents.generation import PlainGenerationLoop as PlainGenerationLoop
from src.agents.generation import PlainGenerationLoopConfig as PlainGenerationLoopConfig
from src.agents.search import SearchAgentLoop as SearchAgentLoop
from src.agents.search import SearchAgentLoopConfig as SearchAgentLoopConfig
from src.agents.search import SearchRoundResult as SearchRoundResult
from src.agents.search import SearchToolCall as SearchToolCall
from src.agents.search import (
    build_search_agent_instruction as build_search_agent_instruction,
)
from src.agents.generation import SingleTurnAgentLoop as SingleTurnAgentLoop
from src.agents.generation import SingleTurnAgentLoopConfig as SingleTurnAgentLoopConfig
from src.agents.core.state import AgentState as AgentState
from src.agents.core.state import PerformanceMetrics as PerformanceMetrics
from src.agents.core.state import TaskStatus as TaskStatus
from src.agents.core.state import ToolExecutionResult as ToolExecutionResult
from src.agents.core.state import UserRequest as UserRequest
from src.agents.tool import ToolAgentLoop as ToolAgentLoop
from src.agents.tool import ToolAgentLoopConfig as ToolAgentLoopConfig
from src.internal.connectors import ConnectorFailure as ConnectorFailure
from src.internal.connectors import Document as Document
from src.internal.connectors import HierarchyNode as HierarchyNode
from src.internal.connectors import SlimDocument as SlimDocument
from src.context.retrieval.client import SearchClient as SearchClient
from src.context.retrieval.client import SearchClientConfig as SearchClientConfig
from src.context.search import AgentContext as AgentContext
from src.context.search import SearchContext as SearchContext
from src.context.search import SearchResult as SearchResult
from src.internal.document_index.retrieval import SparseRetriever as SparseRetriever
from src.internal.document_index.retrieval import (
    SparseRetrieverConfig as SparseRetrieverConfig,
)
from src.internal.tools.base import FunctionTool as FunctionTool
from src.internal.tools.base import Tool as Tool
from src.internal.tools.base import ToolSchema as ToolSchema
from src.internal.tools.parsers import FunctionCall as FunctionCall
from src.internal.tools.parsers import HermesToolParser as HermesToolParser
from src.internal.tools.parsers import JSONToolParser as JSONToolParser
from src.internal.tools.parsers import Llama3ToolParser as Llama3ToolParser
from src.internal.tools.parsers import ToolParser as ToolParser

# Torch-heavy modules — loaded on first access, never at import time.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # agents.components.result_evaluation (pulls torch transitively — keep lazy)
    "QueryEvaluation": ("src.agents.components.result_evaluation", "QueryEvaluation"),
    "SearchEvaluationConfig": (
        "src.agents.components.result_evaluation",
        "SearchEvaluationConfig",
    ),
    "SearchResultEvaluator": (
        "src.agents.components.result_evaluation",
        "SearchResultEvaluator",
    ),
    "SearchRoundEvaluation": (
        "src.agents.components.result_evaluation",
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
        "src.internal.servers.web_search.google",
        "OnlineSearchConfig",
    ),
    "OnlineSearchEngine": (
        "src.internal.servers.web_search.google",
        "OnlineSearchEngine",
    ),
    "SerpSearchConfig": ("src.internal.servers.web_search.serp", "SerpSearchConfig"),
    "SerpSearchEngine": ("src.internal.servers.web_search.serp", "SerpSearchEngine"),
    "RerankerConfig": ("src.internal.servers.retrieval.rerank", "RerankerConfig"),
    "create_base_app": ("src.internal.servers.app", "create_base_app"),
    "create_search_app": ("src.internal.servers.app", "create_search_app"),
    "format_document": ("src.internal.servers.app", "format_document"),
    # backend.document_index.index_builder
    "IndexBuilder": ("src.internal.document_index.index_builder", "IndexBuilder"),
    "IndexBuilderConfig": (
        "src.internal.document_index.index_builder",
        "IndexBuilderConfig",
    ),
    "prepare_texts": ("src.internal.document_index.index_builder", "prepare_texts"),
    "resolve_pooling_method": (
        "src.internal.document_index.index_builder",
        "resolve_pooling_method",
    ),
    "pooling": ("src.internal.document_index.index_builder", "pooling"),
    "set_hnsw_ef_construction": (
        "src.internal.document_index.index_builder",
        "set_hnsw_ef_construction",
    ),
    "set_hnsw_ef_search": (
        "src.internal.document_index.index_builder",
        "set_hnsw_ef_search",
    ),
    # backend.document_index.retrieval
    "DenseRetriever": ("src.internal.document_index.retrieval", "DenseRetriever"),
    "DenseRetrieverConfig": (
        "src.internal.document_index.retrieval",
        "DenseRetrieverConfig",
    ),
    # internal.servers.retrieval.rerank
    "SentenceTransformerReranker": (
        "src.internal.servers.retrieval.rerank",
        "SentenceTransformerReranker",
    ),
    "get_reranker": ("src.internal.servers.retrieval.rerank", "get_reranker"),
    "passage_to_string": ("src.internal.servers.retrieval.rerank", "passage_to_string"),
    "string_to_document": (
        "src.internal.servers.retrieval.rerank",
        "string_to_document",
    ),
    # backend.document_index.text
    "SOS_token": ("src.internal.document_index.text", "SOS_token"),
    "EOS_token": ("src.internal.document_index.text", "EOS_token"),
    "MAX_LENGTH": ("src.internal.document_index.text", "MAX_LENGTH"),
    "normalize_text": ("src.internal.document_index.text", "normalize_text"),
    "normalize_document": ("src.internal.document_index.text", "normalize_document"),
    "tokenize_text": ("src.internal.document_index.text", "tokenize_text"),
    "tokenize_document": ("src.internal.document_index.text", "tokenize_document"),
    "build_vocabulary_from_sequences": (
        "src.internal.document_index.text",
        "build_vocabulary_from_sequences",
    ),
    "extract_keywords": ("src.internal.document_index.text", "extract_keywords"),
    # context
    "AgentBehavior": ("src.context", "AgentBehavior"),
    "AgentBehaviorConfig": ("src.context", "AgentBehaviorConfig"),
    "AnswerGenerationRequest": ("src.context", "AnswerGenerationRequest"),
    "AnswerGenerationResult": ("src.context", "AnswerGenerationResult"),
    "AnswerStyle": ("src.context", "AnswerStyle"),
    "ChatMessage": ("src.context", "ChatMessage"),
    "ContextDocument": ("src.context", "ContextDocument"),
    "ContextSection": ("src.context", "ContextSection"),
    "EvidenceSnippet": ("src.context", "EvidenceSnippet"),
    "LLMResponse": ("src.context", "LLMResponse"),
    "PromptBundle": ("src.context", "PromptBundle"),
    "SearchContextBundle": ("src.context", "SearchContextBundle"),
    "SearchFilters": ("src.context", "SearchFilters"),
    "SearchRequest": ("src.context", "SearchRequest"),
    "SearchType": ("src.context", "SearchType"),
    "answer_with_retrieval": ("src.context", "answer_with_retrieval"),
    "build_answer_prompt": ("src.context", "build_answer_prompt"),
    "build_chat_prompt": ("src.context", "build_chat_prompt"),
    "build_context_bundle": ("src.context", "build_context_bundle"),
    "build_retrieval_prompt": ("src.context", "build_retrieval_prompt"),
    "extract_citations": ("src.context", "extract_citations"),
    "generate_answer": ("src.context", "generate_answer"),
    "rank_evidence_snippets": ("src.context", "rank_evidence_snippets"),
    "retrieve_context": ("src.context", "retrieve_context"),
    "synthesize_answer_from_context": (
        "src.context",
        "synthesize_answer_from_context",
    ),
    # feature_flags
    "EnvFeatureFlagProvider": ("src.internal.feature_flags", "EnvFeatureFlagProvider"),
    "NoOpFeatureFlagProvider": (
        "src.internal.feature_flags",
        "NoOpFeatureFlagProvider",
    ),
    "StaticFeatureFlagProvider": (
        "src.internal.feature_flags",
        "StaticFeatureFlagProvider",
    ),
    "get_feature_flag_provider": (
        "src.internal.feature_flags",
        "get_feature_flag_provider",
    ),
    "is_feature_enabled": ("src.internal.feature_flags", "is_feature_enabled"),
    # hooks
    "HookConfig": ("src.internal.hooks", "HookConfig"),
    "HookExecutionError": ("src.internal.hooks", "HookExecutionError"),
    "HookFailStrategy": ("src.internal.hooks", "HookFailStrategy"),
    "HookPoint": ("src.internal.hooks", "HookPoint"),
    "HookRegistry": ("src.internal.hooks", "HookRegistry"),
    "HookSkipped": ("src.internal.hooks", "HookSkipped"),
    "HookSoftFailed": ("src.internal.hooks", "HookSoftFailed"),
    "execute_hook": ("src.internal.hooks", "execute_hook"),
    # internal.db
    "AgenticSearchStore": ("src.internal.db", "AgenticSearchStore"),
    "ChatMessageRecord": ("src.internal.db", "ChatMessageRecord"),
    "ChatSessionRecord": ("src.internal.db", "ChatSessionRecord"),
    "GroupRecord": ("src.internal.db", "GroupRecord"),
    "UserRecord": ("src.internal.db", "UserRecord"),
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
