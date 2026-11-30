"""Post-training and fine-tuning for the search agent.

Shared building blocks live at this level -- ``data`` (prompt and dataset
construction) and ``reward`` (reward functions) are used by more than one
method. The RLAIF judges moved into ``grpo``, whose scripts are their only
consumers. Each method gets its own package: ``sft`` for
supervised fine-tuning, ``dpo`` for Direct Preference Optimization over
preference pairs, ``grpo`` for the GRPO stack, ``ppo`` for the clipped-surrogate
base layer it builds on, ``qlearning`` for the classical-RL demo, and ``eval``
for the benchmark harnesses.
"""

try:
    from src.training.post_training.grpo.algorithms import (
        GRPOAdvantageConfig as GRPOAdvantageConfig,
    )
    from src.training.post_training.grpo.algorithms import (
        PromptGroupSamplingConfig as PromptGroupSamplingConfig,
    )
    from src.training.post_training.grpo.algorithms import (
        compute_dapo_advantages as compute_dapo_advantages,
    )
    from src.training.post_training.grpo.algorithms import (
        compute_grpo_outcome_advantage as compute_grpo_outcome_advantage,
    )
    from src.training.post_training.grpo.algorithms import (
        score_prompt_group as score_prompt_group,
    )
    from src.training.post_training.ppo import PPORewardManager as PPORewardManager
    from src.training.post_training.grpo import (
        compute_grpo_policy_loss as compute_grpo_policy_loss,
    )
    from src.training.post_training.reward import BatchJudgeFn as BatchJudgeFn
    from src.training.post_training.reward import (
        CompositeRewardConfig as CompositeRewardConfig,
    )
    from src.training.post_training.reward import JudgeFn as JudgeFn
    from src.training.post_training.reward import (
        SearchRewardFunction as SearchRewardFunction,
    )
    from src.training.post_training.reward import (
        format_compliance_reward as format_compliance_reward,
    )
    from src.training.post_training.reward import token_f1_score as token_f1_score
    from src.training.post_training.sft.trainer import SFTExample as SFTExample
    from src.training.post_training.sft.trainer import (
        build_search_sft_example as build_search_sft_example,
    )
    from src.training.post_training.grpo.algorithms import (
        GoldAgreementJudge as GoldAgreementJudge,
    )
    from src.training.post_training.grpo.algorithms import LLMJudge as LLMJudge
    from src.training.post_training.grpo.algorithms import (
        SimulatedPreferenceJudge as SimulatedPreferenceJudge,
    )
    from src.training.post_training.grpo.algorithms import (
        judge_gold_agreement as judge_gold_agreement,
    )
    from src.training.post_training.data import PromptBatch as PromptBatch
    from src.training.post_training.data import (
        PromptTrainingExample as PromptTrainingExample,
    )
    from src.training.post_training.data import (
        build_search_rag_record as build_search_rag_record,
    )
    from src.training.post_training.data import (
        build_search_qa_messages as build_search_qa_messages,
    )
    from src.training.post_training.data import (
        build_search_qa_record as build_search_qa_record,
    )
    from src.training.post_training.data import (
        build_search_qa_prompt as build_search_qa_prompt,
    )
    from src.training.post_training.data import (
        format_rag_reference as format_rag_reference,
    )
    from src.training.post_training.data import (
        make_search_rag_map_fn as make_search_rag_map_fn,
    )
    from src.training.post_training.data import (
        make_search_qa_map_fn as make_search_qa_map_fn,
    )
    from src.training.post_training.data import (
        normalize_question_text as normalize_question_text,
    )
    from src.training.post_training.qlearning import QLearningAgent as QLearningAgent
    from src.training.post_training.qlearning import (
        SearchEnvironment as SearchEnvironment,
    )
except ImportError:
    pass
