"""Evaluate the SearchAgentLoop on the Bamboogle two-hop QA benchmark.

Quick start (local CPU, no server needed — slow but self-contained):
    python3 -m examples.run_bamboogle_eval --model Qwen/Qwen2.5-1.5B-Instruct --local

Server-backed (fast, e.g. mlx-lm or vLLM):
    python3 -m examples.run_bamboogle_eval \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --server_url http://localhost:8080 \\
        --search_url http://localhost:8000/retrieve \\
        --reward_preset second_pass \\
        --limit 125

Reward presets: sparse_final_only | simple_sparse | second_pass | third_pass
"""

from __future__ import annotations

import argparse
import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path


def write_summary_json(output_path: str, summary) -> "Path":
    """Write a flat summary JSON (BamboogleSummary fields) next to the rows file
    so the Dev Console eval-results panel can surface EM/contains at a glance."""
    import dataclasses
    import json
    from pathlib import Path

    path = Path(output_path).with_suffix(".summary.json")
    path.write_text(json.dumps(dataclasses.asdict(summary), indent=2))
    return path


def build_server_manager_from_args(args: argparse.Namespace, tokenizer: Any) -> Any:
    """Create the generation backend for the CLI's --local / --server_url choice.

    Public because run_bamboogle_synthetic_grpo evaluates the same agent from
    the same flags.
    """
    from src.internal.core.language_model.serving import build_server_manager

    if args.local:
        return build_server_manager(
            tokenizer,
            model=args.model,
            device=args.device,
            allow_unsafe_mps=args.allow_unsafe_mps,
            local_files_only=not args.allow_remote_model_downloads,
            generation_timeout_seconds=args.generation_timeout_seconds,
            generation_heartbeat_seconds=args.generation_heartbeat_seconds,
        )
    return build_server_manager(tokenizer, server_url=args.server_url, model=args.model)


def build_search_loop(
    args: argparse.Namespace, tokenizer: Any, server_manager: Any
) -> Any:
    """Build the search agent this benchmark evaluates.

    The evaluation thresholds are deliberately low: Bamboogle scores the final
    answer, so a round that returns one short snippet is still progress.
    """
    from src.internal.core.agent.core.base import (
        get_registered_agent_loop,
        resolve_agent_name,
    )
    from src.internal.core.agent.search import SearchAgentLoopConfig
    from src.internal.core.agent.components.result_evaluation import (
        SearchEvaluationConfig,
    )

    # Resolve the class the way run_agentic_search does, so the benchmark scores
    # whatever the "search" alias points at rather than a hardcoded class.
    loop_cls = get_registered_agent_loop(resolve_agent_name("search"))
    return loop_cls(
        tokenizer=tokenizer,
        server_manager=server_manager,
        search_config=SearchAgentLoopConfig(
            search_url=args.search_url,
            topk=args.topk,
            max_turns=args.max_turns,
            evaluation_config=SearchEvaluationConfig(
                min_results_per_query=1,
                min_total_results=2,
                min_content_length=10,
            ),
        ),
    )


def _build_agent(args: argparse.Namespace, tokenizer: Any, server_manager: Any) -> Any:
    class _SyncAgent:
        def invoke(self, state: dict) -> SimpleNamespace:
            question = state["messages"][0]["content"]
            loop = build_search_loop(args, tokenizer, server_manager)

            async def _run():
                try:
                    return await loop.run(
                        [{"role": "user", "content": question}],
                        sampling_params={
                            "temperature": args.temperature,
                            "max_tokens": args.max_tokens,
                        },
                    )
                finally:
                    await server_manager.aclose()

            output = asyncio.run(_run())
            if args.print_trace:
                print(f"\n{'=' * 60}")
                print(f"Q: {question}")
                print(f"{'=' * 60}")
                for msg in output.trajectory_messages:
                    role = msg.get("role", "?").upper()
                    content = msg.get("content", "")
                    print(f"\n[{role}]\n{content}")
                print(f"\n[FINAL ANSWER] {output.final_answer!r}")
                print(f"[TURNS] {output.num_turns}  [METRICS] {output.metrics}")
                print(f"{'=' * 60}\n")
            return SimpleNamespace(
                answer=output.final_answer or "",
                # Pass the real AgentLoopOutput so reward_fn gets full
                # search metadata (citations, rounds_used, fetch history).
                metadata={"loop_output": output},
            )

    return _SyncAgent()


def _build_reward_fn(preset: str | None) -> Any:
    if preset is None:
        return None
    from src.training.post_training.reward import (
        SearchRewardConfig,
        SearchRewardFunction,
    )

    presets = {
        "sparse_final_only": SearchRewardConfig.sparse_final_only,
        "simple_sparse": SearchRewardConfig.simple_sparse_with_search_penalty,
        "second_pass": SearchRewardConfig.second_pass,
        "third_pass": SearchRewardConfig.third_pass_with_format,
    }
    return SearchRewardFunction(presets[preset]())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate SearchAgentLoop on Bamboogle.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="HuggingFace model name or path")
    parser.add_argument(
        "--local", action="store_true", help="Run model in-process (no vLLM)"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for local inference: cpu, mps, cuda, or auto",
    )
    parser.add_argument(
        "--allow_unsafe_mps",
        action="store_true",
        help="Allow MPS generation on macOS (may segfault on old torch/transformers; safe on torch>=2.3)",
    )
    parser.add_argument(
        "--allow_remote_model_downloads",
        action="store_true",
        help="Download model weights from HuggingFace if not cached locally",
    )
    parser.add_argument(
        "--server_url",
        default="http://localhost:8080",
        help="OpenAI-compatible server URL (mlx-lm, vLLM, Ollama, …)",
    )
    parser.add_argument("--search_url", default="http://localhost:8000/retrieve")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--max_turns", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument(
        "--reward_preset",
        choices=["sparse_final_only", "simple_sparse", "second_pass", "third_pass"],
        default=None,
        help="SearchRewardFunction preset for shaped reward scoring alongside EM/contains",
    )
    parser.add_argument(
        "--limit", type=int, default=20, help="Number of examples (max 125)"
    )
    parser.add_argument("--output", default="bamboogle_results.jsonl")
    parser.add_argument(
        "--generation_timeout_seconds",
        type=float,
        default=0.0,
        help="Local generation wall-clock timeout in seconds; 0 disables (default for benchmarks)",
    )
    parser.add_argument(
        "--generation_heartbeat_seconds",
        type=float,
        default=10.0,
        help="How often local generation prints a still-running heartbeat",
    )
    parser.add_argument(
        "--print_output",
        action="store_true",
        help="Print each question, raw prediction, and gold answers (useful for smoke-testing)",
    )
    parser.add_argument(
        "--print_trace",
        action="store_true",
        help="Print the full agent trajectory per example: every turn, search results, and final answer",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of questions to evaluate in parallel (default: 1 = serial). "
        "Values of 4-8 work well with SerpAPI free tier.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip examples already in the output file and append new results.",
    )
    args = parser.parse_args()

    from transformers import AutoTokenizer

    print(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=not args.allow_remote_model_downloads,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    from src.training.post_training.eval.bamboogle import evaluate_bamboogle

    server_manager = build_server_manager_from_args(args, tokenizer)
    agent = _build_agent(args, tokenizer, server_manager)
    reward_fn = _build_reward_fn(args.reward_preset)

    summary, rows = evaluate_bamboogle(
        agent,
        reward_fn=reward_fn,
        limit=args.limit,
        output_path=args.output,
        verbose=True,
        concurrency=args.concurrency,
        resume=args.resume,
    )
    write_summary_json(args.output, summary)

    if args.print_output:
        print("\n--- per-example predictions ---")
        for r in rows:
            print(f"Q : {r.question}")
            print(f"A : {r.prediction!r}")
            print(f"Gold: {r.golden_answers}")
            print(f"EM={r.exact_match:.0f}  contains={r.contains_match:.0f}")
            print()


if __name__ == "__main__":
    main()
