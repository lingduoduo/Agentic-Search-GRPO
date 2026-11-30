"""Tests for shared causal-LM response log-probability arithmetic."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
import torch
import torch.nn as nn


class PositionLogitModel(nn.Module):
    """Deterministic logits that distinguish both position and token index."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        batch_size, sequence_len = input_ids.shape
        positions = torch.arange(
            sequence_len, dtype=torch.float32, device=input_ids.device
        ).view(1, sequence_len, 1)
        vocabulary = torch.arange(
            self.vocab_size, dtype=torch.float32, device=input_ids.device
        ).view(1, 1, self.vocab_size)
        logits = positions * 10 + vocabulary
        return SimpleNamespace(logits=logits.expand(batch_size, -1, -1))


def test_response_log_probs_align_logits_with_the_tokens_they_predict():
    torch = pytest.importorskip("torch", exc_type=ImportError)
    from src.training.post_training.log_probs import get_response_log_probs

    model = PositionLogitModel(vocab_size=7)
    ids = torch.tensor([[1, 2, 3, 4, 0]])
    mask = torch.tensor([[1, 1, 0]])
    actual = get_response_log_probs(model, ids, prompt_len=2, response_mask=mask)
    expected = torch.log_softmax(model(ids).logits[:, 1:-1], dim=-1)
    expected = expected.gather(-1, ids[:, 2:].unsqueeze(-1)).squeeze(-1) * mask
    torch.testing.assert_close(actual, expected)


def test_dpo_and_grpo_use_the_shared_helper():
    from src.training.post_training import log_probs
    from src.training.post_training.dpo import trainer as dpo_trainer
    from src.training.post_training.grpo import training as grpo_training

    assert dpo_trainer.get_response_log_probs is log_probs.get_response_log_probs
    assert grpo_training.get_response_log_probs is log_probs.get_response_log_probs


def test_grpo_lazy_export_accepts_input_ids_keyword():
    from src.training.post_training.grpo import get_response_log_probs

    model = PositionLogitModel(vocab_size=7)
    input_ids = torch.tensor([[1, 2, 3, 4, 0]])
    response_mask = torch.tensor([[1, 1, 0]])

    actual = get_response_log_probs(
        model,
        input_ids=input_ids,
        prompt_len=2,
        response_mask=response_mask,
    )
    expected = torch.log_softmax(model(input_ids).logits[:, 1:-1], dim=-1)
    expected = (
        expected.gather(-1, input_ids[:, 2:].unsqueeze(-1)).squeeze(-1) * response_mask
    )
    torch.testing.assert_close(actual, expected)


def _tiny_rope_model():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=0,
    )
    return transformers.LlamaForCausalLM(config).eval()


def test_left_padding_does_not_shift_rope_positions():
    """A left-padded row scores exactly like the same row unpadded.

    Without an attention mask the model attends to the pads and numbers
    positions from the first pad, which shifts every rotary phase.
    """
    from src.training.post_training.log_probs import get_response_log_probs

    model = _tiny_rope_model()
    prompt = torch.tensor([[5, 6, 7]])
    response = torch.tensor([[8, 9, 10]])
    response_mask = torch.ones_like(response)
    with torch.no_grad():
        unpadded = get_response_log_probs(
            model, torch.cat([prompt, response], dim=1), 3, response_mask
        )
        padded_ids = torch.cat(
            [torch.zeros(1, 2, dtype=torch.long), prompt, response], dim=1
        )
        padded = get_response_log_probs(
            model,
            padded_ids,
            5,
            response_mask,
            attention_mask=(padded_ids != 0).long(),
        )
    torch.testing.assert_close(padded, unpadded, atol=1e-5, rtol=0)


def test_mixed_length_batch_matches_rows_scored_alone():
    from src.training.post_training.log_probs import get_response_log_probs

    model = _tiny_rope_model()
    prompts = [[5, 6, 7, 11], [12, 13]]
    response = torch.tensor([[8, 9], [14, 15]])
    response_mask = torch.ones_like(response)
    width = max(map(len, prompts))
    batch_prompt = torch.tensor([[0] * (width - len(p)) + p for p in prompts])
    prompt_mask = (batch_prompt != 0).long()
    with torch.no_grad():
        batched = get_response_log_probs(
            model,
            torch.cat([batch_prompt, response], dim=1),
            width,
            response_mask,
            attention_mask=torch.cat([prompt_mask, response_mask], dim=1),
        )
        alone = torch.cat(
            [
                get_response_log_probs(
                    model,
                    torch.cat([torch.tensor([p]), response[i : i + 1]], dim=1),
                    len(p),
                    response_mask[i : i + 1],
                )
                for i, p in enumerate(prompts)
            ]
        )
    torch.testing.assert_close(batched, alone, atol=1e-5, rtol=0)
