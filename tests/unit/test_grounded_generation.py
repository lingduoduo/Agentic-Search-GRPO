"""Guarded answer-generation behavior."""

from __future__ import annotations

import json

import pytest
import requests

import src.internal.core.rag as context_api
from src.internal.core.rag import (
    CANONICAL_ABSTENTION,
    AnswerGenerationRequest,
    ChatMessage,
    EvidenceSource,
    LLMResponse,
    LLMTimeoutError,
    SchemaUnsupportedError,
    StructuredCompletionMetadata,
    StructuredOutputCapability,
    TIMEOUT_DEGRADED_ANSWER,
    VerificationStatus,
    build_context_bundle,
    generate_answer,
)
from src.internal.core.rag.search_state import SearchResult


class SequenceLLM:
    def __init__(
        self, *responses: object, capability=StructuredOutputCapability.PROMPT_ONLY
    ) -> None:
        self.responses = list(responses)
        self.calls: list[object] = []
        self.structured_output_capability = capability

    def complete(self, messages, **kwargs):
        self.calls.append(
            type(
                "Call",
                (),
                {
                    "messages": messages,
                    "structured_output": kwargs.get("structured_output"),
                },
            )()
        )
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response if isinstance(response, LLMResponse) else LLMResponse(response)


def _bundle():
    return build_context_bundle(
        "What is FAISS?",
        [
            SearchResult(
                title="FAISS",
                contents='"FAISS"\nFAISS is a library for efficient vector similarity search.',
                score=0.9,
            )
        ],
    )


def _draft(*claims: tuple[str, list[str]], abstain: bool = False) -> str:
    return json.dumps(
        {
            "claims": [
                {"text": text, "evidence_ids": evidence_ids}
                for text, evidence_ids in claims
            ],
            "missing_information": [],
            "abstain": abstain,
        }
    )


def test_guarded_generation_renders_valid_supported_draft():
    llm = SequenceLLM(_draft(("FAISS enables vector similarity search.", ["D1"])))

    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=_bundle()), llm=llm
    )

    assert result.answer == "FAISS enables vector similarity search. [D1]"
    assert result.citations == ["D1"]
    assert result.confidence > 0
    assert result.verification_status is VerificationStatus.VERIFIED
    assert result.abstained is False
    assert len(llm.calls) == 1


def test_guarded_generation_retries_once_with_verifier_feedback():
    llm = SequenceLLM(
        _draft(("Tomorrow's forecast predicts rain.", ["D1"])),
        _draft(("FAISS enables vector similarity search.", ["D1"])),
    )

    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=_bundle()), llm=llm
    )

    assert result.answer == "FAISS enables vector similarity search. [D1]"
    assert len(llm.calls) == 2
    retry_text = "\n".join(message.content for message in llm.calls[1].messages)
    assert "Tomorrow's forecast predicts rain" in retry_text
    assert "insufficient lexical support" in retry_text


def test_guarded_initial_prompt_preserves_history_before_current_request():
    history = [
        ChatMessage(role="user", content="Earlier user question"),
        ChatMessage(role="assistant", content="Earlier assistant answer"),
    ]
    llm = SequenceLLM(_draft(("FAISS enables vector similarity search.", ["D1"])))

    generate_answer(
        AnswerGenerationRequest(
            question="What is FAISS?", context=_bundle(), chat_history=history
        ),
        llm=llm,
    )

    messages = llm.calls[0].messages
    assert [message.role for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert [message.content for message in messages[1:3]] == [
        "Earlier user question",
        "Earlier assistant answer",
    ]
    assert messages[-1].content.startswith("Question:\nWhat is FAISS?")
    assert "evidence_ids" in messages[0].content


def test_guarded_corrective_prompt_preserves_history_before_current_request():
    history = [
        ChatMessage(role="user", content="Earlier user question"),
        ChatMessage(role="assistant", content="Earlier assistant answer"),
    ]
    llm = SequenceLLM(
        _draft(("Tomorrow's forecast predicts rain.", ["D1"])),
        _draft(("FAISS enables vector similarity search.", ["D1"])),
    )

    generate_answer(
        AnswerGenerationRequest(
            question="What is FAISS?", context=_bundle(), chat_history=history
        ),
        llm=llm,
    )

    messages = llm.calls[1].messages
    assert [message.role for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert [message.content for message in messages[1:3]] == [
        "Earlier user question",
        "Earlier assistant answer",
    ]
    assert messages[-1].content.startswith("Question:\nWhat is FAISS?")
    assert "Verifier feedback:" in messages[-1].content
    assert "evidence_ids" in messages[0].content


def test_guarded_generation_removes_unsupported_claims_after_retry():
    mixed = _draft(
        ("FAISS enables vector similarity search.", ["D1"]),
        ("Tomorrow's forecast predicts rain.", ["D1"]),
    )
    llm = SequenceLLM(mixed, mixed)

    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=_bundle()), llm=llm
    )

    assert result.answer == "FAISS enables vector similarity search. [D1]"
    assert "weather" not in result.answer
    assert result.verification_status is VerificationStatus.PARTIAL
    assert len(llm.calls) == 2


def test_guarded_generation_retries_malformed_output_then_abstains():
    llm = SequenceLLM("not json", "still not json")

    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=_bundle()), llm=llm
    )

    assert result.answer == CANONICAL_ABSTENTION
    assert result.confidence == 0.0
    assert result.verification_status is VerificationStatus.ABSTAINED
    assert result.abstained is True
    assert len(llm.calls) == 2


def test_guarded_generation_honors_explicit_total_abstention():
    llm = SequenceLLM(_draft(abstain=True))

    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=_bundle()), llm=llm
    )

    assert result.answer == CANONICAL_ABSTENTION
    assert result.abstained is True
    assert len(llm.calls) == 1


def test_guarded_generation_abstains_without_calling_llm_when_evidence_is_empty():
    empty = build_context_bundle("What is FAISS?", [])
    llm = SequenceLLM(_draft(("Invented answer.", ["D1"])))

    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=empty), llm=llm
    )

    assert result.answer == CANONICAL_ABSTENTION
    assert result.abstained is True
    assert result.structured_output_requested is False
    assert llm.calls == []


def test_schema_unsupported_downgrades_without_consuming_semantic_retry():
    llm = SequenceLLM(
        SchemaUnsupportedError("unsupported"),
        "not json",
        _draft(("FAISS enables vector similarity search.", ["D1"])),
        capability=StructuredOutputCapability.JSON_SCHEMA,
    )
    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=_bundle()), llm=llm
    )
    assert [call.structured_output is not None for call in llm.calls] == [
        True,
        False,
        False,
    ]
    assert result.retry_count == 1
    assert result.structured_output_requested is True
    assert result.structured_output_downgraded is True


def test_native_schema_success_and_prompt_only_compatibility():
    draft = _draft(("FAISS enables vector similarity search.", ["D1"]))
    native = SequenceLLM(
        LLMResponse(
            draft, structured=StructuredCompletionMetadata(requested=True, applied=True)
        ),
        capability=StructuredOutputCapability.JSON_SCHEMA,
    )
    prompt_only = SequenceLLM(draft)
    native_result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=_bundle()),
        llm=native,
    )
    prompt_only_result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=_bundle()),
        llm=prompt_only,
    )
    assert native.calls[0].structured_output.name == "answer_draft"
    assert prompt_only.calls[0].structured_output is None
    assert native_result.structured_output_applied is True
    assert native_result.structured_output_requested is True
    assert prompt_only_result.structured_output_requested is False


def test_refusal_abstains_without_exposing_text():
    llm = SequenceLLM(
        LLMResponse(
            "sensitive refusal",
            structured=StructuredCompletionMetadata(
                requested=True, applied=True, refused=True
            ),
        ),
        capability=StructuredOutputCapability.JSON_SCHEMA,
    )
    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=_bundle()), llm=llm
    )
    assert result.answer == CANONICAL_ABSTENTION
    assert result.abstained is True
    assert result.structured_output_category == "refused"


def test_incomplete_may_consume_semantic_retry():
    llm = SequenceLLM(
        LLMResponse(
            "partial",
            structured=StructuredCompletionMetadata(
                requested=True, applied=True, incomplete_reason="length"
            ),
        ),
        _draft(("FAISS enables vector similarity search.", ["D1"])),
        capability=StructuredOutputCapability.JSON_SCHEMA,
    )
    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=_bundle()), llm=llm
    )
    assert result.retry_count == 1
    assert result.answer.startswith("FAISS")
    assert result.structured_output_category == "incomplete"


def test_ordinary_provider_error_propagates_without_downgrade():
    llm = SequenceLLM(
        requests.ConnectionError("connection refused"),
        capability=StructuredOutputCapability.JSON_SCHEMA,
    )
    with pytest.raises(requests.ConnectionError):
        generate_answer(
            AnswerGenerationRequest(question="What is FAISS?", context=_bundle()),
            llm=llm,
        )
    assert len(llm.calls) == 1


def test_legacy_disabled_mode_never_requests_schema():
    llm = SequenceLLM("legacy", capability=StructuredOutputCapability.JSON_SCHEMA)
    result = generate_answer(
        AnswerGenerationRequest(
            question="What is FAISS?",
            context=_bundle(),
            grounded_generation=context_api.GroundedGenerationConfig(enabled=False),
        ),
        llm=llm,
    )
    assert result.structured_output_requested is False
    assert llm.calls[0].structured_output is None


def test_guarded_generation_never_exceeds_two_llm_calls():
    llm = SequenceLLM("bad", "bad", _draft(("FAISS is a library.", ["D1"])))

    generate_answer(
        AnswerGenerationRequest(
            question="What is FAISS?",
            context=_bundle(),
            grounded_generation=context_api.GroundedGenerationConfig(max_retries=10),
        ),
        llm=llm,
    )

    assert len(llm.calls) == 2


def test_llm_timeout_returns_degraded_answer_without_retrying():
    llm = SequenceLLM(LLMTimeoutError("LLM request timed out"))

    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=_bundle()), llm=llm
    )

    assert result.answer == TIMEOUT_DEGRADED_ANSWER
    assert result.confidence == 0.0
    assert result.verification_status is VerificationStatus.ABSTAINED
    assert result.abstained is True
    assert result.structured_output_category == "timeout"
    assert result.citations == []
    assert len(llm.calls) == 1  # a timeout must not consume a retry


def test_timeout_answer_is_distinct_from_evidence_abstention():
    assert TIMEOUT_DEGRADED_ANSWER != CANONICAL_ABSTENTION
    assert "evidence" not in TIMEOUT_DEGRADED_ANSWER.lower()


def test_disabling_guard_preserves_legacy_free_text_generation():
    llm = SequenceLLM("Legacy free text [D1].")

    result = generate_answer(
        AnswerGenerationRequest(
            question="What is FAISS?",
            context=_bundle(),
            grounded_generation=context_api.GroundedGenerationConfig(enabled=False),
        ),
        llm=llm,
    )

    assert result.answer == "Legacy free text [D1]."
    assert result.citations == ["D1"]
    assert result.confidence is None
    assert result.verification_status is None
    assert result.abstained is False


def test_structured_and_corrective_prompts_require_evidence_ids_and_uncertainty():
    from src.internal.core.rag import (
        build_corrective_answer_prompt,
        build_structured_answer_prompt,
    )

    initial = build_structured_answer_prompt("What is FAISS?", _bundle())
    corrective = build_corrective_answer_prompt(
        "What is FAISS?",
        _bundle(),
        original_draft="bad draft",
        verifier_feedback="unsupported claim",
    )

    assert "evidence_ids" in initial.system
    assert "uncertain" in (initial.system + initial.user).lower()
    assert "bad draft" in corrective.user
    assert "unsupported claim" in corrective.user
    assert "remove unsupported" in corrective.user.lower()


def test_extractive_fallback_abstains_without_relevant_snippet():
    unrelated = build_context_bundle(
        "What is FAISS?",
        [SearchResult(title="Cooking", contents="Bake the bread for thirty minutes.")],
    )

    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=unrelated), llm=None
    )

    assert result.answer == CANONICAL_ABSTENTION
    assert result.abstained is True


def test_extractive_fallback_empty_evidence_uses_canonical_abstention_metadata():
    empty = build_context_bundle("What is FAISS?", [])

    result = generate_answer(
        AnswerGenerationRequest(question="What is FAISS?", context=empty), llm=None
    )

    assert result.answer == "I don't know based on the available evidence."
    assert result.citations == []
    assert result.verification_status is VerificationStatus.ABSTAINED
    assert result.confidence == 0.0
    assert result.abstained is True
    assert result.retry_count == 0
    assert result.structured_output_requested is False


def test_extractive_fallback_uses_retrieval_only_normalized_evidence():
    context = build_context_bundle("What is FAISS?", [])
    evidence = [
        EvidenceSource(
            id="D7",
            text="FAISS provides efficient vector similarity search.",
            title="Normalized retrieval",
            url="https://example.test/faiss",
            metadata={"document_id": "faiss-guide"},
        )
    ]

    result = generate_answer(
        AnswerGenerationRequest(
            question="What is FAISS?", context=context, evidence=evidence
        ),
        llm=None,
    )

    assert result.answer == "FAISS provides efficient vector similarity search. [D7]"
    assert result.citations == ["D7"]
    assert result.verification_status is VerificationStatus.VERIFIED


def test_extractive_fallback_uses_tool_only_evidence_and_preserves_source_metadata():
    context = build_context_bundle("What is the service status?", [])
    tool_source = EvidenceSource(
        id="T1",
        text="The service status is operational.",
        title="Status API",
        url="https://status.example.test",
        provenance="tool",
        tool_name="read_status",
        metadata={"region": "us-east"},
    )

    result = generate_answer(
        AnswerGenerationRequest(
            question="What is the service status?",
            context=context,
            evidence=[tool_source],
        ),
        llm=None,
    )

    assert result.answer == "The service status is operational. [T1]"
    assert result.citations == ["T1"]
    assert result.tool_evidence == [tool_source]
    assert result.tool_evidence[0].url == "https://status.example.test"
    assert result.tool_evidence[0].metadata == {"region": "us-east"}


def test_extractive_fallback_ranks_mixed_retrieval_and_tool_evidence():
    context = build_context_bundle("FAISS service latency", [])
    evidence = [
        EvidenceSource(
            id="D1",
            text="FAISS is a vector similarity search library.",
            title="FAISS guide",
        ),
        EvidenceSource(
            id="T1",
            text="Current FAISS service latency is 12 milliseconds.",
            title="Latency monitor",
            provenance="tool",
            tool_name="read_latency",
        ),
    ]

    result = generate_answer(
        AnswerGenerationRequest(
            question="FAISS service latency", context=context, evidence=evidence
        ),
        llm=None,
    )

    assert "Current FAISS service latency is 12 milliseconds. [T1]" in result.answer
    assert result.citations[0] == "T1"
    assert set(result.citations) == {"T1", "D1"}


def test_extractive_fallback_confidence_uses_verification_formula_and_sufficiency():
    context = build_context_bundle("What is FAISS?", [])
    evidence = [
        EvidenceSource(
            id="D1",
            text="FAISS is a vector similarity search library.",
            title="FAISS",
        ),
        EvidenceSource(
            id="D2",
            text="Bread should bake for thirty minutes.",
            title="Cooking",
        ),
    ]

    high = generate_answer(
        AnswerGenerationRequest(
            question="What is FAISS?",
            context=context,
            evidence=evidence,
            evidence_sufficiency=1.0,
        ),
        llm=None,
    )
    low = generate_answer(
        AnswerGenerationRequest(
            question="What is FAISS?",
            context=context,
            evidence=evidence,
            evidence_sufficiency=0.0,
        ),
        llm=None,
    )

    # support=1/1, evidence coverage=1/2, then supplied sufficiency.
    assert high.confidence == pytest.approx(0.9)
    assert low.confidence == pytest.approx(0.7)
    assert high.confidence != 1.0


def test_result_metadata_defaults_remain_backward_compatible():
    from src.internal.core.rag.models import AnswerGenerationResult
    from src.internal.core.rag.prompts import build_answer_prompt

    bundle = _bundle()
    result = AnswerGenerationResult(
        answer="answer",
        citations=[],
        context=bundle,
        prompt=build_answer_prompt("q", bundle),
    )

    assert result.confidence is None
    assert result.verification_status is None
    assert result.abstained is False
    assert result.tool_evidence == []
