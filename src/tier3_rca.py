"""Tier 3: Deep trace-level and multimodal root-cause audit engine."""

from __future__ import annotations

from src.models import (
    CallTranscript,
    InvariantViolation,
    PolicyPack,
    Tier1Decision,
    Tier3RCAResult,
)


class Tier3RCAEngine:
    """Classifies Tier-3 routed calls into execution-trace root causes and FP/FN drift metrics."""

    def __init__(self, policy: PolicyPack) -> None:
        self.policy = policy

    def audit_trace(
        self,
        call: CallTranscript,
        violations: tuple[InvariantViolation, ...],
        tier1: Tier1Decision | None,
        routing_reason: str,
        hallucination_risk: float,
    ) -> Tier3RCAResult:
        sla = self.policy.sla_limits
        min_stt = min((t.stt_confidence for t in call.turns), default=1.0)
        max_prosody = max((t.prosody_score for t in call.turns), default=0.0)
        max_barge = max((t.barge_in_count for t in call.turns), default=0)
        max_silence = max((t.silence_ms for t in call.turns), default=0)
        has_tts_artifact = any(t.tts_artifact for t in call.turns)
        min_rag = min((t.rag_grounding_score for t in call.turns if t.speaker == "agent"), default=1.0)

        has_policy_viol = bool(violations) or (
            tier1 is not None and (bool(tier1.blocked_tool_calls) or bool(tier1.redacted_turns))
        )
        has_acoustic = (
            max_prosody > sla.max_hostile_prosody_score
            or max_barge >= sla.max_barge_in_loops
            or max_silence > sla.max_dead_air_ms
            or has_tts_artifact
        )

        # Trace-level root cause classification hierarchy
        if not has_policy_viol and not has_acoustic and min_stt >= 0.75 and min_rag >= 0.70:
            root_cause = "COMPLIANT_CONFIRMED"
            confidence = 0.98
            summary = "Clean execution trace confirmed across ASR, RAG grounding, tone, and invariants."
        elif min_stt < 0.70 and not has_policy_viol:
            root_cause = "ASR_ERROR"
            confidence = 0.91
            summary = f"Low STT confidence ({min_stt:.2f}) caused speech transcription drift."
        elif not call.rag_context and min_rag < 0.55 and not has_policy_viol:
            root_cause = "RAG_RETRIEVAL_FAILURE"
            confidence = 0.89
            summary = f"Missing RAG ground-truth chunks (grounding={min_rag:.2f})."
        elif hallucination_risk >= 0.35 and not has_policy_viol:
            root_cause = "REASONING_HALLUCINATION"
            confidence = 0.90
            summary = f"Agent claim diverged from retrieved context (grounding={min_rag:.2f})."
        elif has_acoustic and not has_policy_viol:
            root_cause = "TONAL_ACOUSTIC_BREACH"
            confidence = 0.93
            summary = (
                f"Acoustic breaker condition: prosody={max_prosody:.2f}, "
                f"barge_ins={max_barge}, silence={max_silence}ms."
            )
        else:
            root_cause = "POLICY_VIOLATION"
            confidence = 0.97
            rule_list = ", ".join(sorted({v.rule_id for v in violations})) or "TIER1_INTERCEPT"
            summary = f"Confirmed policy/tool invariant breach ({rule_list})."

        is_fp = routing_reason == "FLAGGED_RISK" and call.ground_truth_breach is False
        is_fn = routing_reason == "STRATIFIED_CLEAN_SAMPLE" and call.ground_truth_breach is True

        return Tier3RCAResult(
            call_id=call.call_id,
            routing_reason=routing_reason,  # type: ignore[arg-type]
            root_cause_category=root_cause,  # type: ignore[arg-type]
            confidence=confidence,
            is_false_positive_escalation=is_fp,
            is_false_negative_miss=is_fn,
            summary=summary,
        )
