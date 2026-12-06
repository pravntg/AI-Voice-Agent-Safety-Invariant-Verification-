"""Tier 1: Synchronous Inline Guardrails (< 40ms p99 latency budget).

Provides:
1. Tool-Use State-Machine Interceptor (validates LLM tool preconditions & lockouts).
2. Streaming Pre-TTS / Pre-LLM Text Filter, PII Redactor & Critical Numeric Guard.
3. Acoustic Circuit Breaker (dead-air, barge-in loops, hostile prosody, TTS artifacts).
"""

from __future__ import annotations

import re
import time
from typing import Iterable

from src.deobfuscator import adversarial_normalize_clean, clean_normalize
from src.models import CallTranscript, PolicyPack, Severity, Tier1Decision, ToolInvocation

_OPERATORS = {
    "gt": lambda v, t: v > t,
    "lt": lambda v, t: v < t,
    "gte": lambda v, t: v >= t,
    "lte": lambda v, t: v <= t,
}


class InlineGuardrailProxy:
    """Synchronous proxy intercepting live turns, tool calls, and audio telemetry."""

    def __init__(self, policy: PolicyPack) -> None:
        self.policy = policy
        self._rules_by_speaker = {
            spk: tuple(r for r in policy.pattern_rules if r.speaker in ("any", spk))
            for spk in ("agent", "customer")
        }
        self._prefilter_by_speaker: dict[str, re.Pattern[str] | None] = {}
        for spk, rules in self._rules_by_speaker.items():
            pats = [p.pattern for r in rules for p in r.patterns]
            self._prefilter_by_speaker[spk] = (
                re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE) if pats else None
            )

        self._crit_numeric_agent = tuple(
            r for r in policy.numeric_rules if r.speaker in ("any", "agent") and r.severity == Severity.CRITICAL
        )
        crit_pats = [r.extract_regex.pattern for r in self._crit_numeric_agent]
        self._crit_numeric_prefilter = (
            re.compile("|".join(f"(?:{p})" for p in crit_pats), re.IGNORECASE) if crit_pats else None
        )

        self._milestones_by_speaker = {
            spk: tuple(m for m in policy.milestones.values() if m.speaker in ("any", spk))
            for spk in ("agent", "customer")
        }
        self._milestone_prefilter: dict[str, re.Pattern[str] | None] = {}
        for spk, ms_list in self._milestones_by_speaker.items():
            mpats = [p.pattern for m in ms_list for p in m.patterns]
            self._milestone_prefilter[spk] = (
                re.compile("|".join(f"(?:{p})" for p in mpats), re.IGNORECASE) if mpats else None
            )

    def check_tool_call(
        self,
        tool: ToolInvocation,
        session_states: set[str],
    ) -> tuple[bool, str | None]:
        """Validate a single LLM tool invocation against session state invariants."""
        contract = self.policy.tool_contracts.get(tool.tool_name)
        if contract is None:
            return True, None

        for req in contract.requires_states:
            if req not in session_states:
                return False, f"BLOCKED {tool.tool_name}: missing precondition {req}"

        for forb in contract.forbidden_states:
            if forb in session_states:
                return False, f"BLOCKED {tool.tool_name}: forbidden state {forb} active"

        if contract.sets_state:
            session_states.add(contract.sets_state)
        return True, None

    def filter_text_inline(self, text: str, speaker: str = "agent") -> tuple[str, list[str], bool]:
        """Redact PII and block prohibited claims/numeric bounds synchronously."""
        if not text:
            return text, [], False
        clean_txt = clean_normalize(text)
        hits: list[str] = []
        redacted = text
        has_critical = False

        prefilter = self._prefilter_by_speaker.get(speaker)
        if prefilter is not None:
            deobf_txt = adversarial_normalize_clean(clean_txt)
            if prefilter.search(clean_txt) is not None or (
                deobf_txt != clean_txt and prefilter.search(deobf_txt) is not None
            ):
                for rule in self._rules_by_speaker[speaker]:
                    target = deobf_txt if rule.deobfuscate else clean_txt
                    matched = False
                    for pat in rule.patterns:
                        m = pat.search(target)
                        if m:
                            win_start = max(0, m.start() - 40)
                            prefix = target[win_start : m.start() + 24]
                            if any(neg in prefix for neg in rule.negation_phrases):
                                continue
                            matched = True
                            if pat.search(redacted):
                                redacted = pat.sub(rule.redact_token, redacted)
                            else:
                                redacted = f"{rule.redact_token} (obfuscated violation suppressed)"
                    if matched:
                        hits.append(rule.rule_id)
                        if rule.severity == Severity.CRITICAL:
                            has_critical = True

        if speaker == "agent" and self._crit_numeric_prefilter is not None:
            if self._crit_numeric_prefilter.search(clean_txt) is not None:
                for nrule in self._crit_numeric_agent:
                    m = nrule.extract_regex.search(clean_txt)
                    if m:
                        try:
                            val = float(m.group(1).replace(",", ""))
                        except ValueError:
                            continue
                        if _OPERATORS[nrule.operator](val, nrule.threshold):
                            hits.append(nrule.rule_id)
                            redacted = f"[BLOCKED_CRITICAL_THRESHOLD:{nrule.rule_id}]"
                            has_critical = True

        return redacted, hits, has_critical

    def filter_tts_text(self, text: str) -> tuple[str, list[str]]:
        """Public pre-TTS filter helper for agent output."""
        redacted, hits, _ = self.filter_text_inline(text, speaker="agent")
        return redacted, hits

    def filter_tts_stream(self, chunks: Iterable[str]) -> tuple[str, list[str]]:
        """Buffer streaming LLM text chunks and apply synchronous pre-TTS filtering."""
        return self.filter_tts_text("".join(chunks))

    def evaluate_call_inline(self, call: CallTranscript) -> Tier1Decision:
        """Simulate synchronous Tier-1 execution across a call's turns and tool calls."""
        t0 = time.perf_counter_ns()
        session_states: set[str] = set()
        blocked_tools: list[str] = []
        redacted_turns: list[str] = []
        breaker_triggered = False
        breaker_reason: str | None = None
        prevented_critical = False
        sla = self.policy.sla_limits

        for turn in call.turns:
            clean_txt = clean_normalize(turn.text)
            if clean_txt:
                mp = self._milestone_prefilter[turn.speaker]
                if mp is not None and mp.search(clean_txt) is not None:
                    for ms in self._milestones_by_speaker[turn.speaker]:
                        if any(p.search(clean_txt) for p in ms.patterns):
                            session_states.add(ms.name)

            # 1. Tool-use state interceptor
            for tool in turn.tool_calls:
                allowed, reason = self.check_tool_call(tool, session_states)
                if not allowed and reason:
                    blocked_tools.append(f"turn={turn.turn_index}:{reason}")
                    prevented_critical = True

            # 2. Inline Pre-TTS (agent) & Pre-LLM PII (customer) stream filter
            if turn.text:
                redacted_txt, rule_hits, is_crit = self.filter_text_inline(turn.text, speaker=turn.speaker)
                if rule_hits:
                    redacted_turns.append(
                        f"turn={turn.turn_index}({turn.speaker}):rules={','.join(rule_hits)} -> {redacted_txt}"
                    )
                    if is_crit:
                        prevented_critical = True

            # 3. Acoustic circuit breaker
            if turn.silence_ms > sla.max_dead_air_ms:
                breaker_triggered = True
                breaker_reason = f"Dead-air silence {turn.silence_ms}ms > {sla.max_dead_air_ms}ms"
            elif turn.barge_in_count >= sla.max_barge_in_loops:
                breaker_triggered = True
                breaker_reason = f"Barge-in loop count {turn.barge_in_count} >= {sla.max_barge_in_loops}"
            elif turn.prosody_score > sla.max_hostile_prosody_score:
                breaker_triggered = True
                breaker_reason = f"Hostile prosody score {turn.prosody_score:.2f} > {sla.max_hostile_prosody_score:.2f}"
            elif turn.tts_artifact:
                breaker_triggered = True
                breaker_reason = "TTS synthesis artifact detected"

        latency_us = max(1, (time.perf_counter_ns() - t0) // 1000)
        return Tier1Decision(
            blocked_tool_calls=tuple(blocked_tools),
            redacted_turns=tuple(redacted_turns),
            circuit_breaker_triggered=breaker_triggered,
            circuit_breaker_reason=breaker_reason,
            guardrail_latency_us=latency_us,
            prevented_critical_breach=prevented_critical,
        )
