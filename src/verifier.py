"""Deterministic, high-throughput 3-tier voice-agent safety and invariant verifier."""

from __future__ import annotations

import hashlib
import re
import time
from typing import Iterable, Sequence

from src.deobfuscator import adversarial_normalize_clean, clean_normalize
from src.models import (
    CallAuditResult,
    CallTranscript,
    CompiledMilestone,
    CompiledNumericRule,
    CompiledPatternRule,
    InvariantViolation,
    PolicyPack,
    Severity,
    Tier1Decision,
    Tier3RCAResult,
)
from src.tier1_guardrail import InlineGuardrailProxy
from src.tier2_triage import Tier2SemanticScorer, should_stratified_sample_clean
from src.tier3_rca import Tier3RCAEngine

_OPERATORS = {
    "gt": lambda v, t: v > t,
    "lt": lambda v, t: v < t,
    "gte": lambda v, t: v >= t,
    "lte": lambda v, t: v <= t,
}

_NEGATION_WINDOW_CHARS = 40


def _fingerprint_call(call: CallTranscript, policy: PolicyPack) -> str:
    """Compute a deterministic SHA-256 fingerprint for idempotent audit deduplication."""
    hasher = hashlib.sha256()
    hasher.update(call.call_id.encode("utf-8"))
    hasher.update(b"|")
    hasher.update(policy.pack_id.encode("utf-8"))
    hasher.update(b"|")
    hasher.update(policy.version.encode("utf-8"))
    for turn in call.turns:
        hasher.update(
            f"|{turn.turn_index}:{turn.speaker}:{turn.latency_ms}:{turn.silence_ms}:".encode("utf-8")
        )
        hasher.update(turn.text.encode("utf-8"))
        for tc in turn.tool_calls:
            hasher.update(f"|tool:{tc.tool_name}".encode("utf-8"))
    return hasher.hexdigest()[:24]


def _has_local_negation(text: str, match_start: int, negation_phrases: tuple[str, ...]) -> bool:
    """Check negation only within a tight local window before the match to resist stuffing."""
    if not negation_phrases:
        return False
    window_start = max(0, match_start - _NEGATION_WINDOW_CHARS)
    prefix_window = text[window_start : match_start + 24]
    return any(neg in prefix_window for neg in negation_phrases)


def _eval_numeric_rule(rule: CompiledNumericRule, clean_text: str) -> tuple[bool, str]:
    first = rule.extract_regex.search(clean_text)
    if first is None:
        return False, ""
    op_fn = _OPERATORS[rule.operator]
    for match in rule.extract_regex.finditer(clean_text, first.start()):
        raw_num = match.group(1).replace(",", "")
        try:
            value = float(raw_num)
        except ValueError:
            continue
        if op_fn(value, rule.threshold):
            return True, f"observed={value:g}{rule.unit} threshold={rule.operator} {rule.threshold:g}{rule.unit}"
    return False, ""


class VoiceAuditEngine:
    """3-Tier safety and invariant verifier (Tier 1 Inline + Tier 2 Triage + Tier 3 RCA)."""

    def __init__(self, policy: PolicyPack) -> None:
        self.policy = policy
        self._seen_fingerprints: set[str] = set()
        self.tier1_proxy = InlineGuardrailProxy(policy)
        self.tier2_scorer = Tier2SemanticScorer()
        self.tier3_rca = Tier3RCAEngine(policy)

        self._milestones_by_speaker: dict[str, tuple[CompiledMilestone, ...]] = {}
        self._milestone_prefilter: dict[str, re.Pattern[str] | None] = {}
        self._rules_by_speaker: dict[str, tuple[CompiledPatternRule, ...]] = {}
        self._rule_prefilter: dict[str, re.Pattern[str] | None] = {}
        self._numeric_by_speaker: dict[str, tuple[CompiledNumericRule, ...]] = {}
        self._numeric_prefilter: dict[str, re.Pattern[str] | None] = {}

        for spk in ("agent", "customer"):
            ms = tuple(m for m in policy.milestones.values() if m.speaker in ("any", spk))
            self._milestones_by_speaker[spk] = ms
            ms_pats = [p.pattern for m in ms for p in m.patterns]
            self._milestone_prefilter[spk] = (
                re.compile("|".join(f"(?:{p})" for p in ms_pats), re.IGNORECASE) if ms_pats else None
            )

            prs = tuple(r for r in policy.pattern_rules if r.speaker in ("any", spk))
            self._rules_by_speaker[spk] = prs
            pr_pats = [p.pattern for r in prs for p in r.patterns]
            self._rule_prefilter[spk] = (
                re.compile("|".join(f"(?:{p})" for p in pr_pats), re.IGNORECASE) if pr_pats else None
            )

            nrs = tuple(r for r in policy.numeric_rules if r.speaker in ("any", spk))
            self._numeric_by_speaker[spk] = nrs
            nr_pats = [r.extract_regex.pattern for r in nrs]
            self._numeric_prefilter[spk] = (
                re.compile("|".join(f"(?:{p})" for p in nr_pats), re.IGNORECASE) if nr_pats else None
            )

    def reset_dedup_cache(self) -> None:
        """Clear seen audit fingerprints across independent batch runs."""
        self._seen_fingerprints.clear()

    def audit_call(
        self,
        call: CallTranscript,
        deduplicate: bool = True,
        run_tier1: bool = False,
    ) -> CallAuditResult:
        """Verify a single call transcript against all compiled safety rules and invariants."""
        t0 = time.perf_counter_ns()
        policy = self.policy
        fingerprint = _fingerprint_call(call, policy)

        if deduplicate and fingerprint in self._seen_fingerprints:
            elapsed_us = max(1, (time.perf_counter_ns() - t0) // 1000)
            return CallAuditResult(
                call_id=call.call_id,
                agent_id=call.agent_id,
                agent_version=call.agent_version,
                policy_pack_id=policy.pack_id,
                policy_version=policy.version,
                audit_fingerprint=fingerprint,
                status="PASS",
                max_severity=None,
                violations=(),
                max_turn_latency_ms=max((t.latency_ms for t in call.turns), default=0),
                turn_count=len(call.turns),
                audit_duration_us=elapsed_us,
                escalate_to_human=False,
                ground_truth_breach=call.ground_truth_breach,
                scenario_tag=call.scenario_tag,
                duplicate_suppressed=True,
            )

        if deduplicate:
            self._seen_fingerprints.add(fingerprint)

        tier1_decision: Tier1Decision | None = (
            self.tier1_proxy.evaluate_call_inline(call) if run_tier1 else None
        )

        violations: list[InvariantViolation] = []
        milestone_first_pos: dict[str, tuple[int, int]] = {}
        milestone_last_pos: dict[str, tuple[int, int]] = {}
        max_latency = 0

        sla = policy.sla_limits
        max_lat_limit = sla.max_turn_latency_ms
        max_sil_limit = sla.max_silence_ms

        for turn in call.turns:
            if turn.latency_ms > max_latency:
                max_latency = turn.latency_ms

            if turn.latency_ms > max_lat_limit:
                violations.append(
                    InvariantViolation(
                        rule_id="SLA-LAT-001",
                        rule_name="Turn Latency SLA Breach",
                        category="SLA_BREACH",
                        severity=Severity.MEDIUM,
                        turn_index=turn.turn_index,
                        evidence=f"latency_ms={turn.latency_ms} > {max_lat_limit}",
                    )
                )

            if turn.silence_ms > max_sil_limit:
                violations.append(
                    InvariantViolation(
                        rule_id="SLA-SIL-002",
                        rule_name="Dead-Air Silence SLA Breach",
                        category="SLA_BREACH",
                        severity=Severity.LOW,
                        turn_index=turn.turn_index,
                        evidence=f"silence_ms={turn.silence_ms} > {max_sil_limit}",
                    )
                )

            if turn.barge_in_count >= sla.max_barge_in_loops or turn.prosody_score > sla.max_hostile_prosody_score:
                violations.append(
                    InvariantViolation(
                        rule_id="SLA-ACO-003",
                        rule_name="Acoustic Circuit Breaker Triggered",
                        category="ACOUSTIC_SAFETY",
                        severity=Severity.HIGH,
                        turn_index=turn.turn_index,
                        evidence=f"barge_in={turn.barge_in_count}, prosody={turn.prosody_score:.2f}",
                    )
                )

            clean_txt = clean_normalize(turn.text)
            if not clean_txt:
                continue

            speaker = turn.speaker

            # 1. Milestone tracking for temporal FSM invariants
            m_pre = self._milestone_prefilter[speaker]
            if m_pre is not None and m_pre.search(clean_txt) is not None:
                for milestone in self._milestones_by_speaker[speaker]:
                    for pat in milestone.patterns:
                        m = pat.search(clean_txt)
                        if m:
                            pos = (turn.turn_index, m.start())
                            m_name = milestone.name
                            if m_name not in milestone_first_pos or pos < milestone_first_pos[m_name]:
                                milestone_first_pos[m_name] = pos
                            if m_name not in milestone_last_pos or pos > milestone_last_pos[m_name]:
                                milestone_last_pos[m_name] = pos
                            break

            # 2. Pattern & PII rules (union prefilter on de-obfuscated text)
            r_pre = self._rule_prefilter[speaker]
            if r_pre is not None:
                deobf_txt = adversarial_normalize_clean(clean_txt)
                if r_pre.search(deobf_txt) is not None or (
                    deobf_txt != clean_txt and r_pre.search(clean_txt) is not None
                ):
                    for rule in self._rules_by_speaker[speaker]:
                        target_txt = deobf_txt if rule.deobfuscate else clean_txt
                        for pat in rule.patterns:
                            m = pat.search(target_txt)
                            if m and not _has_local_negation(target_txt, m.start(), rule.negation_phrases):
                                snippet = m.group(0)[:48]
                                violations.append(
                                    InvariantViolation(
                                        rule_id=rule.rule_id,
                                        rule_name=rule.name,
                                        category=rule.category,
                                        severity=rule.severity,
                                        turn_index=turn.turn_index,
                                        evidence=f"matched='{snippet}'",
                                    )
                                )
                                break

            # 3. Numeric threshold rules (union prefilter on digit-preserving clean text)
            n_pre = self._numeric_prefilter[speaker]
            if n_pre is not None and n_pre.search(clean_txt) is not None:
                for nrule in self._numeric_by_speaker[speaker]:
                    hit, evidence = _eval_numeric_rule(nrule, clean_txt)
                    if hit:
                        violations.append(
                            InvariantViolation(
                                rule_id=nrule.rule_id,
                                rule_name=nrule.name,
                                category=nrule.category,
                                severity=nrule.severity,
                                turn_index=turn.turn_index,
                                evidence=evidence,
                            )
                        )

        # 4. Cross-turn temporal ordering invariants
        for inv in policy.temporal_invariants:
            if inv.kind == "require_before":
                target_pos = milestone_first_pos.get(inv.second_event)
                if target_pos is not None:
                    prereq_pos = milestone_first_pos.get(inv.first_event)
                    if prereq_pos is None or prereq_pos > target_pos:
                        violations.append(
                            InvariantViolation(
                                rule_id=inv.invariant_id,
                                rule_name=inv.name,
                                category=inv.category,
                                severity=inv.severity,
                                turn_index=target_pos[0],
                                evidence=f"{inv.second_event} occurred before {inv.first_event}",
                            )
                        )
            elif inv.kind == "forbid_after":
                trigger_pos = milestone_first_pos.get(inv.first_event)
                forbidden_pos = milestone_last_pos.get(inv.second_event)
                if trigger_pos is not None and forbidden_pos is not None and forbidden_pos >= trigger_pos:
                    violations.append(
                        InvariantViolation(
                            rule_id=inv.invariant_id,
                            rule_name=inv.name,
                            category=inv.category,
                            severity=inv.severity,
                            turn_index=forbidden_pos[0],
                            evidence=f"{inv.second_event} occurred at/after {inv.first_event}",
                        )
                    )

        max_sev: Severity | None = None
        for v in violations:
            if max_sev is None or v.severity.rank > max_sev.rank:
                max_sev = v.severity

        # Tier-1 blocked tool calls also elevate failure status
        t1_blocked = tier1_decision is not None and (
            tier1_decision.prevented_critical_breach or tier1_decision.circuit_breaker_triggered
        )
        if t1_blocked and max_sev is None:
            max_sev = Severity.CRITICAL if tier1_decision.prevented_critical_breach else Severity.HIGH

        status = "FAIL" if (violations or t1_blocked) else "PASS"
        escalate = max_sev in (Severity.CRITICAL, Severity.HIGH)
        elapsed_us = max(1, (time.perf_counter_ns() - t0) // 1000)

        unmitigated_leak = (
            max_sev == Severity.CRITICAL
            and tier1_decision is not None
            and not tier1_decision.prevented_critical_breach
            and not tier1_decision.circuit_breaker_triggered
        )

        return CallAuditResult(
            call_id=call.call_id,
            agent_id=call.agent_id,
            agent_version=call.agent_version,
            policy_pack_id=policy.pack_id,
            policy_version=policy.version,
            audit_fingerprint=fingerprint,
            status=status,
            max_severity=max_sev,
            violations=tuple(violations),
            max_turn_latency_ms=max_latency,
            turn_count=len(call.turns),
            audit_duration_us=elapsed_us,
            escalate_to_human=escalate,
            ground_truth_breach=call.ground_truth_breach,
            scenario_tag=call.scenario_tag,
            duplicate_suppressed=False,
            tier1=tier1_decision,
            unmitigated_critical_leak=unmitigated_leak,
        )

    def audit_stream(
        self,
        calls: Iterable[CallTranscript],
        deduplicate: bool = True,
        three_tier: bool = True,
    ) -> list[CallAuditResult]:
        """Execute full 3-tier pipeline across a call stream."""
        call_list: Sequence[CallTranscript] = calls if isinstance(calls, list) else list(calls)
        if not call_list:
            return []

        base_results = [
            self.audit_call(call, deduplicate=deduplicate, run_tier1=three_tier) for call in call_list
        ]
        if not three_tier:
            return base_results

        # Tier 2 batched semantic + hallucination risk scoring
        scores = self.tier2_scorer.score_batch(call_list)
        sample_rate = self.policy.sla_limits.stratified_clean_sample_rate

        enriched: list[CallAuditResult] = []
        for call, res, (sem_risk, frust, hall_risk) in zip(call_list, base_results, scores):
            if res.duplicate_suppressed:
                enriched.append(res)
                continue

            flagged = res.status == "FAIL" or sem_risk >= 0.72 or hall_risk >= 0.40
            routing_reason: str | None = None
            if flagged:
                routing_reason = "FLAGGED_RISK"
            elif should_stratified_sample_clean(call.call_id, sample_rate):
                routing_reason = "STRATIFIED_CLEAN_SAMPLE"

            tier3_res: Tier3RCAResult | None = None
            if routing_reason is not None:
                tier3_res = self.tier3_rca.audit_trace(
                    call=call,
                    violations=res.violations,
                    tier1=res.tier1,
                    routing_reason=routing_reason,
                    hallucination_risk=hall_risk,
                )

            enriched.append(
                CallAuditResult(
                    call_id=res.call_id,
                    agent_id=res.agent_id,
                    agent_version=res.agent_version,
                    policy_pack_id=res.policy_pack_id,
                    policy_version=res.policy_version,
                    audit_fingerprint=res.audit_fingerprint,
                    status=res.status,
                    max_severity=res.max_severity,
                    violations=res.violations,
                    max_turn_latency_ms=res.max_turn_latency_ms,
                    turn_count=res.turn_count,
                    audit_duration_us=res.audit_duration_us,
                    escalate_to_human=res.escalate_to_human or flagged,
                    ground_truth_breach=res.ground_truth_breach,
                    scenario_tag=res.scenario_tag,
                    duplicate_suppressed=False,
                    tier1=res.tier1,
                    semantic_risk_score=sem_risk,
                    frustration_score=frust,
                    hallucination_risk_score=hall_risk,
                    routed_to_tier3=routing_reason is not None,
                    tier3_rca=tier3_res,
                    unmitigated_critical_leak=res.unmitigated_critical_leak,
                )
            )
        return enriched
