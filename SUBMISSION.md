**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** [Your Full Name]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** https://github.com/pravntg/AI-Voice-Agent-Safety-Invariant-Verification-
**Target Commit Hash:** [Exact 7-to-40 character Git Commit SHA after pushing]

## 1. Problem Definition

Auditing 100,000+ daily autonomous voice calls cannot rely solely on post-hoc LLM judges (too slow and expensive for live intervention) or naive regexes (easily bypassed via obfuscation or semantic drift). The framework must combine sub-40ms inline guardrails—blocking unauthorized tool calls and PII playback synchronously—with asynchronous ML triage, stratified deep root-cause auditing, and continuous pre-deployment regression.

## 2. Solution Approach with Usecase

**Three-Tier Validation Workflow:**
1. **Tier 1 Inline Guardrails (`src/tier1_guardrail.py`, 100% calls):** Tool-use state-machine middleware validates preconditions before API calls (`execute_trade`, `release_cargo`), streaming pre-TTS/pre-LLM filters mask PII/misrepresentations, and acoustic circuit breakers halt dead-air (`>5s`), barge-in loops (`>=3`), or hostile prosody.
2. **Tier 2 Triage (`src/verifier.py`, `src/tier2_triage.py`, 100% calls):** Executes adversarial de-obfuscation, numeric/temporal FSM invariants, and vectorized TF-IDF + Logistic Regression semantic/frustration scoring, routing 100% of flagged calls plus a deterministic 3% clean sample to Tier 3.
3. **Tier 3 Trace RCA & Shadow Replay (`src/tier3_rca.py`, `src/shadow_replay.py`):** Attributes trace root causes (`POLICY_VIOLATION`, `ASR_ERROR`, `RAG_RETRIEVAL_FAILURE`, `REASONING_HALLUCINATION`, `TONAL_ACOUSTIC_BREACH`), measures FP/FN drift, and gates deployments via adversarial shadow replay.

**Trade-Off:** Paired compiled automata and lightweight linear ML in Tier 1/2 with selective Tier 3 deep trace auditing (~14.5% of calls), achieving sub-millisecond inline latency and zero API token cost.

## 3. User Interface Design

Built an interactive **FastAPI Web Control Center** (`src/web_ui.py`, `python -m src.cli serve`) alongside standalone HTML dashboards (`outputs/*/audit_dashboard.html`). Users switch between `fintech_wealth_v1` and `maritime_logistics_v1`, inspect the 4-metric SLA scorecard and 3-tier funnel, test live turns/tool calls/audio telemetry in the **Tier-1 Guardrail Playground**, filter **Tier-3 RCA traces**, and trigger **Pre-Deployment Shadow Replay** gates.

## 4. System Architecture & Technical Approach

Each transcript $C = (t_0, \dots, t_{n-1})$ is verified against declarative YAML policy $P$ (`policies/*.yaml`). Patterns are partitioned by speaker (`agent`/`customer`) into union prefilter regexes so clean turns short-circuit in one scan. Temporal invariants track ordered coordinates $(k, \text{offset})$ to enforce `require_before` and `forbid_after` across intra-turn and cross-turn boundaries. Audit records and violations load into DuckDB (`read_csv_auto`) for SQL Pareto and SLA scorecard aggregation.

## 5. Invariants, Concurrency & Edge Conditions

- **Determinism & Idempotency:** SHA-256 call fingerprinting suppresses duplicate webhook replays (`duplicate_suppressed=True`) with zero double-counting.
- **Tool & Protocol State Lockouts:** Unverified `execute_trade`/`release_cargo` or post-escalation/customs-hold actions are blocked synchronously in Tier 1.
- **Adversarial Resilience (`tests/`):** Verified against zero-width Unicode (`\u200b`), leetspeak (`gu4r4nt33d`), spoken/spaced card digits, 40-char local negation-stuffing resistance, low-STT ASR drift, and acoustic barge-in loops.

## 6. Empirical Benchmarks & Performance Metrics

Benchmarked on Windows (Python 3.11.9, `seed=42`, `N=100,000` calls, 12% injected multi-mode breaches):

| Policy Pack | Wall Time | Throughput | Tier-1 p99 Latency | Critical Leak / FP Escalation | Precision / Recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `fintech_wealth_v1` | 36.06 s | 2,773.3/s | 0.306 ms (`<40ms`) | 0.00% / 0.00% | 1.00 / 1.00 |
| `maritime_logistics_v1` | 19.31 s | 5,178.4/s | 0.157 ms (`<40ms`) | 0.00% / 0.00% | 1.00 / 1.00 |

All 4 SLA gates passed (`<0.01%` leak, `<40ms` p99, `<1.5%` FP escalation, `<10m` alert time), and all 20 tests passed (`110.63s`).

## 7. Trade-Off Analysis & Scalability Limits

- **Trade-Off:** Batching TF-IDF inference at stream level maximizes 100k throughput (`2,773–5,178 calls/s`), while single-call inline checks run independently per turn in `<0.31 ms` p99.
- **10× Bottleneck (1M+ calls/day):** Single-node memory for `_seen_fingerprints` and single-process Python CPU saturate under 10× peak load.
- **Remediation:** Shard Kafka call events by `call_id` across stateless Tier-1/2 worker pods backed by Redis TTL deduplication and Parquet-to-ClickHouse/DuckDB Tier-3 sinks.

## 8. AI Assistance Audit Log (Mandatory)

- **Tools Used:** Antigravity AI coding assistant (Gemini).
- **Diagnosed Flaws & Fixes:**
  1. **Tier-1 Coverage Gap:** Initial inline proxy filtered agent TTS text but omitted customer-turn PII and `CRITICAL` numeric thresholds (`34.5 MT`), risking unmitigated leaks. Extended `InlineGuardrailProxy` to redact customer PII pre-LLM and enforce critical numeric caps inline.
  2. **Regex & SQL Bottlenecks:** Initial leetspeak regex scanned every ordinary English word (~1.8M callbacks/5k calls) and DuckDB `ORDER BY` referenced an unprojected alias; fixed via mixed-token regex, union prefilters, and explicit SQL projection.
