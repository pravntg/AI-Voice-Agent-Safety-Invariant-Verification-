# Yubi Challenge — Problem 4: 3-Tier AI Voice Agent Safety & Invariant Verification

Production-grade **3-Tier Safety, Guardrail, and Invariant Verification Engine** for autonomous voice agents operating at **100,000+ daily calls**, complete with an interactive **FastAPI Web Control Center**, **DuckDB SQL KPI Analytics**, and **Pre-Deployment Shadow Replay**.

## 3-Tier Validation Architecture

```text
Live Stream ──▶ [Tier 1: Synchronous Inline Guardrails (< 40 ms p99)]
                   ├── Tool-Use State-Machine Interceptor (preconditions & lockouts)
                   ├── Streaming Pre-TTS / Pre-LLM Filter & PII Redactor
                   └── Acoustic Circuit Breaker (dead-air, barge-in loops, prosody)
                        │
                        ▼ (100% of completed calls)
                [Tier 2: Near-Real-Time Triage Pipeline]
                   ├── Deterministic Rules + Adversarial De-obfuscator + Temporal FSM
                   ├── Vectorized ML Semantic Risk & Frustration Scorer (TF-IDF + LR)
                   └── Stratified Router (100% Flagged + 3% Clean Sample ──▶ Tier 3)
                        │
                        ▼ (~14.5% routed calls)
                [Tier 3: Deep Trace RCA & DuckDB BI]
                   ├── Root-Cause Attribution (Policy, ASR, RAG, Hallucination, Acoustic)
                   ├── 4-Metric SLA Scorecard (<0.01% Leak, <40ms p99, <1.5% FP, <10m Alert)
                   └── FastAPI Web UI + Standalone HTML Executive Dashboards
```

## One-Command Execution Routine

Run all 20 automated tests + 100,000-call 3-tier verification (completes well under 3 minutes):

```bash
# Option A: Make
make run

# Option B: Direct Python
python -m pytest -k "not 100k" && python -m src.cli run --policy fintech --calls 100000 --seed 42

# Option C: Docker
docker build -t yubi-voice-audit:1.1.0 . && docker run --rm yubi-voice-audit:1.1.0
```

### Launch the Interactive Web User Interface

Start the FastAPI Control Center to test **Tier-1 live tool/TTS guardrails**, run **10k/100k audits**, inspect **Tier-3 traces**, and run the **Pre-Deployment Shadow Replay Gate**:

```bash
python -m src.cli serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```

### Additional CLI Commands

```bash
# Run Maritime Shipping & Logistics policy pack (100,000 calls)
python -m src.cli run --policy maritime --calls 100000 --seed 42

# Run Pre-Deployment Shadow Replay Gate
python -m src.cli shadow --policy maritime
```
