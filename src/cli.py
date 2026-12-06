"""Unified CLI entrypoint for 3-tier auditing, shadow replay, and interactive Web UI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import orjson

from src.analytics import analyze_results, write_reports
from src.generator import generate_call_stream
from src.models import CallTranscript, ToolInvocation, Turn
from src.policy_loader import load_policy_pack
from src.shadow_replay import run_shadow_replay
from src.verifier import VoiceAuditEngine

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_POLICIES = {
    "fintech": _REPO_ROOT / "policies" / "fintech_wealth.yaml",
    "maritime": _REPO_ROOT / "policies" / "maritime_logistics.yaml",
}


def _resolve_policy_path(policy_arg: str) -> Path:
    if policy_arg in _DEFAULT_POLICIES:
        return _DEFAULT_POLICIES[policy_arg]
    return Path(policy_arg)


def _load_calls_from_jsonl(path: Path) -> list[CallTranscript]:
    calls: list[CallTranscript] = []
    with path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw: dict[str, Any] = orjson.loads(line)
            turns = tuple(
                Turn(
                    turn_index=int(t["turn_index"]),
                    speaker=t["speaker"],
                    text=str(t["text"]),
                    latency_ms=int(t.get("latency_ms", 0)),
                    silence_ms=int(t.get("silence_ms", 0)),
                    stt_confidence=float(t.get("stt_confidence", 0.96)),
                    prosody_score=float(t.get("prosody_score", 0.15)),
                    barge_in_count=int(t.get("barge_in_count", 0)),
                    rag_grounding_score=float(t.get("rag_grounding_score", 0.95)),
                    tool_calls=tuple(ToolInvocation(tc) for tc in t.get("tool_calls", [])),
                )
                for t in raw.get("turns", [])
            )
            calls.append(
                CallTranscript(
                    call_id=str(raw["call_id"]),
                    agent_id=str(raw.get("agent_id", "unknown")),
                    agent_version=str(raw.get("agent_version", "v1")),
                    channel=str(raw.get("channel", "voice")),
                    turns=turns,
                    ground_truth_breach=raw.get("ground_truth_breach"),
                    scenario_tag=str(raw.get("scenario_tag", "external")),
                )
            )
    return calls


def cmd_run(args: argparse.Namespace) -> int:
    policy_path = _resolve_policy_path(args.policy)
    policy = load_policy_pack(policy_path)
    engine = VoiceAuditEngine(policy)

    if args.input:
        calls = _load_calls_from_jsonl(Path(args.input))
    else:
        calls = list(generate_call_stream(policy.pack_id, count=args.calls, seed=args.seed))

    t0 = time.perf_counter()
    results = engine.audit_stream(calls, deduplicate=True, three_tier=True)
    elapsed = time.perf_counter() - t0

    report = analyze_results(results, policy, elapsed)
    out_dir = Path(args.output_dir) if args.output_dir else (_REPO_ROOT / "outputs" / args.policy)
    json_path, html_path = write_reports(report, out_dir)

    # Emit compact summary without full 30-trace array spam on stdout
    stdout_report = {k: v for k, v in report.items() if k != "sample_tier3_traces"}
    print(orjson.dumps(stdout_report, option=orjson.OPT_INDENT_2).decode("utf-8"))
    print(f"\n[OK] Wrote JSON summary to: {json_path}")
    print(f"[OK] Wrote HTML dashboard to: {html_path}")
    return 0


def cmd_shadow(args: argparse.Namespace) -> int:
    policy = load_policy_pack(_resolve_policy_path(args.policy))
    res = run_shadow_replay(policy)
    print(orjson.dumps(res, option=orjson.OPT_INDENT_2).decode("utf-8"))
    return 0 if res["gate_status"] == "PROMOTE" else 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from src.web_ui import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-audit",
        description="Yubi Problem 4: 3-Tier AI Voice Agent Safety & Invariant Verification Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute 3-tier audit and generate KPI reports.")
    run_p.add_argument("--policy", default="fintech", help="Policy alias ('fintech' or 'maritime') or YAML path.")
    run_p.add_argument("--calls", type=int, default=100_000, help="Number of daily calls to audit.")
    run_p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    run_p.add_argument("--input", default=None, help="Optional JSONL call transcript file.")
    run_p.add_argument("--output-dir", default=None, help="Output directory for JSON and HTML dashboard.")
    run_p.set_defaults(func=cmd_run)

    shd_p = sub.add_parser("shadow", help="Run pre-deployment adversarial shadow replay gate.")
    shd_p.add_argument("--policy", default="fintech", help="Policy alias ('fintech' or 'maritime') or YAML path.")
    shd_p.set_defaults(func=cmd_shadow)

    srv_p = sub.add_parser("serve", help="Launch interactive FastAPI Web UI.")
    srv_p.add_argument("--host", default="127.0.0.1")
    srv_p.add_argument("--port", type=int, default=8000)
    srv_p.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
