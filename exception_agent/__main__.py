import argparse
import json
from pathlib import Path

from .config import Budget, RepairBudget
from .gate import SCORERS, make_gate
from .harness import Harness
from .llm import ANTHROPIC_MODEL, EFFORTS, AnthropicLLM, OpenAICompatLLM, StubLLM


def main() -> None:
    p = argparse.ArgumentParser(prog="exception_agent", description="Exception-agent harness prototype")
    p.add_argument("--queue", type=Path, required=True, help="directory of building JSON files")
    p.add_argument("--out", type=Path, required=True, help="run directory for meshes and logs")
    p.add_argument("--llm", choices=["stub", "openai", "anthropic"], default="stub",
                   help="anthropic = Claude through the Claude API (ANTHROPIC_API_KEY or `ant auth login`)")
    p.add_argument("--stub-script", type=Path, help="JSON: {building_id: [actions]}")
    p.add_argument("--base-url")
    p.add_argument("--model")
    p.add_argument("--api-key")
    p.add_argument("--effort", choices=EFFORTS, default="high", help="anthropic only")
    p.add_argument("--json-mode", choices=["schema", "object", "none"], default="schema")
    p.add_argument("--no-vision", action="store_true", help="do not send images to the LLM")
    p.add_argument("--extra-body", type=json.loads, default={},
                   help="JSON merged into each request, e.g. a server switch for thinking mode")
    p.add_argument("--scorer", choices=SCORERS, default="stub")
    p.add_argument("--score-min", type=float)
    p.add_argument("--loop", choices=["legacy", "repair"], default="legacy",
                   help="legacy: rebuild_full / fix_part gated every step; repair: one region per step, "
                        "local fixes, rollback, the gate hidden until the end")
    p.add_argument("--steps", type=int)
    p.add_argument("--minutes", type=float)
    a = p.parse_args()

    if a.llm == "stub":
        llm = StubLLM(json.loads(a.stub_script.read_text()) if a.stub_script else {})
    elif a.llm == "anthropic":
        llm = AnthropicLLM(a.model or ANTHROPIC_MODEL, a.api_key, a.base_url, a.json_mode, effort=a.effort,
                           vision=not a.no_vision)
    else:
        llm = OpenAICompatLLM(a.base_url or "http://localhost:8000/v1", a.model or "local", a.api_key or "none", a.json_mode,
                              vision=not a.no_vision, extra_body=a.extra_body)
    gate = make_gate(a.scorer, a.score_min)
    if a.loop == "repair":
        from .repair_loop import RepairHarness
        d = RepairBudget()
        harness = RepairHarness(llm, gate, a.out, RepairBudget(a.steps or d.max_steps, a.minutes or d.max_minutes))
    else:
        d = Budget()
        harness = Harness(llm, gate, a.out, Budget(a.steps or d.max_steps, a.minutes or d.max_minutes))
    print(json.dumps(harness.run_queue(a.queue), indent=2))


if __name__ == "__main__":
    main()
