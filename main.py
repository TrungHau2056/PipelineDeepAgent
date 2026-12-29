"""Run the fixed pipeline on a project.

    python main.py --project examples/demo_calculator --coverage 90
    python main.py --project <dir> --output tests/test_parser.cpp \
        --task "Test only Parser::next in src/parser.cpp (lines 40-95)"

Model settings come from .env (see .env.example).
"""

import argparse
import json
import sys
import time
from pathlib import Path

from src import create_pipeline, tracing
from src.config import (
    DEFAULT_COVERAGE_TARGET,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_PATIENCE,
    DEFAULT_RECURSION_LIMIT,
    LLM_MODEL,
)


def _print_calls(stage: str, update: dict) -> None:
    """One line per tool call a stage makes, so a long run can be followed."""
    for payload in update.values():
        if not isinstance(payload, dict):
            continue
        messages = payload.get("messages") or []
        for message in messages if isinstance(messages, list) else []:
            for call in getattr(message, "tool_calls", None) or []:
                print(f"  [{stage}] {call['name']}({str(call['args'])[:160]})", flush=True)


def _merge(state: dict, update: dict) -> None:
    for key, value in update.items():
        if key in ("records", "history"):
            state.setdefault(key, []).extend(value)
        else:
            state[key] = value


def run(pipeline, task: str, output_path: str, recursion_limit: int) -> dict:
    """Stream one run and return its state. An error keeps what finished before it."""
    state: dict = {"task": task, "output_path": output_path}
    try:
        for namespace, update in pipeline.stream(
            dict(state),
            stream_mode="updates",
            subgraphs=True,
            config={
                "recursion_limit": recursion_limit,
                "callbacks": tracing.langchain_callbacks(),
                "run_name": "pipeline-run",
            },
        ):
            if namespace:  # inside a stage; the namespace starts with "<stage>:<id>"
                _print_calls(namespace[0].split(":")[0], update)
                continue
            for stage, values in update.items():
                _merge(state, values)
                record = values["records"][0]
                print(f"== {stage} (round {record['round']}) done: "
                      f"{record['total_tokens']:,} tokens, {record['duration_s']}s", flush=True)
                if values.get("coverage_result"):
                    result = values["coverage_result"]
                    print(f"   {result['status']}, line coverage {result['line_coverage_pct']}%, "
                          f"tests passing: {result['tests_passing']}", flush=True)
    except Exception as exc:  # noqa: BLE001 - reported in the result, which is still saved
        state["stop_reason"] = "error"
        state["error"] = f"{type(exc).__name__}: {exc}"[:1000]
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True, help="Root of the project to test.")
    parser.add_argument("--coverage", type=float, default=DEFAULT_COVERAGE_TARGET,
                        help="Target line coverage percent.")
    parser.add_argument("--task", default="", help="What to test (default: the whole project).")
    parser.add_argument("--output", default="",
                        help="The one test file to write, relative to the project "
                             "(default: the generator chooses).")
    parser.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS,
                        help="At most this many generate-fix-coverage rounds.")
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE,
                        help="Stop after this many rounds in a row without improvement.")
    parser.add_argument("--recursion-limit", type=int, default=DEFAULT_RECURSION_LIMIT,
                        help="LangGraph step budget of each stage run (about 3 per tool call).")
    parser.add_argument("--save", default="",
                        help="Write the run (reports, results, tokens per stage) to this JSON file.")
    args = parser.parse_args()

    pipeline = create_pipeline(
        args.project, coverage_target=args.coverage,
        max_rounds=args.max_rounds, patience=args.patience,
    )
    task = args.task or (
        "Generate unit tests for this project until line coverage of the production "
        f"sources reaches {args.coverage}%."
    )
    if args.output:
        task += (f"\n\nWrite the tests to `{args.output}` and to no other file. Do not modify "
                 "production sources.")

    started = time.monotonic()
    try:
        with tracing.trace_attributes(trace_name="pipeline-run", tags=["pipeline"]):
            state = run(pipeline, task, args.output, args.recursion_limit)
    finally:
        tracing.flush()

    records = state.get("records", [])
    state["config"] = {
        "project": str(Path(args.project).resolve()), "model": LLM_MODEL,
        "coverage_target": args.coverage, "max_rounds": args.max_rounds,
        "patience": args.patience, "recursion_limit": args.recursion_limit,
    }
    state["duration_s"] = round(time.monotonic() - started, 2)
    # Stages that finished; one that died on an error is not in `records`.
    state["total_tokens"] = sum(r["total_tokens"] for r in records)

    print("=" * 72)
    print("stages     : " + " -> ".join(r["stage"] for r in records))
    print("coverage   : " + (" -> ".join(
        f"{a['line_coverage_pct']}%" if a["status"] == "measured" else a["status"]
        for a in state.get("history", [])) or "not measured"))
    print(f"stop reason: {state.get('stop_reason')}")
    print(f"cost       : {state['total_tokens']:,} tokens, {state['duration_s']}s")
    if state.get("error"):
        print(f"error      : {state['error']}", file=sys.stderr)
    if args.save:
        path = Path(args.save)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved      : {path}")
    return 1 if state.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
