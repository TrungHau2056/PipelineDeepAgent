"""The fixed pipeline.

    analyze -> solve -> generate -> fix -> audit --(stop?)--> END
                           ^                  |
                           +---- next round --+

There is no orchestrator model: the order of stages and the decision to loop are
plain Python. Each stage is a fresh agent with the prompt, tools, middleware and
permissions the matching subagent has in deep-agents-unittest, so the two systems
differ in who controls the flow. Stages share only the reports kept in the state.
"""

import operator
import os
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend
from deepagents.profiles import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    register_harness_profile,
)
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from src import prompts
from src.config import (
    DEFAULT_COVERAGE_TARGET,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_PATIENCE,
    SKILLS_DIR,
)
from src.guards import (
    MalformedToolCallMiddleware,
    RepeatedCallMiddleware,
    RequireToolCallMiddleware,
    RoleGuardMiddleware,
)
from src.model import build_model
from src.project_boundary import ProjectBoundaryMiddleware
from src.tools import (
    make_analysis_tools,
    make_build_tools,
    make_coverage_tools,
    make_symbolic_tools,
)
from src.tools.audit import read_audit, submit_audit

# deepagents adds an unrestricted `general-purpose` subagent to every agent,
# which would let a stage route around its role guard. Process-wide, additive.
register_harness_profile(
    "openai",
    HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)),
)

STAGES = ("analyze", "solve", "generate", "fix", "audit")


class PipelineState(TypedDict, total=False):
    # Input
    task: str            # the full request, passed verbatim to every stage
    output_path: str     # the one test file to produce, relative to the project; "" if free
    # Latest report of each stage
    analysis: str
    solution: str
    generation: str
    fix_report: str
    audit: dict
    # Control
    round: int           # generation rounds started
    history: Annotated[list[dict], operator.add]  # one accepted audit per round
    records: Annotated[list[dict], operator.add]  # one entry per stage run: cost and calls
    stop_reason: str     # set when the pipeline must end


def _score(audit: dict) -> tuple:
    """Orders audits: no measurement < measured with failing tests < all passing."""
    if audit["status"] != "measured":
        return (-1, 0.0)
    return (int(audit["tests_passing"]), audit["line_coverage_pct"])


def decide_stop(
    history: list[dict], *, coverage_target: float, max_rounds: int, patience: int
) -> str:
    """Why the loop must end after the latest audit, or "" to run another round."""
    last = history[-1]
    if last["status"] in ("toolchain_missing", "unmeasurable"):
        return last["status"]
    if last["status"] == "measured" and last["tests_passing"]:
        if last["line_coverage_pct"] >= coverage_target:
            return "target_met"
        if not last["gaps"].strip():
            return "no_reachable_gaps"
    if len(history) >= max_rounds:
        return "max_rounds"
    scores = [_score(a) for a in history]
    # The first round is the baseline; count the rounds since the best one.
    if len(history) - 1 - scores.index(max(scores)) >= patience:
        return "no_improvement"
    return ""


# --------------------------------------------------------------------------- #
# What each stage is told. The deep agent's orchestrator wrote these by hand on
# every run; here they are templates over the state.
# --------------------------------------------------------------------------- #

def _stage_input(state: PipelineState, stage: str, instruction: str, *sections) -> str:
    parts = [
        f"You are the `{stage}` stage of a fixed pipeline: analyze -> solve -> generate "
        "-> fix -> audit. Do only your own stage's work; your final message is all that "
        "later stages see of it.",
        f"## Overall request (shared by all stages)\n{state['task']}",
        *(f"## {title}\n{body}" for title, body in sections if body),
        f"## Your stage\n{instruction}",
    ]
    return "\n\n".join(parts)


def _format_audit(audit: dict) -> str:
    lines = [f"status: {audit['status']}"]
    if audit["status"] == "measured":
        lines += [
            f"line coverage: {audit['line_coverage_pct']}%",
            f"all tests passing: {audit['tests_passing']}",
        ]
    lines += [
        f"{label}: {audit[key]}"
        for key, label in (("uncovered_lines", "uncovered lines"), ("gaps", "gaps to cover next"),
                           ("unreachable", "unreachable, do not test"), ("notes", "notes"))
        if audit[key]
    ]
    return "\n".join(lines)


def analyze_input(state: PipelineState) -> str:
    return _stage_input(
        state, "analyze",
        "Inventory the units the request asks to test. For each: file, exact signature, "
        "enclosing namespace, access level, line range, branches, the headers and types a "
        "test needs, how an object of the class is constructed, and existing tests that "
        "show the project's conventions. State only what you read in the source.",
    )


def solve_input(state: PipelineState) -> str:
    return _stage_input(
        state, "solve",
        "Solve the branch inputs of the functions under test, every branch in this one "
        "pass. If a function has no branches, say so and stop.",
        ("Report of the analyze stage", state["analysis"]),
    )


def generate_input(state: PipelineState) -> str:
    where = f" at `{state['output_path']}`" if state.get("output_path") else ""
    knowledge = (
        ("Report of the analyze stage", state["analysis"]),
        ("Report of the solve stage", state["solution"]),
    )
    if not state.get("audit"):
        return _stage_input(
            state, "generate", f"Write the tests{where}, following the request.", *knowledge
        )
    return _stage_input(
        state, "generate",
        f"This is round {state['round'] + 1}. The tests{where} already exist: read them, then "
        "EXTEND them to close the gaps the audit lists (or repair what it says is broken). "
        "Keep the cases that work and do not rewrite the file from scratch. Do not test "
        "anything reported unreachable. If no gap can be closed, change nothing and say why.",
        *knowledge,
        ("Latest report of the fix stage", state["fix_report"]),
        ("Latest audit", _format_audit(state["audit"])),
    )


def fix_input(state: PipelineState) -> str:
    where = f" at `{state['output_path']}`" if state.get("output_path") else ""
    return _stage_input(
        state, "fix",
        f"Build and run the generated tests{where} and repair the test files until they "
        "pass. In the report give the exact commands that built and ran them: the audit "
        "stage reuses them.",
        ("Report of the generate stage", state["generation"]),
    )


def audit_input(state: PipelineState, coverage_target: float) -> str:
    return _stage_input(
        state, "audit",
        f"Measure line coverage of what the request asks to test (target: {coverage_target}%) "
        "with the current tests, on a fresh build, then call `submit_audit`.",
        ("Report of the solve stage", state["solution"]),
        ("Report of the fix stage", state["fix_report"]),
    )


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #

def _wrote_a_file(messages: list) -> bool:
    return any(
        c["name"] in ("write_file", "edit_file")
        for m in messages if isinstance(m, AIMessage) for c in m.tool_calls
    )


def _final_text(messages: list) -> str:
    """The stage's report: its last non-empty message, as the `task` tool returns it."""
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.text.strip():
            return message.text.strip()
    return "(the stage ended without a report)"


def create_pipeline(
    project_root: str | Path,
    *,
    coverage_target: float = DEFAULT_COVERAGE_TARGET,
    model: BaseChatModel | None = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    patience: int = DEFAULT_PATIENCE,
):
    """Compile the pipeline for the project at `project_root`.

    Run it with {"task": <request>, "output_path": <test file or "">}. The
    `recursion_limit` of the run's config is the step budget of EACH stage run.
    """
    project_root = Path(project_root).resolve()
    if not project_root.is_dir():
        raise FileNotFoundError(f"project root not found: {project_root}")
    if max_rounds < 1 or patience < 1:
        raise ValueError("max_rounds and patience must be at least 1")
    model = model or build_model()

    analysis_tools = make_analysis_tools(project_root)
    build_tools = make_build_tools(project_root)
    symbolic_tools = make_symbolic_tools(project_root)
    coverage_tools = make_coverage_tools(project_root)
    # The backend's shell starts with an empty environment by default, and without
    # PATH g++ cannot find cc1plus. Pass PATH only: inherit_env=True would also
    # expose LLM_API_KEY and the Langfuse keys to commands the model writes.
    backend = LocalShellBackend(
        root_dir=project_root, virtual_mode=False,
        env={"PATH": os.environ.get("PATH", os.defpath)},
    )
    fmt = {"project_root": project_root, "coverage_target": coverage_target}

    def make_agent(name: str, prompt: str, tools: list, blocked: set[str], *extra):
        # No `skills=`: subagents of the original system do not get the skill
        # index either, only read access to the files their prompts mention.
        return create_deep_agent(
            model=model,
            tools=tools,
            system_prompt=prompt.format(**fmt),
            subagents=[],
            backend=backend,
            name=name,
            middleware=[
                ProjectBoundaryMiddleware(
                    project_root, readable=(SKILLS_DIR,) if SKILLS_DIR.is_dir() else ()
                ),
                # `task` as well: there is nobody to delegate to.
                RoleGuardMiddleware(frozenset(blocked | {"task"}), role=f"{name} stage"),
                *extra,
                MalformedToolCallMiddleware(),
                RepeatedCallMiddleware(),
            ],
        )

    read_only = {"write_file", "edit_file", "execute"}
    agents = {
        "analyze": make_agent("analyze", prompts.ANALYZER_PROMPT, analysis_tools, read_only),
        "solve": make_agent(
            "solve", prompts.SOLVER_PROMPT, analysis_tools + symbolic_tools, read_only
        ),
        "generate": make_agent(
            "generate", prompts.GENERATOR_PROMPT, analysis_tools + symbolic_tools, {"execute"},
            RequireToolCallMiddleware(
                _wrote_a_file,
                "You ended your turn without writing anything. Write the tests now with "
                "write_file or edit_file. Only if the tests already exist and no remaining "
                "gap can be covered, repeat your explanation instead.",
            ),
        ),
        "fix": make_agent("fix", prompts.FIXER_PROMPT, analysis_tools + build_tools, set()),
        "audit": make_agent(
            "audit", prompts.AUDITOR_PROMPT,
            analysis_tools + build_tools + coverage_tools + symbolic_tools + [submit_audit], set(),
            RequireToolCallMiddleware(
                lambda messages: read_audit(messages) is not None,
                "No audit has been recorded. Call `submit_audit` now with what you measured, "
                "or with the status that explains why there is no number.",
            ),
        ),
    }

    def run_stage(stage: str, text: str, round_: int, config: RunnableConfig):
        """Run one agent. Returns (messages, state update with its cost record)."""
        usage = UsageMetadataCallbackHandler()
        started = time.monotonic()
        error = ""
        messages: list = []
        try:
            # The parent's config carries the callbacks (tokens, tracing) and
            # the step budget.
            result = agents[stage].invoke(
                {"messages": [{"role": "user", "content": text}]},
                merge_configs(config, {"callbacks": [usage], "run_name": f"stage-{stage}"}),
            )
            messages = result["messages"]
        except GraphRecursionError:
            error = f"stage_budget_exhausted:{stage}"
        calls: dict[str, int] = {}
        for message in messages:
            for call in getattr(message, "tool_calls", None) or []:
                calls[call["name"]] = calls.get(call["name"], 0) + 1
        totals = list(usage.usage_metadata.values())
        record: dict[str, Any] = {
            "stage": stage,
            "round": round_,
            "duration_s": round(time.monotonic() - started, 2),
            "input_tokens": sum(u["input_tokens"] for u in totals),
            "output_tokens": sum(u["output_tokens"] for u in totals),
            "total_tokens": sum(u["total_tokens"] for u in totals),
            "tool_calls": calls,
        }
        update: dict[str, Any] = {"records": [record]}
        if error:
            update["stop_reason"] = error
        return messages, update

    def analyze(state: PipelineState, config: RunnableConfig):
        messages, update = run_stage("analyze", analyze_input(state), 0, config)
        return {**update, "analysis": _final_text(messages)}

    def solve(state: PipelineState, config: RunnableConfig):
        messages, update = run_stage("solve", solve_input(state), 0, config)
        return {**update, "solution": _final_text(messages)}

    def generate(state: PipelineState, config: RunnableConfig):
        first = not state.get("audit")
        round_ = state.get("round", 0) + 1
        messages, update = run_stage("generate", generate_input(state), round_, config)
        update |= {"round": round_, "generation": _final_text(messages)}
        if update.get("stop_reason"):
            return update
        output = state.get("output_path")
        if output:
            path = project_root / output
            missing = not path.is_file() or path.stat().st_size == 0
        else:
            missing = first and not _wrote_a_file(messages)
        if missing:
            update["stop_reason"] = "no_test_file"
        elif not first and not _wrote_a_file(messages):
            update["stop_reason"] = "generator_made_no_change"
        return update

    def fix(state: PipelineState, config: RunnableConfig):
        messages, update = run_stage("fix", fix_input(state), state["round"], config)
        return {**update, "fix_report": _final_text(messages)}

    def audit(state: PipelineState, config: RunnableConfig):
        messages, update = run_stage(
            "audit", audit_input(state, coverage_target), state["round"], config
        )
        if update.get("stop_reason"):
            return update
        verdict = read_audit(messages)
        if verdict is None:
            return {**update, "stop_reason": "audit_not_submitted"}
        verdict["round"] = state["round"]
        reason = decide_stop(
            state.get("history", []) + [verdict],
            coverage_target=coverage_target, max_rounds=max_rounds, patience=patience,
        )
        return {**update, "audit": verdict, "history": [verdict], "stop_reason": reason}

    graph = StateGraph(PipelineState)
    for name, node in zip(STAGES, (analyze, solve, generate, fix, audit), strict=True):
        graph.add_node(name, node)
    graph.add_edge(START, "analyze")
    # After the audit the loop goes back to `generate`, never to analyze or solve.
    for name, target in zip(STAGES, (*STAGES[1:], "generate"), strict=True):
        graph.add_conditional_edges(
            name,
            lambda state, target=target: END if state.get("stop_reason") else target,
            [target, END],
        )
    return graph.compile(name="unit-test-pipeline")
