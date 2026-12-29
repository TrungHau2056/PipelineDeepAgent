"""The coverage stage's verdict, delivered as a tool call so the router never parses prose."""

from typing import Literal

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

RECORDED = "COVERAGE RECORDED"


@tool
def submit_coverage(
    status: Literal["measured", "build_failed", "toolchain_missing", "unmeasurable"],
    line_coverage_pct: float = -1.0,
    tests_passing: bool = False,
    uncovered_lines: str = "",
    gaps: str = "",
    unreachable: str = "",
    notes: str = "",
) -> str:
    """Submit the coverage result. Call it once, last; the pipeline acts on these fields.

    status: "measured" when a tool reported a coverage number; "build_failed" when
      the tests do not compile or run; "toolchain_missing" when a required program
      is not installed; "unmeasurable" for any other reason there is no number.
    line_coverage_pct: 0-100, for the scope the request asks for. Only with "measured".
    tests_passing: whether every test in the generated files passes.
    uncovered_lines: line ranges still missed, e.g. "src/a.cpp:12-15,40".
    gaps: for each missed range, its function and the guard that keeps tests out (no inputs).
    unreachable: ranges no test can reach, and why (solver proof, main(), I/O).
    notes: error text, or anything else the next stage needs.
    """
    if status == "measured":
        if not 0 <= line_coverage_pct <= 100:
            return "ERROR: status `measured` needs line_coverage_pct between 0 and 100. Not recorded."
        if line_coverage_pct < 100 and not gaps.strip() and not unreachable.strip():
            return (
                "ERROR: lines are uncovered, so fill `gaps` (what guards them) or "
                "`unreachable` (why no test can reach them). Not recorded."
            )
    elif not notes.strip():
        return f"ERROR: status `{status}` needs the error text in `notes`. Not recorded."
    return f"{RECORDED}. Your stage is finished; reply with one short closing sentence."


def read_coverage(messages: list) -> dict | None:
    """The arguments of the last accepted submit_coverage call, or None."""
    accepted = {
        m.tool_call_id for m in messages
        if isinstance(m, ToolMessage) and str(m.content).startswith(RECORDED)
    }
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue
        for call in reversed(message.tool_calls):
            if call["name"] == "submit_coverage" and call["id"] in accepted:
                # Validate through the schema, so "80" becomes 80.0 and omitted
                # fields get their defaults.
                return submit_coverage.args_schema(**call["args"]).model_dump()
    return None
