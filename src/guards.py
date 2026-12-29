"""Tool-level enforcement of a stage's role, plus loop and early-exit guards.

A prompt alone is advisory: deepagents' `FilesystemMiddleware` injects
write_file / edit_file / execute into every agent whatever `tools=` says, so a
read-only stage has those hidden from the model and refused if called anyway.
"""

from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import ToolMessage

def _name(tool) -> str | None:
    return tool.get("name") if isinstance(tool, dict) else getattr(tool, "name", None)


class RoleGuardMiddleware(AgentMiddleware):
    """Hide blocked tools from the model and refuse them if called anyway."""

    def __init__(
        self,
        blocked: frozenset[str],
        *,
        role: str,
        advice: str = "That is another stage's work; leave it and finish your own report.",
    ) -> None:
        super().__init__()
        self._blocked = blocked
        self._role = role
        self._advice = advice

    def _filter(self, request):
        return request.override(
            tools=[t for t in request.tools if _name(t) not in self._blocked]
        )

    def _refusal(self, request) -> ToolMessage | None:
        call = request.tool_call
        if call["name"] not in self._blocked:
            return None
        return ToolMessage(
            content=(
                f"ERROR: the {self._role} may not call `{call['name']}`. {self._advice}"
            ),
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )

    def wrap_model_call(self, request, handler):
        return handler(self._filter(request))

    async def awrap_model_call(self, request, handler: Callable[..., Awaitable]):
        return await handler(self._filter(request))

    def wrap_tool_call(self, request, handler):
        return self._refusal(request) or handler(request)

    async def awrap_tool_call(self, request, handler: Callable[..., Awaitable]):
        return self._refusal(request) or await handler(request)


_MALFORMED_MARK = "[malformed-tool-call]"
MALFORMED_TOOL_CALL_REMINDER = (
    f"{_MALFORMED_MARK} Your last message wrote a tool call as plain text "
    "(`<tool_call>...`), so nothing was executed. Call tools only through the "
    "function-calling interface, and continue with your stage's work."
)


class MalformedToolCallMiddleware(AgentMiddleware):
    """Send the agent back to work when its tool call came out as plain text.

    The endpoint sometimes returns a call as literal `<tool_call>` text instead
    of a structured tool call. The graph reads that as a final answer and the
    run ends having done nothing. This is a harness fault, not a result, so it
    is recovered for every configuration alike, at most `max_nudges` times.
    """

    def __init__(self, max_nudges: int = 8) -> None:
        super().__init__()
        self._max = max_nudges

    def _nudge(self, state):
        from langchain_core.messages import AIMessage, HumanMessage

        messages = state["messages"]
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage) or last.tool_calls:
            return None
        if "<tool_call>" not in str(last.content):
            return None
        nudged = sum(
            isinstance(m, HumanMessage) and _MALFORMED_MARK in str(m.content)
            for m in messages
        )
        if nudged >= self._max:
            return None
        return {"jump_to": "model", "messages": [HumanMessage(content=MALFORMED_TOOL_CALL_REMINDER)]}

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        return self._nudge(state)

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        return self._nudge(state)


_REPEAT_MARK = "[repeat-loop]"


def _signature(call) -> str:
    import json

    return f"{call.get('name')}:{json.dumps(call.get('args') or {}, sort_keys=True, default=str)}"


def _trailing_repeats(messages, current_id=None) -> int:
    """How many of the most recent tool calls are the same call, current included."""
    from langchain_core.messages import AIMessage

    calls = [c for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
    if current_id is not None:
        ids = [c.get("id") for c in calls]
        if current_id in ids:
            calls = calls[: ids.index(current_id) + 1]
    if not calls:
        return 0
    last = _signature(calls[-1])
    n = 0
    for c in reversed(calls):
        if _signature(c) != last:
            break
        n += 1
    return n


class RepeatedCallMiddleware(AgentMiddleware):
    """Break the loop where the model sends the exact same tool call again and again.

    Seen in ablation runs: `read_file(parse.cc, offset=620, limit=60)` answered
    successfully 394 times in a row until the step limit (40 M tokens, no file).
    The same call with the same result is never a decision about the task, so
    from the `warn_at`-th identical call the result is replaced by an instruction
    to use what it already has, and at `stop_at` the run ends with that reason.
    Applies to every configuration alike.
    """

    def __init__(self, warn_at: int = 3, stop_at: int = 12) -> None:
        super().__init__()
        self._warn = warn_at
        self._stop = stop_at

    def _refusal(self, request) -> ToolMessage | None:
        call = request.tool_call
        n = _trailing_repeats(request.state.get("messages", []), call.get("id"))
        if n < self._warn:
            return None
        return ToolMessage(
            content=(
                f"{_REPEAT_MARK} You have now made this exact call {n} times in a row "
                "and it returns the same result each time. Do not repeat it: you "
                "already have what it gives you. Move to the next step of your "
                "stage, or finish with your report."
            ),
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )

    def _halt(self, state):
        from langchain_core.messages import AIMessage

        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return None
        n = _trailing_repeats(messages, last.tool_calls[-1].get("id"))
        if n < self._stop:
            return None
        return {
            "jump_to": "end",
            "messages": [AIMessage(content=f"{_REPEAT_MARK} stopped: the same tool call was made {n} times in a row.")],
        }

    def wrap_tool_call(self, request, handler):
        return self._refusal(request) or handler(request)

    async def awrap_tool_call(self, request, handler: Callable[..., Awaitable]):
        return self._refusal(request) or await handler(request)

    @hook_config(can_jump_to=["end"])
    def after_model(self, state, runtime):
        return self._halt(state)

    @hook_config(can_jump_to=["end"])
    async def aafter_model(self, state, runtime):
        return self._halt(state)


_UNFINISHED_MARK = "[unfinished-stage]"


class RequireToolCallMiddleware(AgentMiddleware):
    """Send a stage back to work if it stops before producing its deliverable.

    A stage's output is a tool call (writing the test file, submitting the
    coverage result), and the model sometimes ends its turn with prose instead. It is
    pushed back at most `max_nudges` times; after that the stage ends and the
    pipeline records what is missing.
    """

    def __init__(self, done: Callable[[list], bool], reminder: str, max_nudges: int = 2) -> None:
        super().__init__()
        self._done = done
        self._reminder = f"{_UNFINISHED_MARK} {reminder}"
        self._max = max_nudges

    def _nudge(self, state):
        from langchain_core.messages import AIMessage, HumanMessage

        messages = state["messages"]
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage) or last.tool_calls or self._done(messages):
            return None
        if str(last.content).startswith(_REPEAT_MARK):
            return None  # ended on purpose by RepeatedCallMiddleware
        nudged = sum(
            isinstance(m, HumanMessage) and _UNFINISHED_MARK in str(m.content) for m in messages
        )
        if nudged >= self._max:
            return None
        return {"jump_to": "model", "messages": [HumanMessage(content=self._reminder)]}

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        return self._nudge(state)

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        return self._nudge(state)
