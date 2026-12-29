"""The control flow of the pipeline, driven by a scripted model (no endpoint)."""

import os
import re

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import main
from src.pipeline import create_pipeline, decide_stop
from src.tools.audit import submit_audit

OUTPUT = "tests/test_a.cpp"


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "x"}])


def measured(pct, passing=True, gaps="line 7: call f(-1)", unreachable=""):
    return dict(status="measured", line_coverage_pct=pct, tests_passing=passing, gaps=gaps,
                unreachable=unreachable, uncovered_lines="a.cpp:7")


class ScriptedModel(BaseChatModel):
    """Plays each stage: one scripted action, then a closing message."""

    root: str
    audits: list
    write: bool = True
    seen: list = []     # (stage, first user message) per stage run
    tools: dict = {}    # stage -> tool names offered
    turns: dict = {}
    bound: list = []

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **_):
        names = [getattr(t, "name", None) or t.get("name") for t in tools]
        return self.model_copy(update={"bound": names})

    def _generate(self, messages, stop=None, run_manager=None, **_):
        human = next(m.text for m in messages if m.type == "human")
        stage = re.search(r"You are the `(\w+)` stage", human).group(1)
        fresh = messages[-1].type == "human" and messages[-1].text == human
        if fresh:
            self.seen.append((stage, human))
            self.tools[stage] = self.bound
        message = AIMessage(content=f"{stage} report")
        n = self.turns[stage] = self.turns.get(stage, 0) + 1
        if stage == "generate" and fresh and self.write:
            message = call("write_file", file_path=f"{self.root}/tests/t{n}.cpp", content="x")
            (type(self).__name__, (self._path()).write_text("TEST"))
        if stage == "audit" and fresh and self.audits:
            message = call("submit_audit", **self.audits.pop(0))
        if message.tool_calls:
            message.tool_calls[0]["id"] = f"{stage}-{n}"
        message.usage_metadata = {"input_tokens": 9, "output_tokens": 1, "total_tokens": 10}
        message.response_metadata = {"model_name": "scripted"}
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _path(self):
        from pathlib import Path

        path = Path(self.root) / OUTPUT
        path.parent.mkdir(exist_ok=True)
        return path


def drive(tmp_path, audits, *, write=True, **kwargs):
    model = ScriptedModel(root=tmp_path.as_posix(), audits=list(audits), write=write,
                          seen=[], tools={}, turns={})
    pipeline = create_pipeline(tmp_path, model=model, coverage_target=90, **kwargs)
    state = main.run(pipeline, "TEST f() ONLY", OUTPUT, 200)
    assert "error" not in state, state["error"]
    return state, model


def stages(state):
    return [r["stage"] for r in state["records"]]


def test_stages_run_once_in_order_when_the_target_is_met(tmp_path):
    state, model = drive(tmp_path, [measured(95)])
    assert stages(state) == ["analyze", "solve", "generate", "fix", "audit"]
    assert state["stop_reason"] == "target_met"
    assert all("TEST f() ONLY" in text for _, text in model.seen)


def test_the_loop_returns_to_generate_with_the_audit(tmp_path):
    state, model = drive(tmp_path, [measured(50), measured(95)])
    assert stages(state) == ["analyze", "solve"] + ["generate", "fix", "audit"] * 2
    first, second = [text for stage, text in model.seen if stage == "generate"]
    assert "line 7: call f(-1)" not in first
    assert "line 7: call f(-1)" in second
    assert "EXTEND" in second and "round 2" in second
    assert "solve report" in second and "fix report" in second
    assert [a["round"] for a in state["history"]] == [1, 2]


def test_tokens_are_counted_per_stage(tmp_path):
    state, _ = drive(tmp_path, [measured(95)])
    # Two model calls where a tool was used, one elsewhere.
    assert {r["stage"]: r["total_tokens"] for r in state["records"]} == {
        "analyze": 10, "solve": 10, "generate": 20, "fix": 10, "audit": 20}


def test_no_file_ends_the_run_after_reminders(tmp_path):
    state, model = drive(tmp_path, [], write=False)
    assert stages(state) == ["analyze", "solve", "generate"]
    assert state["stop_reason"] == "no_test_file"
    assert model.turns["generate"] == 3  # first answer + two reminders


def test_an_audit_that_is_never_submitted_is_reported(tmp_path):
    state, model = drive(tmp_path, [])
    assert state["stop_reason"] == "audit_not_submitted"
    assert model.turns["audit"] == 3


def test_max_rounds_bounds_the_loop(tmp_path):
    state, _ = drive(tmp_path, [measured(p) for p in (10, 20, 30, 40)], max_rounds=3)
    assert state["stop_reason"] == "max_rounds"
    assert stages(state).count("audit") == 3


def test_a_stage_that_exhausts_its_steps_ends_the_run(tmp_path):
    model = ScriptedModel(root=tmp_path.as_posix(), audits=[], seen=[], tools={}, turns={})
    pipeline = create_pipeline(tmp_path, model=model)
    # Enough steps for a one-answer stage, not for one that also calls a tool.
    for limit in range(3, 40):
        state = main.run(pipeline, "t", OUTPUT, limit)
        if stages(state)[-1:] == ["generate"]:
            break
    assert state["stop_reason"] == "stage_budget_exhausted:generate"


def test_each_stage_is_offered_only_the_tools_of_its_role(tmp_path):
    _, model = drive(tmp_path, [measured(95)])
    for stage in ("analyze", "solve"):
        assert not {"write_file", "edit_file", "execute"} & set(model.tools[stage])
    assert "execute" not in model.tools["generate"] and "write_file" in model.tools["generate"]
    assert "solve_branch_inputs" in model.tools["solve"]
    assert "make_target" in model.tools["fix"] and "submit_audit" not in model.tools["fix"]
    assert {"coverage_report", "submit_audit"} <= set(model.tools["audit"])
    assert all("task" not in names for names in model.tools.values())


def _full(audit):
    return submit_audit.args_schema(**audit).model_dump()


FAILED = {"status": "build_failed", "notes": "error: x"}


@pytest.mark.parametrize("audits, expected", [
    ([measured(90)], "target_met"),
    ([measured(95, passing=False)], ""),                     # failing tests never finish
    ([measured(60, gaps="", unreachable="dead")], "no_reachable_gaps"),
    ([{"status": "toolchain_missing", "notes": "lcov"}], "toolchain_missing"),
    ([{"status": "unmeasurable", "notes": "?"}], "unmeasurable"),
    ([FAILED], ""),
    ([measured(50), measured(50)], ""),
    ([measured(50), measured(50), measured(50)], "no_improvement"),
    ([measured(50), measured(50), measured(60)], ""),
    ([measured(50), FAILED, FAILED], "no_improvement"),
    ([FAILED, FAILED, measured(50)], ""),
    ([measured(p) for p in (1, 2, 3, 4, 5)], "max_rounds"),
])
def test_decide_stop(audits, expected):
    history = [_full(a) for a in audits]
    assert decide_stop(history, coverage_target=90, max_rounds=5, patience=2) == expected


@pytest.mark.parametrize("bad", [
    {"status": "measured"},
    {"status": "measured", "line_coverage_pct": 120},
    {"status": "measured", "line_coverage_pct": 50},
    {"status": "build_failed"},
])
def test_an_incomplete_audit_is_refused(bad):
    assert submit_audit.invoke(bad).startswith("ERROR")


def test_coverage_can_be_limited_to_one_function():
    from src.tools.coverage import parse_lcov_tracefile

    text = "SF:a.cpp\n" + "".join(f"DA:{n},{int(n > 60)}\n" for n in range(1, 71)) + "end_of_record\n"
    report = parse_lcov_tracefile(text, line_range=(59, 62))
    assert report["total_line_coverage_pct"] == 50.0
    assert report["files"][0]["uncovered_lines"] == [59, 60]

def test_execute_shell_gets_path_but_no_secrets(tmp_path, monkeypatch):
    backends = []

    def capture(**kwargs):
        backends.append(kwargs["backend"])

    monkeypatch.setattr("src.pipeline.create_deep_agent", capture)
    monkeypatch.setenv("PATH", "marker-dir" + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("LLM_API_KEY", "secret-key")
    create_pipeline(tmp_path, model=ScriptedModel(root=tmp_path.as_posix(), audits=[]))

    # `set` lists the shell's variables in both sh and cmd.
    output = backends[0].execute("set").output
    assert "marker-dir" in output
    assert "secret-key" not in output
