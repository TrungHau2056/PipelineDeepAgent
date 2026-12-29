"""Central configuration for the C++ unit-test deep agent.

Model settings come from .env (repo root) or the environment:
    LLM_BASE_URL  — OpenAI-compatible endpoint, e.g. http://host01:9207/v1
    LLM_API_KEY   — API key for that endpoint
    LLM_MODEL     — model name, e.g. zai-org/GLM-5.2
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Repo root (where this package and the skills/ directory live).
REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO_ROOT / "skills"

load_dotenv(REPO_ROOT / ".env")

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "")

# Langfuse tracing is optional: it activates only when both keys are present.
# The langfuse SDK reads LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY /
# LANGFUSE_BASE_URL from the environment itself (populated by load_dotenv above).
LANGFUSE_ENABLED = bool(
    os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")
)

# Coverage goal the loop aims for unless the user overrides it.
DEFAULT_COVERAGE_TARGET = 80.0


def _int_env(name: str, default: int) -> int:
    """Read a positive int from the environment, falling back on junk values."""
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def _float_env(name: str, default: float) -> float:
    """Read a non-negative float from the environment, junk values excepted."""
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value >= 0 else default


# Sampling temperature. Defaults to 0 (greedy decoding) so a run is
# reproducible: with LangChain's own default of 0.7, the same prompt yields a
# different test file every time and no measurement can be repeated. This also
# matches the setup of deep-agents-unittest.
LLM_TEMPERATURE = _float_env("LLM_TEMPERATURE", 0.0)

# Per-request timeout. Long enough that a slow completion is waited out rather
# than retried: a retry costs another full prompt and skews the token totals a
# benchmark run reports.
LLM_TIMEOUT_SECONDS = _float_env("LLM_TIMEOUT_SECONDS", 600.0)

# How many times the client re-sends a request that failed with a gateway error
# (HTTP 5xx such as 524). The OpenAI client's own default is 2, kept here so
# measured runs stay comparable; raise it with LLM_MAX_RETRIES when the endpoint
# times out on large contexts and a single drop would otherwise end the run.
LLM_MAX_RETRIES = int(_float_env("LLM_MAX_RETRIES", 2))

# Set LLM_STREAMING=1 when a proxy in front of the endpoint cuts requests that
# stay silent too long (Cloudflare: HTTP 524 after ~100 s). The agent still gets
# whole responses only; see src/streaming_model.py.
LLM_STREAMING = os.environ.get("LLM_STREAMING", "0").strip().lower() in {"1", "true", "yes", "on"}

# TLS certificate verification for the LLM endpoint. Set LLM_VERIFY_SSL=0 for a
# gateway served over a self-signed certificate (e.g. a bare https://IP:port).
LLM_VERIFY_SSL = os.environ.get("LLM_VERIFY_SSL", "1").strip().lower() not in ("0", "false", "no", "off")


# LangGraph counts every node execution as one super-step, and one agent turn
# costs three of them (model -> TodoListMiddleware.after_model -> tools), so a
# limit of N allows only about N/3 tool calls. 200 (the LangGraph default) is
# ~66 tool calls, which the analyze -> solve -> generate -> fix -> measure loop
# exhausts on any non-trivial project. Here the limit applies to each stage run
# separately; a stage that exhausts it ends the pipeline (stage_budget_exhausted).
#
# 600 (~200 tool calls) was the original default, but in a trial run about 14% of
# the methods (20 of 146 on three projects) hit it before finishing; with 1200
# (~400 tool calls) about 4.5% still do (58 of 1288 in the ten-project sweep).
DEFAULT_RECURSION_LIMIT = _int_env("AGENT_RECURSION_LIMIT", 1200)

# Loop limits, the same numbers the deep agent's orchestrator prompt states: at
# most 5 coverage measurements, and stop after 2 rounds in a row without gain.
DEFAULT_MAX_ROUNDS = _int_env("PIPELINE_MAX_ROUNDS", 5)
DEFAULT_PATIENCE = _int_env("PIPELINE_PATIENCE", 2)

# Subprocess limits for build/test/coverage commands.
COMMAND_TIMEOUT_SECONDS = 300
MAX_OUTPUT_CHARS = 20000


def require_llm_config() -> None:
    """Fail fast with a clear message when .env is missing or incomplete."""
    missing = [
        name
        for name, value in (
            ("LLM_BASE_URL", LLM_BASE_URL),
            ("LLM_API_KEY", LLM_API_KEY),
            ("LLM_MODEL", LLM_MODEL),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            f"Missing {', '.join(missing)} — set them in {REPO_ROOT / '.env'} "
            "(see .env.example)."
        )
