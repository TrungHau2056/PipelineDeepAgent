"""The chat model every stage uses, built from the .env settings."""

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from src.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MAX_RETRIES,
    LLM_MODEL,
    LLM_STREAMING,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    LLM_VERIFY_SSL,
    require_llm_config,
)
from src.streaming_model import BufferedStreamingChatOpenAI


def build_model() -> BaseChatModel:
    require_llm_config()
    tls = {} if LLM_VERIFY_SSL else {
        "http_client": httpx.Client(verify=False),
        "http_async_client": httpx.AsyncClient(verify=False),
    }
    # Token streaming is off by default: the stages consume whole messages.
    # LLM_STREAMING turns it on for the connection only, for gateways that cut
    # silent requests; responses are still delivered whole.
    model_class, transport = (
        (BufferedStreamingChatOpenAI, {"streaming": True, "stream_usage": True})
        if LLM_STREAMING else (ChatOpenAI, {"disable_streaming": True})
    )
    return model_class(
        **tls,
        **transport,
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        temperature=LLM_TEMPERATURE,
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=LLM_MAX_RETRIES,
        # Greedy, single completion.
        n=1,
    )
