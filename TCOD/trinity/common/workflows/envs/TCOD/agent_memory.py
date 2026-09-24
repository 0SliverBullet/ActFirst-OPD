EMPTY_AGENT_RESPONSE = "<think></think><action></action>"


def response_finish_reason(response) -> str | None:
    """Return the backend finish reason recorded by vLLM/Trinity."""
    info = getattr(response, "info", {}) or {}
    return info.get("finish_reason") or getattr(response, "finish_reason", None)


def response_truncate_status(response) -> str | None:
    return getattr(response, "truncate_status", None)


def response_was_truncated(response) -> bool:
    return response_truncate_status(response) == "response_truncated" or response_finish_reason(response) == "length"


def response_log_fields(response, memory_response_text: str) -> dict:
    total_tokens = len(response.tokens) if response.tokens is not None else 0
    prompt_length = getattr(response, "prompt_length", None)
    response_tokens = total_tokens - prompt_length if prompt_length is not None else None
    fields = {
        "prompt_length": prompt_length,
        "token_count": total_tokens,
        "response_tokens": response_tokens,
        "finish_reason": response_finish_reason(response),
        "truncate_status": response_truncate_status(response),
        "used_empty_memory_response": memory_response_text == EMPTY_AGENT_RESPONSE,
    }
    info = getattr(response, "info", {}) or {}
    for key in [
        "first_finish_reason",
        "second_finish_reason",
        "thinking_budget_tokens",
        "thinking_budget_reached",
        "thinking_budget_forced_close",
        "thinking_budget_forced_action_prefix",
        "thinking_budget_early_stop_type",
        "thinking_budget_forced_token_count",
        "thinking_budget_remaining_tokens",
        "thinking_budget_action_closed",
    ]:
        if key in info:
            fields[key] = info[key]
    return fields


def response_text_for_memory(response, response_text: str) -> str:
    """Return the assistant text that should be carried into the next turn."""
    if response_was_truncated(response):
        return EMPTY_AGENT_RESPONSE
    return response_text
