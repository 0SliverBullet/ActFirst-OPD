# -*- coding: utf-8 -*-
"""Utilities and transport objects for action-first streaming rollout."""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ActionFirstCommit:
    """The early-commit result returned once an action can be parsed."""

    stream_id: str
    action: str
    control_response_text: str
    action_commit_latency: float
    action_first_parse_failed: bool = False
    generated_text_at_commit: str = ""
    prompt_token_ids: Optional[List[int]] = None
    prompt_text: Optional[str] = None
    forced_prefix_token_count: int = 0


def parse_committed_action(
    text: str,
    *,
    assistant_prefix: str = "<action>",
    action_end: str = "</action>",
) -> tuple[Optional[str], Optional[str]]:
    """Parse a committed action once the action delimiter is present.

    Args:
        text: Full logical assistant text, including the assistant prefix.
        assistant_prefix: The expected action-opening prefix.
        action_end: The closing action delimiter.

    Returns:
        A pair of (action, control_response_text). Both are ``None`` until
        ``action_end`` is observed.
    """
    end_idx = text.find(action_end)
    if end_idx < 0:
        return None, None

    start_idx = text.find(assistant_prefix)
    if start_idx < 0 or start_idx > end_idx:
        action_start = 0
        prefix_text = assistant_prefix
    else:
        action_start = start_idx + len(assistant_prefix)
        prefix_text = text[:action_start]

    action = text[action_start:end_idx].strip()
    if action.startswith(assistant_prefix):
        action = action[len(assistant_prefix) :].strip()
    return action, f"{prefix_text}{action}{action_end}"
