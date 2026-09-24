# -*- coding: utf-8 -*-
"""Utilities and transport objects for action-first streaming rollout."""

import asyncio
import logging
import sys
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import List, Optional


_episode_generations: ContextVar[Optional[dict]] = ContextVar(
    "action_first_episode_generations", default=None
)


async def wait_for_generation_cleanup(awaitable, *, original_error=None):
    """Drain cleanup without replacing an existing generation failure."""
    cleanup = asyncio.ensure_future(awaitable)
    cancelled = False
    try:
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                cancelled = True
        result = cleanup.result()
        if cancelled:
            raise asyncio.CancelledError
        return result
    except BaseException as exc:
        if original_error is None:
            raise
        if not isinstance(exc, asyncio.CancelledError):
            logging.getLogger(__name__).warning(
                "Generation cleanup failed while handling %r: %r", original_error, exc
            )


def track_action_first_stream(model, stream_id: str) -> None:
    """Own fast streams, including validation retries, until episode exit."""
    generations = _episode_generations.get()
    if generations is not None:
        generations["streams"].add((model, stream_id))


def untrack_action_first_stream(model, stream_id: str) -> None:
    """Forget ownership only after remote stream cleanup has completed."""
    generations = _episode_generations.get()
    if generations is not None:
        generations["streams"].discard((model, stream_id))


def create_action_first_task(coroutine):
    """Start delayed reasoning owned by the current episode."""
    task = asyncio.create_task(coroutine)
    generations = _episode_generations.get()
    if generations is not None:
        generations["tasks"].append(task)
    return task


def action_first_generation_scope(func):
    """Cancel and drain unfinished generations when an episode leaves scope."""

    @wraps(func)
    async def wrapped(*args, **kwargs):
        generations = {"tasks": [], "streams": set()}
        token = _episode_generations.set(generations)
        try:
            return await func(*args, **kwargs)
        finally:
            _episode_generations.reset(token)

            async def cleanup():
                tasks = generations["tasks"]
                for task in tasks:
                    if not task.done():
                        task.cancel()
                streams = list(generations["streams"])
                results = await asyncio.gather(
                    *tasks,
                    *(
                        model.abort_action_first_chat_async(stream_id)
                        for model, stream_id in streams
                    ),
                    return_exceptions=True,
                )
                for result in results[len(tasks):]:
                    if isinstance(result, BaseException):
                        logging.getLogger(__name__).warning(
                            "Action-first stream cleanup failed: %r", result
                        )

            await wait_for_generation_cleanup(cleanup(), original_error=sys.exc_info()[1])

    return wrapped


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
