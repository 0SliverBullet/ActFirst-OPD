# -*- coding: utf-8 -*-
"""ScienceWorld action completion with next-action fallback."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from trinity.common.models.model import ModelWrapper
from trinity.common.workflows import WORKFLOWS, Task
from trinity.common.workflows.envs.TCOD.scienceworld.action_first_OPD_workflow import (
    ActionFirstOpdScienceworldWorkflow,
)
from trinity.common.workflows.envs.TCOD.scienceworld.utils import (
    _get_compact_action_info,
    build_scienceworld_action_completion_messages,
)


_TRAJECTORY_STORES: Dict[
    Tuple[str, str], "_IndexedScienceWorldTrajectoryStore"
] = {}


def _canonical_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "\n".join(
        " ".join(line.split())
        for line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
        if line.strip()
    )


def _split_top_level_csv(value: str) -> List[str]:
    parts: List[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(value):
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            part = value[start:index].strip()
            if part:
                if part.startswith(("which ", "that ")) and parts:
                    parts[-1] = f"{parts[-1]}, {part}"
                else:
                    parts.append(part)
            start = index + 1
    tail = value[start:].strip()
    if tail:
        if tail.startswith(("which ", "that ")) and parts:
            parts[-1] = f"{parts[-1]}, {tail}"
        else:
            parts.append(tail)
    return parts


def _sort_contained_items(line: str) -> str:
    pattern = re.compile(r"\(containing ([^()]*)\)")

    def replace(match: re.Match[str]) -> str:
        items = _split_top_level_csv(match.group(1))
        return f"(containing {', '.join(sorted(items))})"

    return pattern.sub(replace, line)


def _canonical_observation(value: Any) -> Tuple[str, ...]:
    """Canonicalize unordered ScienceWorld state descriptions.

    ScienceWorld may reorder room objects and container contents across resets
    of the same task variation. Those permutations are not state changes.
    """

    normalized_lines: List[str] = []
    for raw_line in _canonical_text(value).splitlines():
        line = _sort_contained_items(raw_line)
        marker = line.rfind(" is: ")
        if marker >= 0:
            prefix = line[: marker + 5]
            suffix = line[marker + 5 :].rstrip(".")
            items = _split_top_level_csv(suffix)
            if len(items) > 1:
                line = f"{prefix}{', '.join(sorted(items))}."
        normalized_lines.append(line)
    return tuple(sorted(normalized_lines))


def _canonical_actions(actions: Any) -> Tuple[str, ...]:
    if isinstance(actions, str):
        actions = [actions]
    return tuple(
        sorted({_canonical_text(action) for action in (actions or []) if action})
    )


def _states_match(
    actual_observation: str,
    actual_valid_actions: Any,
    expected_observation: str,
    expected_valid_actions: Any,
) -> bool:
    return (
        _canonical_observation(actual_observation)
        == _canonical_observation(expected_observation)
        and _canonical_actions(actual_valid_actions)
        == _canonical_actions(expected_valid_actions)
    )


def _compact_items(values: Any) -> List[str]:
    if isinstance(values, str):
        quoted = re.findall(r"'([^']+)'", values)
        return quoted or ([values] if values else [])
    return [str(value) for value in (values or []) if value]


def _compact_state_items(action_templates: Any) -> Tuple[str, ...]:
    return _canonical_actions(
        [f"template:{item}" for item in _compact_items(action_templates)]
    )


def _compact_states_match(
    actual_observation: str,
    actual_action_templates: Any,
    actual_objects: Any,
    expected_observation: str,
    expected_action_templates: Any,
    expected_objects: Any,
) -> bool:
    # possible_objects contains nondeterministic aliases for the same objects.
    # Keep it in the prompt, but do not use it as state identity.
    del actual_objects, expected_objects
    return (
        _canonical_observation(actual_observation)
        == _canonical_observation(expected_observation)
        and _compact_state_items(actual_action_templates)
        == _compact_state_items(expected_action_templates)
    )


def _action_is_valid(action: str, valid_actions: List[str]) -> bool:
    normalized = _canonical_text(action)
    return bool(normalized) and normalized in _canonical_actions(valid_actions)


class _IndexedScienceWorldTrajectoryStore:
    """Read one trajectory with a precomputed byte offset."""

    def __init__(self, data_path: str, index_path: Optional[str] = None):
        self.data_path = Path(data_path).resolve()
        self.index_path = Path(
            index_path or f"{self.data_path}.action_completion_index.json"
        ).resolve()
        if not self.data_path.is_file():
            raise FileNotFoundError(
                f"ScienceWorld action-completion reference not found: {self.data_path}"
            )
        if not self.index_path.is_file():
            raise FileNotFoundError(
                f"ScienceWorld action-completion index not found: {self.index_path}. "
                "Run python scripts/prepare_data.py --benchmark scienceworld first."
            )
        metadata = json.loads(self.index_path.read_text(encoding="utf-8"))
        stat = self.data_path.stat()
        if int(metadata.get("source_size", -1)) != stat.st_size:
            raise RuntimeError(f"Stale ScienceWorld reference index: {self.index_path}")
        if int(metadata.get("source_mtime_ns", -1)) != stat.st_mtime_ns:
            raise RuntimeError(f"Stale ScienceWorld reference index: {self.index_path}")
        self.offsets = {
            str(key): int(value)
            for key, value in metadata.get("task_offsets", {}).items()
        }

    def get(self, task_desc: Any) -> Optional[dict]:
        offset = self.offsets.get(str(task_desc))
        if offset is None:
            return None
        with self.data_path.open("rb") as stream:
            stream.seek(offset)
            line = stream.readline()
        return json.loads(line)


def _get_store(
    data_path: str, index_path: Optional[str]
) -> _IndexedScienceWorldTrajectoryStore:
    key = (
        str(Path(data_path).resolve()),
        str(Path(index_path).resolve()) if index_path else "",
    )
    if key not in _TRAJECTORY_STORES:
        _TRAJECTORY_STORES[key] = _IndexedScienceWorldTrajectoryStore(
            data_path, index_path
        )
    return _TRAJECTORY_STORES[key]


@WORKFLOWS.register_module("action_completion_opd_scienceworld_workflow")
class ActionCompletionOpdScienceworldWorkflow(ActionFirstOpdScienceworldWorkflow):
    """Use inverse dynamics while aligned, then fall back to ordinary NAP.

    The student's fast action always controls the environment. The current
    reference action is hidden; only its resulting next observation is shown.
    An invalid completion action is retried once with the ordinary next-action
    prompt without consuming an environment step. Any state divergence detaches
    the reference for the remainder of that episode.
    """

    def __init__(
        self,
        *,
        task: Task,
        model: ModelWrapper,
        auxiliary_models: Optional[List[ModelWrapper]] = None,
    ):
        super().__init__(task=task, model=model, auxiliary_models=auxiliary_models)
        args = task.workflow_args
        self.reference_path = args.get("action_completion_reference_path")
        if not self.reference_path:
            raise ValueError("action_completion_reference_path is required")
        self.reference_index_path = args.get("action_completion_index_path")
        self.reference_strict = bool(
            args.get("action_completion_reference_strict", True)
        )
        self._reference_trajectory: List[dict] = []
        self._reference_cursor = 0
        self._reference_active = False
        self._reference_started_active = False
        self._reference_ever_detached = False
        self._reference_detach_reason = "not_initialized"
        self._reference_detach_turn = 0
        self._episode_terminal_reached = False
        self._invalid_action_retries: Dict[int, Dict[str, Any]] = {}

    def _task_reference_key(self) -> str:
        raw_task = self.raw_task if isinstance(self.raw_task, dict) else {}
        return str(raw_task.get("task_desc", self.task_desc))

    def _detach_reference(self, reason: str, turn: int) -> None:
        if self._reference_active:
            self._reference_ever_detached = True
            self._stage_log(
                "ACTION_COMPLETION_DETACHED",
                turn=turn,
                reference_cursor=self._reference_cursor,
                reason=reason,
            )
        self._reference_active = False
        if self._reference_detach_reason in {"", "not_initialized"}:
            self._reference_detach_reason = reason
            self._reference_detach_turn = turn

    def _prepare_action_first_episode(
        self,
        *,
        env: Any,
        task_description: str,
        observation: str,
        info: Dict[str, Any],
    ) -> None:
        del task_description
        store = _get_store(self.reference_path, self.reference_index_path)
        task_key = self._task_reference_key()
        row = store.get(task_key)
        if row is None:
            if self.reference_strict:
                raise RuntimeError(
                    f"No ScienceWorld action-completion reference for {task_key!r}"
                )
            trajectory: List[dict] = []
            detach_reason = "reference_missing"
        else:
            trajectory = [dict(turn) for turn in (row.get("trajectory") or [])]
            detach_reason = "" if trajectory else "reference_empty"
            if not trajectory and self.reference_strict:
                raise RuntimeError(
                    f"Empty ScienceWorld action-completion reference for {task_key!r}"
                )

        self._reference_trajectory = trajectory
        self._reference_cursor = 0
        self._reference_active = bool(trajectory)
        self._reference_started_active = bool(trajectory)
        self._reference_ever_detached = False
        self._reference_detach_reason = detach_reason
        self._reference_detach_turn = 0
        self._episode_terminal_reached = False
        self._invalid_action_retries = {}

        if self._reference_active:
            expected = trajectory[0]
            action_templates, objects = _get_compact_action_info(env)
            if not _compact_states_match(
                observation,
                action_templates,
                objects,
                expected.get("observation", ""),
                expected.get("action_templates", []),
                expected.get("objects", []),
            ):
                self._detach_reference("initial_state_mismatch", 1)
        self._stage_log(
            "ACTION_COMPLETION_REFERENCE_READY",
            active=self._reference_active,
            reference_turns=len(trajectory),
            task_key=repr(task_key),
        )

    def _build_action_first_control_messages(
        self,
        *,
        base_messages: List[dict],
        history: List[str],
        task_description: str,
        observation: str,
        valid_actions: List[str],
        admissible_actions: str,
        action_templates: str,
        objects: str,
        turn: int,
        model_config: Any,
        max_prompt_tokens: Optional[int],
    ) -> Tuple[List[dict], Dict[str, Any]]:
        metadata: Dict[str, Any] = {
            "fast_prompt_mode": (
                "action_completion"
                if self._reference_active
                else "next_action_prediction"
            ),
            "action_completion_active": bool(self._reference_active),
            "action_completion_reference_cursor": int(self._reference_cursor),
            "action_completion_detach_reason": self._reference_detach_reason,
            "action_completion_detach_turn": int(self._reference_detach_turn),
        }

        if self._reference_active:
            if self._reference_cursor >= len(self._reference_trajectory):
                self._detach_reference("reference_trajectory_exhausted", turn)
            else:
                expected = self._reference_trajectory[self._reference_cursor]
                if not _compact_states_match(
                    observation,
                    action_templates,
                    objects,
                    expected.get("observation", ""),
                    expected.get("action_templates", []),
                    expected.get("objects", []),
                ):
                    self._detach_reference("current_state_mismatch", turn)

        if not self._reference_active:
            messages, ordinary = super()._build_action_first_control_messages(
                base_messages=base_messages,
                history=history,
                task_description=task_description,
                observation=observation,
                valid_actions=valid_actions,
                admissible_actions=admissible_actions,
                action_templates=action_templates,
                objects=objects,
                turn=turn,
                model_config=model_config,
                max_prompt_tokens=max_prompt_tokens,
            )
            metadata.update(ordinary)
            metadata.update(
                {
                    "fast_prompt_mode": "next_action_prediction",
                    "action_completion_active": False,
                    "action_completion_detach_reason": self._reference_detach_reason,
                    "action_completion_detach_turn": self._reference_detach_turn,
                }
            )
            return messages, metadata

        expected = self._reference_trajectory[self._reference_cursor]
        reference_next_observation = str(
            expected.get("observation_after", "")
        ).strip()
        if not reference_next_observation:
            self._detach_reference("reference_next_observation_missing", turn)
            return self._build_action_first_control_messages(
                base_messages=base_messages,
                history=history,
                task_description=task_description,
                observation=observation,
                valid_actions=valid_actions,
                admissible_actions=admissible_actions,
                action_templates=action_templates,
                objects=objects,
                turn=turn,
                model_config=model_config,
                max_prompt_tokens=max_prompt_tokens,
            )

        messages, prompt_info = build_scienceworld_action_completion_messages(
            base_messages=base_messages,
            history=history,
            task_description=task_description,
            step_count=turn - 1,
            current_step=turn,
            current_observation=observation,
            action_templates=action_templates,
            objects=objects,
            reference_next_observation=reference_next_observation,
            model_config=model_config,
            max_prompt_tokens=max_prompt_tokens,
        )
        metadata.update(
            {
                "fast_prompt_mode": "action_completion",
                "action_completion_active": True,
                "action_completion_prompt_tokens": prompt_info.get(
                    "prompt_tokens_estimate"
                ),
                "action_completion_prompt_over_budget": bool(
                    prompt_info.get("prompt_over_budget")
                ),
                "action_completion_dropped_history": int(
                    prompt_info.get("dropped_history", 0)
                ),
            }
        )
        return messages, metadata

    async def _validate_or_retry_action_first_control(
        self,
        *,
        turn: int,
        commit: Any,
        action: str,
        parse_failed: bool,
        control_response_text: str,
        control_messages: List[dict],
        control_metadata: Dict[str, Any],
        action_commit_kwargs: Dict[str, Any],
        base_messages: List[dict],
        task_description: str,
        history: List[str],
        observation: str,
        valid_actions: List[str],
        admissible_actions: str,
        action_templates: str,
        objects: str,
        model_config: Any,
        max_prompt_tokens: Optional[int],
    ) -> Dict[str, Any]:
        action_valid = _action_is_valid(action, valid_actions)
        replay_verified_expert_match = False
        if self._reference_active and self._reference_cursor < len(
            self._reference_trajectory
        ):
            expected_action = self._reference_trajectory[
                self._reference_cursor
            ].get("action", "")
            replay_verified_expert_match = (
                _canonical_text(action) == _canonical_text(expected_action)
            )
            action_valid = action_valid or replay_verified_expert_match
        control_metadata["action_completion_action_in_info_valid"] = (
            _action_is_valid(action, valid_actions)
        )
        control_metadata["action_completion_replay_verified_expert_match"] = (
            replay_verified_expert_match
        )
        base_result = {
            "commit": commit,
            "action": action,
            "parse_failed": parse_failed,
            "control_response_text": control_response_text,
            "control_messages": control_messages,
            "control_metadata": control_metadata,
            "action_valid": action_valid,
            "invalid_retry_artifacts": None,
        }
        if action_valid or not control_metadata.get(
            "action_completion_active", False
        ):
            return base_result

        invalid_response = await self.model.finish_action_first_chat_async(
            commit.stream_id
        )
        invalid_prompt = invalid_response.prompt_text or commit.prompt_text or ""
        invalid_text = invalid_response.response_text or control_response_text or ""
        self._detach_reference("invalid_fast_action", turn)
        nap_messages, nap_metadata = (
            ActionFirstOpdScienceworldWorkflow._build_action_first_control_messages(
                self,
                base_messages=base_messages,
                history=history,
                task_description=task_description,
                observation=observation,
                valid_actions=valid_actions,
                admissible_actions=admissible_actions,
                action_templates=action_templates,
                objects=objects,
                turn=turn,
                model_config=model_config,
                max_prompt_tokens=max_prompt_tokens,
            )
        )
        retry_commit = await self.model.start_action_first_chat_async(
            nap_messages,
            assistant_prefix=self.assistant_prefix,
            action_end=self.action_end,
            **action_commit_kwargs,
        )
        retry_action = (retry_commit.action or "").strip()
        retry_valid = _action_is_valid(retry_action, valid_actions)
        retry_metadata = dict(control_metadata)
        retry_metadata.update(nap_metadata)
        retry_metadata.update(
            {
                "fast_prompt_mode": "next_action_prediction_retry",
                "action_completion_active": False,
                "action_completion_invalid_retry_triggered": True,
                "action_completion_invalid_action": action,
                "action_completion_retry_action": retry_action,
                "action_completion_retry_action_valid": bool(retry_valid),
                "action_completion_retry_parse_failed": bool(
                    retry_commit.action_first_parse_failed
                ),
            }
        )
        self._invalid_action_retries[turn] = {
            "invalid_action": action,
            "retry_action": retry_action,
            "retry_action_valid": bool(retry_valid),
        }
        self._stage_log(
            "ACTION_COMPLETION_INVALID_RETRY",
            turn=turn,
            invalid_action=repr(action),
            retry_action=repr(retry_action),
            retry_valid=bool(retry_valid),
        )
        return {
            "commit": retry_commit,
            "action": retry_action,
            "parse_failed": bool(retry_commit.action_first_parse_failed),
            "control_response_text": retry_commit.control_response_text,
            "control_messages": nap_messages,
            "control_metadata": retry_metadata,
            "action_valid": bool(retry_valid),
            "invalid_retry_artifacts": {
                "prompt_text": invalid_prompt,
                "response_text": invalid_text,
            },
        }

    def _after_action_first_transition(
        self,
        *,
        env: Any,
        turn: int,
        observation_before: str,
        valid_actions_before: List[str],
        action: str,
        action_valid: bool,
        observation_after: str,
        info_after: Dict[str, Any],
        done: bool,
    ) -> Dict[str, Any]:
        del observation_before, valid_actions_before, info_after
        invalid_retry = self._invalid_action_retries.pop(turn, None)
        active_before = bool(self._reference_active) or invalid_retry is not None
        exact_action_match = False
        next_state_match = False

        if invalid_retry is None and active_before:
            expected = self._reference_trajectory[self._reference_cursor]
            exact_action_match = _canonical_text(action) == _canonical_text(
                expected.get("action", "")
            )
            expected_done = bool(expected.get("done_after", False))
            if not action_valid:
                self._detach_reference("invalid_fast_action", turn)
            elif bool(done) != expected_done:
                self._detach_reference("done_state_mismatch", turn)
            else:
                action_templates_after, objects_after = _get_compact_action_info(env)
                next_state_match = _compact_states_match(
                    observation_after,
                    action_templates_after,
                    objects_after,
                    expected.get("observation_after", ""),
                    expected.get("action_templates_after", []),
                    expected.get("objects_after", []),
                )
                if next_state_match:
                    self._reference_cursor += 1
                else:
                    self._detach_reference("next_state_mismatch", turn)

        self._episode_terminal_reached = bool(
            self._episode_terminal_reached or done
        )
        first_step_attempt = bool(active_before and turn == 1)
        metadata = {
            "action_completion_active_before_transition": active_before,
            "action_completion_active_after_transition": bool(
                self._reference_active
            ),
            "action_completion_reference_attempt": active_before,
            "action_completion_reference_match": bool(
                active_before and next_state_match
            ),
            "action_completion_first_step_attempt": first_step_attempt,
            "action_completion_first_step_match": bool(
                first_step_attempt and next_state_match
            ),
            "action_completion_fast_expert_exact_match": bool(exact_action_match),
            "action_completion_next_state_match": bool(next_state_match),
            "action_completion_exact_state_match": bool(next_state_match),
            "action_completion_state_equivalent_action": bool(
                next_state_match and not exact_action_match
            ),
            "action_completion_reference_cursor_after": self._reference_cursor,
            "action_completion_detach_reason": self._reference_detach_reason,
            "action_completion_detach_turn": self._reference_detach_turn,
            "action_completion_invalid_retry_triggered": invalid_retry is not None,
        }
        self._stage_log(
            "ACTION_COMPLETION_TRANSITION",
            turn=turn,
            reference_attempt=active_before,
            reference_match=bool(active_before and next_state_match),
            first_step_match=metadata["action_completion_first_step_match"],
            exact_action_match=exact_action_match,
            invalid_retry=invalid_retry is not None,
            active_after=self._reference_active,
            done=done,
        )
        return metadata

    def _after_action_first_episode(self) -> Dict[str, Any]:
        full_reference = bool(
            self._reference_started_active
            and self._episode_terminal_reached
            and not self._reference_ever_detached
            and self._reference_cursor >= len(self._reference_trajectory)
        )
        self._stage_log(
            "ACTION_COMPLETION_EPISODE",
            reference_started=self._reference_started_active,
            terminal_reached=self._episode_terminal_reached,
            full_reference_trajectory=full_reference,
            reference_cursor=self._reference_cursor,
            reference_turns=len(self._reference_trajectory),
            detach_reason=repr(self._reference_detach_reason),
        )
        return {
            "action_completion_episode_summary": True,
            "action_completion_full_reference_trajectory": full_reference,
        }
