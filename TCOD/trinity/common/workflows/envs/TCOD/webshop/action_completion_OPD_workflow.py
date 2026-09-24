# -*- coding: utf-8 -*-
"""WebShop action-completion OPD with state-based reference detachment."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from trinity.common.models.model import ModelWrapper
from trinity.common.workflows import WORKFLOWS, Task
from trinity.common.workflows.envs.TCOD.webshop.action_first_OPD_workflow import (
    ActionFirstOpdWebshopWorkflow,
)
from trinity.common.workflows.envs.TCOD.webshop.utils import (
    build_webshop_action_completion_messages,
    _format_available_actions,
    validate_action,
)


_TRAJECTORY_STORES: Dict[Tuple[str, str], "_IndexedExpertTrajectoryStore"] = {}
_CLICK_NOTICE = re.compile(r"you have clicked .+\.$")
_ACTION = re.compile(r"^\s*([a-z_]+)\[(.*)\]\s*$", re.IGNORECASE)
_ASIN = re.compile(r"^[a-z0-9]{10}$", re.IGNORECASE)


def _without_instruction_block(observation: str) -> str:
    """Drop WebShop's repeated instruction while preserving the page state.

    The upstream environment samples price bounds before applying its fixed
    random seed, so the same session can receive a different displayed price
    bound in another worker. The current task description remains authoritative.
    """

    lines = str(observation or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()
    kept: List[str] = []
    skipping_instruction = False
    for line in lines:
        if line.strip().casefold() == "instruction:":
            skipping_instruction = True
            continue
        if skipping_instruction:
            if line.lstrip().startswith("[button]"):
                skipping_instruction = False
            else:
                continue
        kept.append(line)
    return "\n".join(kept).strip()


def _canonicalize_observation(observation: str) -> str:
    text = unicodedata.normalize("NFKC", str(observation)).casefold()
    lines = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        line = " ".join(raw_line.split())
        if not line or _CLICK_NOTICE.fullmatch(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def _canonicalize_available_actions(available_actions: Any) -> Tuple[str, ...]:
    if isinstance(available_actions, dict):
        text = _format_available_actions(available_actions)
    else:
        text = str(available_actions or "")
    return tuple(
        sorted(
            " ".join(line.split()).casefold()
            for line in text.splitlines()
            if line.strip()
        )
    )


def _states_match(
    actual_observation: str,
    actual_available_actions: Any,
    expected_observation: str,
    expected_available_actions: Any,
) -> bool:
    return (
        _canonicalize_observation(actual_observation)
        == _canonicalize_observation(expected_observation)
        and _canonicalize_available_actions(actual_available_actions)
        == _canonicalize_available_actions(expected_available_actions)
    )


def _normalize_action(action: str) -> str:
    return " ".join(str(action or "").split()).casefold()


def _action_parts(action: str) -> Tuple[str, str]:
    match = _ACTION.fullmatch(str(action or ""))
    if not match:
        return "", ""
    return match.group(1).casefold(), " ".join(match.group(2).split()).casefold()


def _target_asin_from_click_action(action: str) -> str:
    name, argument = _action_parts(action)
    if name != "click" or not _ASIN.fullmatch(argument):
        return ""
    return argument


def _goal_equivalent_search_target(
    *,
    actual_action: str,
    actual_next_available_actions: Any,
    expected_action: str,
    expected_next_action: str,
) -> str:
    """Return the target ASIN when two search result states are goal-equivalent."""

    actual_name, _ = _action_parts(actual_action)
    expected_name, _ = _action_parts(expected_action)
    if actual_name != "search" or expected_name != "search":
        return ""
    target_asin = _target_asin_from_click_action(expected_next_action)
    if not target_asin:
        return ""
    available = set(_canonicalize_available_actions(actual_next_available_actions))
    return target_asin if f"click[{target_asin}]" in available else ""


class _IndexedExpertTrajectoryStore:
    """Read one expert trajectory at a time using a precomputed byte-offset index."""

    def __init__(self, data_path: str, index_path: Optional[str] = None):
        self.data_path = Path(data_path).resolve()
        self.index_path = Path(
            index_path or f"{self.data_path}.action_completion_index.json"
        ).resolve()
        if not self.data_path.is_file():
            raise FileNotFoundError(f"WebShop expert trajectory file not found: {self.data_path}")
        if not self.index_path.is_file():
            raise FileNotFoundError(
                "WebShop action-completion index not found: "
                f"{self.index_path}. "
                "Run python scripts/prepare_data.py --benchmark webshop first."
            )

        metadata = json.loads(self.index_path.read_text(encoding="utf-8"))
        stat = self.data_path.stat()
        expected_size = int(metadata.get("source_size", -1))
        if expected_size != stat.st_size:
            raise RuntimeError(
                f"Stale WebShop action-completion index: source size is {stat.st_size}, "
                f"index expects {expected_size}. Regenerate {self.index_path}."
            )
        expected_mtime_ns = int(metadata.get("source_mtime_ns", -1))
        if expected_mtime_ns != stat.st_mtime_ns:
            raise RuntimeError(
                f"Stale WebShop action-completion index: source mtime is "
                f"{stat.st_mtime_ns}, index expects {expected_mtime_ns}. "
                f"Regenerate {self.index_path}."
            )
        self.offsets = {str(key): int(value) for key, value in metadata["task_offsets"].items()}
        self.metadata = metadata

    def get(self, task_id: Any) -> Optional[dict]:
        offset = self.offsets.get(str(task_id))
        if offset is None:
            return None
        with self.data_path.open("rb") as stream:
            stream.seek(offset)
            line = stream.readline()
        return json.loads(line)


def _get_trajectory_store(
    data_path: str,
    index_path: Optional[str],
) -> _IndexedExpertTrajectoryStore:
    key = (str(Path(data_path).resolve()), str(Path(index_path).resolve()) if index_path else "")
    if key not in _TRAJECTORY_STORES:
        _TRAJECTORY_STORES[key] = _IndexedExpertTrajectoryStore(data_path, index_path)
    return _TRAJECTORY_STORES[key]


@WORKFLOWS.register_module("action_completion_opd_webshop_workflow")
class ActionCompletionOpdWebshopWorkflow(ActionFirstOpdWebshopWorkflow):
    """Use an expert next state while the student's fast rollout remains aligned.

    The current expert action is hidden. The environment is always controlled by
    the student's fast action. Search result pages remain aligned when they expose
    the reference's next target ASIN; other transitions require an exact state
    match. A genuine divergence switches later turns to the ordinary prompt.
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
        self.reference_strict = bool(args.get("action_completion_reference_strict", True))
        self._reference_row: Optional[dict] = None
        self._reference_trajectory: List[dict] = []
        self._reference_cursor = 0
        self._reference_active = False
        self._reference_detach_reason = "not_initialized"
        self._reference_detach_turn = 0
        self._reference_task_id = ""
        self._goal_equivalent_reference_cursor: Optional[int] = None
        self._invalid_action_retries: Dict[int, Dict[str, Any]] = {}
        self._reference_started_active = False
        self._reference_ever_detached = False
        self._episode_terminal_reached = False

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
        self._goal_equivalent_reference_cursor = None
        self._invalid_action_retries = {}
        if self._reference_detach_reason in {"", "not_initialized"}:
            self._reference_detach_reason = reason
            self._reference_detach_turn = turn

    def _prepare_action_first_episode(
        self,
        *,
        session_id: int,
        task_description: str,
        observation: str,
    ) -> None:
        self._reference_started_active = False
        self._reference_ever_detached = False
        self._episode_terminal_reached = False
        self._invalid_action_retries = {}
        store = _get_trajectory_store(self.reference_path, self.reference_index_path)
        raw_task = self.raw_task if isinstance(self.raw_task, dict) else {}
        task_id = raw_task.get("task_id", session_id)
        row = store.get(task_id) or store.get(session_id)
        if row is None:
            if self.reference_strict:
                raise RuntimeError(
                    f"No WebShop action-completion trajectory for task_id={task_id!r} "
                    f"session_id={session_id!r}"
                )
            self._reference_row = None
            self._reference_trajectory = []
            self._reference_cursor = 0
            self._reference_active = False
            self._reference_detach_reason = "reference_missing"
            self._reference_detach_turn = 0
            self._goal_equivalent_reference_cursor = None
            return

        trajectory = row.get("trajectory") or []
        if not isinstance(trajectory, list) or not trajectory:
            if self.reference_strict:
                raise RuntimeError(f"Empty WebShop reference trajectory for task_id={task_id!r}")
            trajectory = []
        self._reference_row = row
        self._reference_trajectory = [dict(turn) for turn in trajectory]
        self._reference_cursor = 0
        self._reference_task_id = str(row.get("task_id", task_id))
        self._reference_active = bool(self._reference_trajectory)
        self._reference_started_active = bool(self._reference_active)
        self._reference_detach_reason = ""
        self._reference_detach_turn = 0
        self._goal_equivalent_reference_cursor = None
        self._stage_log(
            "ACTION_COMPLETION_REFERENCE_READY",
            task_id=self._reference_task_id,
            active=self._reference_active,
            reference_turns=len(self._reference_trajectory),
        )

    def _build_action_first_control_messages(
        self,
        *,
        base_messages: List[dict],
        task_description: str,
        history: List[str],
        observation: str,
        available_actions: str,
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
            "action_completion_current_state_goal_equivalent": False,
        }
        if self._reference_active:
            if self._reference_cursor >= len(self._reference_trajectory):
                self._detach_reference("reference_trajectory_exhausted", turn)
            else:
                expected = self._reference_trajectory[self._reference_cursor]
                exact_current_state_match = _states_match(
                    observation,
                    available_actions,
                    str(expected.get("observation", "")),
                    expected.get("available_actions", ""),
                )
                goal_equivalent_cursor = (
                    self._goal_equivalent_reference_cursor == self._reference_cursor
                )
                goal_equivalent_target = _target_asin_from_click_action(
                    str(expected.get("action", ""))
                )
                target_still_available = bool(goal_equivalent_target) and (
                    f"click[{goal_equivalent_target}]"
                    in set(_canonicalize_available_actions(available_actions))
                )
                if exact_current_state_match:
                    self._goal_equivalent_reference_cursor = None
                elif goal_equivalent_cursor and target_still_available:
                    metadata["action_completion_current_state_goal_equivalent"] = True
                    metadata["action_completion_goal_equivalent_target_asin"] = (
                        goal_equivalent_target
                    )
                else:
                    self._detach_reference("current_state_mismatch", turn)

        if not self._reference_active:
            messages, ordinary_metadata = super()._build_action_first_control_messages(
                base_messages=base_messages,
                task_description=task_description,
                history=history,
                observation=observation,
                available_actions=available_actions,
                turn=turn,
                model_config=model_config,
                max_prompt_tokens=max_prompt_tokens,
            )
            metadata.update(ordinary_metadata)
            metadata.update(
                {
                    "fast_prompt_mode": "next_action_prediction",
                    "action_completion_active": False,
                    "action_completion_detach_reason": self._reference_detach_reason,
                    "action_completion_detach_turn": int(self._reference_detach_turn),
                    "action_completion_next_observation_truncated": False,
                    "action_completion_next_observation_tokens": 0,
                    "action_completion_future_steps_shown": 0,
                    "action_completion_future_tokens": 0,
                    "action_completion_future_truncated": False,
                }
            )
            return messages, metadata

        expected = self._reference_trajectory[self._reference_cursor]
        reference_next_observation = _without_instruction_block(
            str(expected.get("observation_after", ""))
        )
        if not reference_next_observation:
            self._detach_reference("reference_next_observation_missing", turn)
            return self._build_action_first_control_messages(
                base_messages=base_messages,
                task_description=task_description,
                history=history,
                observation=observation,
                available_actions=available_actions,
                turn=turn,
                model_config=model_config,
                max_prompt_tokens=max_prompt_tokens,
            )

        messages, completion_metadata = build_webshop_action_completion_messages(
            base_messages=base_messages,
            history=history,
            task_description=task_description,
            step_count=turn - 1,
            current_step=turn,
            current_observation=observation,
            available_actions=available_actions,
            reference_next_observation=reference_next_observation,
            required_action=str(expected.get("action", "")),
            model_config=model_config,
            max_prompt_tokens=max_prompt_tokens,
            enable_state_compaction=False,
        )

        metadata.update(
            {
                "fast_prompt_mode": "action_completion",
                "action_completion_active": True,
                "action_completion_reference_cursor": int(self._reference_cursor),
                "action_completion_state_compacted": bool(
                    completion_metadata["state_compacted"]
                ),
                "action_completion_current_state_compaction_info": (
                    completion_metadata["current_state_compaction_info"]
                ),
                "action_completion_next_state_compaction_info": (
                    completion_metadata["next_state_compaction_info"]
                ),
                "action_completion_next_observation_truncated": bool(
                    completion_metadata["next_observation_truncated"]
                ),
                "action_completion_next_observation_tokens": completion_metadata[
                    "next_observation_tokens"
                ],
                "action_completion_future_steps_shown": int(
                    completion_metadata["future_steps_shown"]
                ),
                "action_completion_original_future_steps": int(
                    completion_metadata["original_future_steps"]
                ),
                "action_completion_dropped_future_steps": int(
                    completion_metadata["dropped_future_steps"]
                ),
                "action_completion_future_truncated": bool(
                    completion_metadata["future_truncated"]
                ),
                "action_completion_future_tokens": completion_metadata["future_tokens"],
                "action_completion_prompt_tokens": completion_metadata[
                    "prompt_tokens_estimate"
                ],
                "action_completion_prompt_over_budget": bool(
                    completion_metadata["prompt_over_budget"]
                ),
                "action_completion_dropped_history": int(
                    completion_metadata["dropped_history"]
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
        available_actions: Dict[str, Any],
        formatted_actions: str,
        model_config: Any,
        max_prompt_tokens: Optional[int],
    ) -> Dict[str, Any]:
        resolved = await super()._validate_or_retry_action_first_control(
            turn=turn,
            commit=commit,
            action=action,
            parse_failed=parse_failed,
            control_response_text=control_response_text,
            control_messages=control_messages,
            control_metadata=control_metadata,
            action_commit_kwargs=action_commit_kwargs,
            base_messages=base_messages,
            task_description=task_description,
            history=history,
            observation=observation,
            available_actions=available_actions,
            formatted_actions=formatted_actions,
            model_config=model_config,
            max_prompt_tokens=max_prompt_tokens,
        )
        if resolved["action_valid"] or not control_metadata.get(
            "action_completion_active", False
        ):
            return resolved
        if commit is None:
            return resolved

        invalid_response = await self.model.finish_action_first_chat_async(
            commit.stream_id
        )
        invalid_prompt_text = invalid_response.prompt_text or commit.prompt_text or ""
        invalid_response_text = (
            invalid_response.response_text or control_response_text or ""
        )
        invalid_error = str(resolved["error_msg"] or "")
        self._detach_reference("invalid_fast_action", turn)
        nap_messages, nap_metadata = (
            ActionFirstOpdWebshopWorkflow._build_action_first_control_messages(
                self,
                base_messages=base_messages,
                task_description=task_description,
                history=history,
                observation=observation,
                available_actions=formatted_actions,
                turn=turn,
                model_config=model_config,
                max_prompt_tokens=max_prompt_tokens,
            )
        )
        self._stage_log(
            "ACTION_COMPLETION_INVALID_RETRY_START",
            turn=turn,
            invalid_action=repr(action),
            error=repr(invalid_error),
        )
        retry_commit = await self.model.start_action_first_chat_async(
            nap_messages,
            assistant_prefix=self.assistant_prefix,
            action_end=self.action_end,
            **action_commit_kwargs,
        )
        retry_action = (retry_commit.action or "").strip()
        retry_parse_failed = bool(retry_commit.action_first_parse_failed)
        retry_valid, retry_error = validate_action(retry_action, available_actions)
        retry_metadata = dict(control_metadata)
        retry_metadata.update(nap_metadata)
        retry_metadata.update(
            {
                "fast_prompt_mode": "next_action_prediction_retry",
                "action_completion_invalid_retry_triggered": True,
                "action_completion_invalid_action": action,
                "action_completion_invalid_action_error": invalid_error,
                "action_completion_retry_action": retry_action,
                "action_completion_retry_action_valid": bool(retry_valid),
                "action_completion_retry_parse_failed": retry_parse_failed,
            }
        )
        self._invalid_action_retries[turn] = {
            "invalid_action": action,
            "invalid_error": invalid_error,
            "retry_action": retry_action,
            "retry_action_valid": bool(retry_valid),
        }
        self._stage_log(
            "ACTION_COMPLETION_INVALID_RETRY_DONE",
            turn=turn,
            retry_action=repr(retry_action),
            retry_valid=bool(retry_valid),
            retry_parse_failed=retry_parse_failed,
        )
        return {
            "commit": retry_commit,
            "action": retry_action,
            "parse_failed": retry_parse_failed,
            "control_response_text": retry_commit.control_response_text,
            "control_messages": nap_messages,
            "control_metadata": retry_metadata,
            "action_valid": bool(retry_valid),
            "error_msg": retry_error,
            "invalid_retry_artifacts": {
                "prompt_text": invalid_prompt_text,
                "response_text": invalid_response_text,
            },
        }

    def _after_action_first_transition(
        self,
        *,
        turn: int,
        observation_before: str,
        available_actions_before: Dict[str, Any],
        action: str,
        action_valid: bool,
        observation_after: str,
        done: bool,
    ) -> Dict[str, Any]:
        invalid_retry = getattr(self, "_invalid_action_retries", {}).pop(turn, None)
        active_before = bool(self._reference_active) or invalid_retry is not None
        exact_action_match = False
        next_state_match = False
        exact_state_match = False
        goal_equivalent_state_match = False
        goal_equivalent_target_asin = ""
        state_equivalent_action = False

        if invalid_retry is not None:
            exact_action_match = False
        elif active_before and self._reference_cursor < len(self._reference_trajectory):
            expected = self._reference_trajectory[self._reference_cursor]
            exact_action_match = _normalize_action(action) == _normalize_action(
                str(expected.get("action", ""))
            )
            expected_done = bool(expected.get("done_after", False))
            if not action_valid:
                self._detach_reference("invalid_fast_action", turn)
            elif bool(done) != expected_done:
                self._detach_reference("done_state_mismatch", turn)
            else:
                if done:
                    exact_state_match = (
                        _canonicalize_observation(observation_after)
                        == _canonicalize_observation(
                            str(expected.get("observation_after", ""))
                        )
                    )
                    next_state_match = exact_state_match
                elif self._reference_cursor + 1 >= len(self._reference_trajectory):
                    self._detach_reference("reference_trajectory_exhausted", turn)
                else:
                    actual_next_actions = self.env.get_available_actions()
                    self._next_available_actions_cache = actual_next_actions
                    expected_next = self._reference_trajectory[self._reference_cursor + 1]
                    exact_state_match = _states_match(
                        observation_after,
                        actual_next_actions,
                        str(expected.get("observation_after", "")),
                        expected_next.get("available_actions", ""),
                    )
                    if not exact_state_match:
                        goal_equivalent_target_asin = _goal_equivalent_search_target(
                            actual_action=action,
                            actual_next_available_actions=actual_next_actions,
                            expected_action=str(expected.get("action", "")),
                            expected_next_action=str(expected_next.get("action", "")),
                        )
                        goal_equivalent_state_match = bool(goal_equivalent_target_asin)
                    next_state_match = exact_state_match or goal_equivalent_state_match

                if next_state_match:
                    state_equivalent_action = not exact_action_match
                    self._reference_cursor += 1
                    self._goal_equivalent_reference_cursor = (
                        self._reference_cursor if goal_equivalent_state_match else None
                    )
                elif self._reference_active:
                    self._detach_reference("next_state_mismatch", turn)

        self._episode_terminal_reached = bool(
            getattr(self, "_episode_terminal_reached", False) or done
        )
        action_name, _ = _action_parts(action)
        first_step_attempt = bool(active_before and turn == 1)
        later_click_attempt = bool(active_before and turn > 1 and action_name == "click")
        transition_metadata = {
            "action_completion_active_before_transition": active_before,
            "action_completion_active_after_transition": bool(self._reference_active),
            "action_completion_reference_attempt": bool(active_before),
            "action_completion_reference_match": bool(active_before and next_state_match),
            "action_completion_first_step_attempt": first_step_attempt,
            "action_completion_first_step_match": bool(
                first_step_attempt and next_state_match
            ),
            "action_completion_later_click_attempt": later_click_attempt,
            "action_completion_later_click_match": bool(
                later_click_attempt and next_state_match
            ),
            "action_completion_fast_expert_exact_match": bool(exact_action_match),
            "action_completion_next_state_match": bool(next_state_match),
            "action_completion_exact_state_match": bool(exact_state_match),
            "action_completion_goal_equivalent_state_match": bool(
                goal_equivalent_state_match
            ),
            "action_completion_goal_equivalent_target_asin": (
                goal_equivalent_target_asin
            ),
            "action_completion_state_equivalent_action": bool(state_equivalent_action),
            "action_completion_reference_cursor_after": int(self._reference_cursor),
            "action_completion_detach_reason": self._reference_detach_reason,
            "action_completion_detach_turn": int(self._reference_detach_turn),
            "action_completion_invalid_retry_triggered": invalid_retry is not None,
            "action_completion_invalid_action": (
                "" if invalid_retry is None else invalid_retry["invalid_action"]
            ),
            "action_completion_invalid_action_error": (
                "" if invalid_retry is None else invalid_retry["invalid_error"]
            ),
            "action_completion_retry_action": (
                "" if invalid_retry is None else invalid_retry["retry_action"]
            ),
            "action_completion_retry_action_valid": (
                False
                if invalid_retry is None
                else bool(invalid_retry["retry_action_valid"])
            ),
        }
        self._stage_log(
            "ACTION_COMPLETION_TRANSITION",
            turn=turn,
            reference_attempt=transition_metadata[
                "action_completion_reference_attempt"
            ],
            reference_match=transition_metadata[
                "action_completion_reference_match"
            ],
            first_step_attempt=first_step_attempt,
            first_step_match=transition_metadata[
                "action_completion_first_step_match"
            ],
            later_click_attempt=later_click_attempt,
            later_click_match=transition_metadata[
                "action_completion_later_click_match"
            ],
            exact_action_match=bool(exact_action_match),
            invalid_retry=invalid_retry is not None,
            active_after=bool(self._reference_active),
            done=bool(done),
        )
        return transition_metadata

    def _after_action_first_episode(self) -> Dict[str, Any]:
        full_reference_trajectory = bool(
            getattr(self, "_reference_started_active", False)
            and getattr(self, "_episode_terminal_reached", False)
            and not getattr(self, "_reference_ever_detached", False)
            and self._reference_cursor >= len(self._reference_trajectory)
        )
        self._stage_log(
            "ACTION_COMPLETION_EPISODE",
            reference_started=getattr(self, "_reference_started_active", False),
            terminal_reached=getattr(self, "_episode_terminal_reached", False),
            full_reference_trajectory=full_reference_trajectory,
            reference_cursor=self._reference_cursor,
            reference_turns=len(self._reference_trajectory),
            detach_reason=repr(self._reference_detach_reason),
        )
        return {
            "action_completion_episode_summary": True,
            "action_completion_full_reference_trajectory": (
                full_reference_trajectory
            ),
        }
