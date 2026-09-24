# -*- coding: utf-8 -*-
"""Action-first, reasoning-later OPD workflow for ScienceWorld."""

import asyncio
import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from trinity.common.experience import Experience
from trinity.common.models.model import ModelWrapper
from trinity.common.models.action_first import (
    action_first_generation_scope,
    create_action_first_task,
)
from trinity.common.workflows import WORKFLOWS, Task
from trinity.common.workflows.envs.TCOD.scienceworld.OPD_workflow import (
    OnPolicyDistillVerlAgentScienceworldWorkflow,
)
from trinity.common.workflows.envs.TCOD.scienceworld.utils import (
    SCIWORLD_ACTION_FIRST_SYSTEM_PROMPT,
    SCIWORLD_ACTION_FIRST_TEMPLATE,
    SCIWORLD_ACTION_FIRST_TEMPLATE_NO_HIS,
    SCIWORLD_TEMPLATE,
    SCIWORLD_TEMPLATE_NO_HIS,
    _format_compact_action_items,
    _format_admissible_actions,
    _format_history,
    _get_admissible_commands,
    _get_compact_action_info,
    build_scienceworld_turn_messages,
    format_observation,
    normalize_score,
    score_to_success,
)


@WORKFLOWS.register_module("action_first_opd_scienceworld_workflow")
class ActionFirstOpdScienceworldWorkflow(OnPolicyDistillVerlAgentScienceworldWorkflow):
    """ScienceWorld OPD with early action commit and delayed Vanilla-style response."""

    def __init__(
        self,
        *,
        task: Task,
        model: ModelWrapper,
        auxiliary_models: Optional[List[ModelWrapper]] = None,
    ):
        super().__init__(task=task, model=model, auxiliary_models=auxiliary_models)
        if not self.model.engine_type.startswith("vllm"):
            raise RuntimeError(
                "action_first_opd_scienceworld_workflow requires a vLLM rollout model "
                "because it depends on streaming generation."
            )
        self.assistant_prefix = task.workflow_args.get("assistant_prefix", "<action>")
        self.action_end = task.workflow_args.get("action_end", "</action>")

    def format_action_first_messages(self):
        return [{"role": "system", "content": SCIWORLD_ACTION_FIRST_SYSTEM_PROMPT}]

    def _stage_log(self, stage: str, **fields) -> None:
        progress_log = os.environ.get("CAUSAL_OPD_PROGRESS_LOG")
        if not progress_log:
            return
        formatted = []
        for key, value in fields.items():
            text = str(value).replace("\n", "\\n")
            if len(text) > 300:
                text = text[:297] + "..."
            formatted.append(f"{key}={text}")
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        try:
            os.makedirs(os.path.dirname(progress_log), exist_ok=True)
            with open(progress_log, "a", encoding="utf-8") as f:
                f.write(f"{timestamp} WORKFLOW_STAGE stage={stage} task_id={getattr(self.task, 'task_id', None)} {' '.join(formatted)}\n")
        except Exception:
            pass

    def _save_action_first_turn_artifacts(
        self,
        *,
        turn: int,
        pending: Dict[str, Any],
        response: Experience,
        fast_prompt_text: str,
        fast_response_text: str,
    ) -> None:
        artifact_root = os.environ.get("CAUSAL_OPD_ACTION_FIRST_ARTIFACT_DIR")
        if not artifact_root:
            return
        task_key = str(
            (self.raw_task if isinstance(self.raw_task, dict) else {}).get(
                "task_desc", self.task_desc
            )
        )
        task_hash = hashlib.sha1(task_key.encode("utf-8")).hexdigest()[:12]
        task_dir = os.path.join(artifact_root, f"task_{task_hash}")
        metadata = {
            "turn": turn,
            "task_desc": task_key,
            "committed_action": pending.get("committed_action"),
            "control_source": pending.get("control_source"),
            "delayed_action": response.info.get(
                "delayed_reasoning_generated_action"
            ),
            **pending.get("control_metadata", {}),
        }
        try:
            os.makedirs(task_dir, exist_ok=True)
            artifacts = {
                f"turn{turn:02d}.fast.prompt.txt": fast_prompt_text,
                f"turn{turn:02d}.fast.response.txt": fast_response_text,
                f"turn{turn:02d}.delayed.prompt.txt": response.prompt_text or "",
                f"turn{turn:02d}.delayed.response.txt": response.response_text or "",
            }
            invalid = pending.get("invalid_retry_artifacts")
            if isinstance(invalid, dict):
                artifacts.update(
                    {
                        f"turn{turn:02d}.fast.invalid_completion.prompt.txt": (
                            invalid.get("prompt_text") or ""
                        ),
                        f"turn{turn:02d}.fast.invalid_completion.response.txt": (
                            invalid.get("response_text") or ""
                        ),
                    }
                )
            for filename, content in artifacts.items():
                with open(
                    os.path.join(task_dir, filename), "w", encoding="utf-8"
                ) as stream:
                    stream.write(content)
            with open(
                os.path.join(task_dir, f"turn{turn:02d}.metadata.json"),
                "w",
                encoding="utf-8",
            ) as stream:
                json.dump(metadata, stream, ensure_ascii=False, indent=2, default=str)
                stream.write("\n")
        except Exception:
            pass

    def _prepare_action_first_episode(
        self,
        *,
        env: Any,
        task_description: str,
        observation: str,
        info: Dict[str, Any],
    ) -> None:
        """Hook for workflows that maintain per-episode control state."""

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
        messages, history_info = build_scienceworld_turn_messages(
            base_messages=base_messages,
            history=history,
            task_description=task_description,
            step_count=turn - 1,
            current_step=turn,
            current_observation=observation,
            admissible_actions=admissible_actions,
            action_templates=action_templates,
            objects=objects,
            model_config=model_config,
            max_prompt_tokens=max_prompt_tokens,
            template_no_his=SCIWORLD_ACTION_FIRST_TEMPLATE_NO_HIS,
            template=SCIWORLD_ACTION_FIRST_TEMPLATE,
        )
        return messages, {
            "fast_prompt_mode": "next_action_prediction",
            "fast_prompt_history_dropped": int(
                history_info.get("history_dropped", 0)
            ),
            "fast_prompt_tokens": history_info.get("prompt_tokens_estimate"),
        }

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
        """Allow action completion to retry a fast action before env.step()."""

        return {
            "commit": commit,
            "action": action,
            "parse_failed": parse_failed,
            "control_response_text": control_response_text,
            "control_messages": control_messages,
            "control_metadata": control_metadata,
            "action_valid": True,
            "invalid_retry_artifacts": None,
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
        """Hook called after the committed action is applied to ScienceWorld."""

        return {}

    def _after_action_first_episode(self) -> Dict[str, Any]:
        """Hook called once after environment interaction finishes."""

        return {}

    def _build_delayed_reasoning_messages(
        self,
        *,
        base_memory: List[dict],
        task_description: str,
        history: List[str],
        observation: str,
        admissible_actions: str,
        action_templates: str,
        objects: str,
        turn: int,
        model_config,
        max_prompt_tokens,
    ) -> List[dict]:
        messages, _history_window_info = build_scienceworld_turn_messages(
            base_messages=base_memory,
            history=history,
            task_description=task_description,
            step_count=turn - 1,
            current_step=turn,
            current_observation=observation,
            admissible_actions=admissible_actions,
            action_templates=action_templates,
            objects=objects,
            model_config=model_config,
            max_prompt_tokens=max_prompt_tokens,
            template_no_his=SCIWORLD_TEMPLATE_NO_HIS,
            template=SCIWORLD_TEMPLATE,
        )
        return messages

    async def _generate_delayed_reasoning_response(
        self,
        *,
        turn: int,
        messages: List[dict],
        action: str,
        kwargs: dict,
    ) -> Experience:
        start = time.time()
        responses = await self._chat_with_timeout(
            self.model, messages, kwargs, label=f"delayed_turn_{turn}"
        )
        response = responses[0]
        response_text = response.response_text or ""
        generated_action = self._extract_generated_action(response_text)
        has_think = bool(re.search(r"<think>\s*.+?\s*</think>", response_text, re.S))
        action_match = generated_action == action
        if response.metrics is None:
            response.metrics = {}
        response.metrics.update(
            {
                "delayed_reasoning_latency": time.time() - start,
                "delayed_reasoning_action_match": float(action_match),
                "delayed_reasoning_has_think": float(has_think),
            }
        )
        response.info.update(
            {
                "delayed_reasoning_action": action,
                "delayed_reasoning_generated_action": generated_action,
                "delayed_reasoning_action_match": action_match,
                "delayed_reasoning_has_think": has_think,
                "delayed_reasoning_latency": time.time() - start,
            }
        )
        self._stage_log(
            "DELAYED_REASONING_DONE",
            turn=turn,
            elapsed=f"{time.time() - start:.3f}s",
            action_match=action_match,
            has_think=has_think,
            generated_action=repr(generated_action),
        )
        return response

    @staticmethod
    def _extract_generated_action(response_text: str) -> str:
        match = re.search(r"<action>(.*?)</action>", response_text or "", re.S)
        return match.group(1).strip() if match else ""

    @action_first_generation_scope
    async def _run_episode(self, env) -> List[Experience]:
        episode_start = time.time()
        try:
            observation, info, task_description = await self._reset_env_with_timeout(env)
        except (asyncio.TimeoutError, TimeoutError):
            return []
        self._env_done = False
        self._env_rounds = 0
        self._final_reward = 0.0
        self._score = 0.0
        self._env_success = False
        self._prepare_action_first_episode(
            env=env,
            task_description=task_description,
            observation=format_observation(observation),
            info=dict(info),
        )
        history: List[str] = []
        action_first_base_messages = self.format_action_first_messages()
        pending_turns = []
        best_score = info.get("score", 0)
        self._stage_log(
            "ACTION_FIRST_CONTROL_SOURCE",
            source="student_fast_action",
        )
        max_prompt_tokens = getattr(
            getattr(self.model, "config", None),
            "max_prompt_tokens",
            None,
        )

        kwargs = {**self.rollout_args, "n": 1}
        if kwargs.get("logprobs") is None:
            kwargs["logprobs"] = 0
        action_commit_kwargs = dict(kwargs)
        existing_stop = action_commit_kwargs.get("stop")
        if existing_stop is None:
            action_commit_kwargs["stop"] = [self.action_end]
        elif isinstance(existing_stop, str):
            action_commit_kwargs["stop"] = [existing_stop, self.action_end]
        elif self.action_end not in existing_stop:
            action_commit_kwargs["stop"] = list(existing_stop) + [self.action_end]
        action_commit_kwargs["include_stop_str_in_output"] = True

        for r in range(self.max_env_steps):
            if time.time() - episode_start > self.scienceworld_episode_timeout_seconds:
                self._stage_log(
                    "SCIENCEWORLD_EPISODE_TIMEOUT",
                    turn=r + 1,
                    timeout_seconds=self.scienceworld_episode_timeout_seconds,
                    elapsed=f"{time.time() - episode_start:.3f}s",
                )
                self._env_rounds = r
                break
            formatted_observation = format_observation(observation)
            admissible_commands = _get_admissible_commands(info)
            reformatted_actions = _format_admissible_actions(info)
            action_templates, objects = _get_compact_action_info(env)
            reformatted_action_templates = _format_compact_action_items(action_templates)
            reformatted_objects = _format_compact_action_items(objects)

            control_messages: List[dict] = []
            control_metadata: Dict[str, Any] = {}
            control_max_prompt_tokens = (
                max_prompt_tokens - 8
                if isinstance(max_prompt_tokens, int) and max_prompt_tokens > 8
                else max_prompt_tokens
            )
            control_messages, control_metadata = self._build_action_first_control_messages(
                base_messages=action_first_base_messages,
                history=history,
                task_description=task_description,
                observation=formatted_observation,
                valid_actions=list(admissible_commands),
                admissible_actions=reformatted_actions,
                action_templates=reformatted_action_templates,
                objects=reformatted_objects,
                turn=r + 1,
                model_config=getattr(self.model, "config", None),
                max_prompt_tokens=control_max_prompt_tokens,
            )

            self._stage_log(
                "ACTION_COMMIT_START",
                turn=r + 1,
                messages=len(control_messages),
                control_stage="student_fast_action",
                generate_fast_action=True,
            )
            try:
                commit = await asyncio.wait_for(
                    self.model.start_action_first_chat_async(
                        control_messages,
                        assistant_prefix=self.assistant_prefix,
                        action_end=self.action_end,
                        **action_commit_kwargs,
                    ),
                    timeout=self.scienceworld_model_timeout_seconds,
                )
            except (asyncio.TimeoutError, TimeoutError):
                self._stage_log(
                    "SCIENCEWORLD_ACTION_COMMIT_TIMEOUT",
                    turn=r + 1,
                    timeout_seconds=self.scienceworld_model_timeout_seconds,
                )
                self._env_rounds = r
                break
            fast_action = (commit.action or "").strip()
            action = fast_action
            control_response_text = commit.control_response_text
            parse_failed = commit.action_first_parse_failed
            self._stage_log(
                "ACTION_COMMIT_DONE",
                turn=r + 1,
                action=repr(action),
                elapsed=f"{commit.action_commit_latency:.3f}s",
                parse_failed=parse_failed,
                control_source="student_fast_action",
            )

            resolved_control = await self._validate_or_retry_action_first_control(
                turn=r + 1,
                commit=commit,
                action=action,
                parse_failed=parse_failed,
                control_response_text=control_response_text,
                control_messages=control_messages,
                control_metadata=control_metadata,
                action_commit_kwargs=action_commit_kwargs,
                base_messages=action_first_base_messages,
                task_description=task_description,
                history=history,
                observation=formatted_observation,
                valid_actions=list(admissible_commands),
                admissible_actions=reformatted_actions,
                action_templates=reformatted_action_templates,
                objects=reformatted_objects,
                model_config=getattr(self.model, "config", None),
                max_prompt_tokens=control_max_prompt_tokens,
            )
            commit = resolved_control["commit"]
            action = resolved_control["action"]
            parse_failed = resolved_control["parse_failed"]
            control_response_text = resolved_control["control_response_text"]
            control_messages = resolved_control["control_messages"]
            control_metadata = resolved_control["control_metadata"]
            action_valid = bool(resolved_control["action_valid"])
            invalid_retry_artifacts = resolved_control.get(
                "invalid_retry_artifacts"
            )

            history_before_action = list(history)
            delayed_messages = self._build_delayed_reasoning_messages(
                base_memory=self.format_messages(),
                task_description=task_description,
                history=history_before_action,
                observation=formatted_observation,
                admissible_actions=reformatted_actions,
                action_templates=reformatted_action_templates,
                objects=reformatted_objects,
                turn=r + 1,
                model_config=getattr(self.model, "config", None),
                max_prompt_tokens=max_prompt_tokens,
            )
            delayed_task = create_action_first_task(
                self._generate_delayed_reasoning_response(
                    turn=r + 1,
                    messages=delayed_messages,
                    action=action,
                    kwargs=dict(kwargs),
                )
            )
            control_metadata.update(
                {
                    "delayed_prompt_mode": "next_action_prediction",
                    "delayed_generation_deferred": False,
                }
            )
            pending_turn = {
                "turn": r + 1,
                "stream_id": commit.stream_id,
                "commit": commit,
                "fast_action": (commit.action or "").strip(),
                "committed_action": action,
                "control_response_text": control_response_text,
                "action_first_parse_failed": parse_failed,
                "control_source": "student_fast_action",
                "delayed_reasoning_task": delayed_task,
                "admissible_actions": list(admissible_commands),
                "control_metadata": dict(control_metadata),
                "invalid_retry_artifacts": invalid_retry_artifacts,
            }
            pending_turns.append(pending_turn)
            history.append(_format_history(formatted_observation, r + 1, action))
            try:
                observation, reward, done, info = await self._step_env_with_timeout(
                    env, action
                )
            except (asyncio.TimeoutError, TimeoutError):
                self._env_rounds = r + 1
                break
            transition_metadata = self._after_action_first_transition(
                env=env,
                turn=r + 1,
                observation_before=formatted_observation,
                valid_actions_before=list(admissible_commands),
                action=action,
                action_valid=action_valid,
                observation_after=format_observation(observation),
                info_after=dict(info),
                done=bool(done),
            )
            pending_turn["control_metadata"].update(transition_metadata)
            best_score = max(best_score, info.get("score", best_score + reward))
            if done:
                self._env_done = True
                self._env_rounds = r + 1
                break
            if transition_metadata.get("terminate_episode", False):
                self._env_done = False
                self._env_rounds = r + 1
                self._stage_log(
                    "ACTION_FIRST_EARLY_STOP_WORKFLOW",
                    turn=r + 1,
                    reason=repr(transition_metadata.get("terminate_reason", "")),
                )
                break
        else:
            self._env_rounds = self.max_env_steps

        self._score = normalize_score(best_score)
        self._env_success = score_to_success(self._score)
        self._final_reward = self._score / 100.0
        episode_metadata = self._after_action_first_episode()
        if pending_turns and episode_metadata:
            pending_turns[-1]["control_metadata"].update(episode_metadata)

        turn_responses: List[Experience] = []
        for pending in pending_turns:
            commit = pending["commit"]
            first_stage_response_text = pending.get("control_response_text") or ""
            first_stage_finish_reason = None
            first_stage_generated_suffix_tokens = 0
            forced_prefix_token_count = 0
            try:
                first_stage_response = await asyncio.wait_for(
                    self.model.finish_action_first_chat_async(pending["stream_id"]),
                    timeout=self.scienceworld_model_timeout_seconds,
                )
                first_stage_response_text = first_stage_response.response_text
                first_stage_finish_reason = first_stage_response.info.get("finish_reason")
                first_stage_generated_suffix_tokens = first_stage_response.info.get(
                    "generated_suffix_tokens"
                )
                forced_prefix_token_count = (
                    first_stage_response.info.get("forced_prefix_token_count") or 0
                )
                fast_prompt_text = (
                    first_stage_response.prompt_text or commit.prompt_text or ""
                )
                response = await asyncio.wait_for(
                    pending["delayed_reasoning_task"],
                    timeout=self.scienceworld_model_timeout_seconds,
                )
            except (asyncio.TimeoutError, TimeoutError):
                self._stage_log(
                    "SCIENCEWORLD_ACTION_FIRST_FINISH_TIMEOUT",
                    turn=pending["turn"],
                    timeout_seconds=self.scienceworld_model_timeout_seconds,
                )
                continue
            if response.logprobs is None:
                raise RuntimeError(
                    "ActionFirstOpdScienceworldWorkflow requires student model to return logprobs."
                )
            if response.metrics is None:
                response.metrics = {}
            action_commit_latency = float(
                commit.action_commit_latency or 0.0
            )
            full_response_latency = float(response.info.get("delayed_reasoning_latency") or 0.0)
            response.metrics.update(
                {
                    "action_commit_latency": action_commit_latency,
                    "full_response_latency": full_response_latency,
                    "reasoning_overlap_latency": max(0.0, full_response_latency - action_commit_latency),
                    "action_first_parse_failed": float(bool(pending.get("action_first_parse_failed"))),
                    "forced_prefix_token_count": float(forced_prefix_token_count),
                    "generated_suffix_tokens": float(len(response.logprobs)),
                }
            )
            response.info.update(
                {
                    "action_first_stream_id": pending["stream_id"],
                    "control_response_text": pending.get("control_response_text"),
                    "first_stage_response_text": first_stage_response_text,
                    "first_stage_finish_reason": first_stage_finish_reason,
                    "first_stage_generated_suffix_tokens": first_stage_generated_suffix_tokens,
                    "action_first_parse_failed": pending.get("action_first_parse_failed"),
                    "action_first_control_source": pending.get("control_source"),
                    "action_first_fast_action": pending.get("fast_action", ""),
                }
            )
            for key, value in pending.get("control_metadata", {}).items():
                response.info[key] = value
                if isinstance(value, bool):
                    response.metrics[key] = float(value)
                elif isinstance(value, (int, float)):
                    response.metrics[key] = float(value)
            invalid_retry_artifacts = pending.get("invalid_retry_artifacts")
            if isinstance(invalid_retry_artifacts, dict):
                response.info["action_completion_invalid_retry_artifacts"] = (
                    invalid_retry_artifacts
                )
            self._save_action_first_turn_artifacts(
                turn=int(pending["turn"]),
                pending=pending,
                response=response,
                fast_prompt_text=fast_prompt_text,
                fast_response_text=first_stage_response_text,
            )
            turn_responses.append(response)

        per_turn_kl_sums: List[float] = []
        for i, response in enumerate(turn_responses):
            if response.metrics is None:
                response.metrics = {}
            response.reward = self.compute_reward(response)
            response.eid.run = getattr(self, "run_id_base", 0)
            response.eid.step = i
            if self.teacher_model is not None:
                tokens = response.tokens.tolist()
                try:
                    teacher_logprobs = await self._logprobs_with_timeout(
                        self.teacher_model,
                        tokens=tokens,
                        temperature=self.temperature,
                        label=f"teacher_turn_{i + 1}",
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    turn_responses = turn_responses[:i]
                    break
                resp_start = response.prompt_length - 1
                teacher_resp_logprobs = teacher_logprobs[resp_start:]
                student_resp_logprobs = response.logprobs
                assert len(teacher_resp_logprobs) == len(student_resp_logprobs), (
                    f"Length mismatch: teacher_logprobs={len(teacher_resp_logprobs)}, "
                    f"student_logprobs={len(student_resp_logprobs)}. "
                    f"tokens={len(response.tokens)}, prompt_length={response.prompt_length}"
                )
                response.teacher_logprobs = teacher_resp_logprobs
                per_turn_kl_sums.append((student_resp_logprobs - teacher_resp_logprobs).sum().item())

        if turn_responses:
            last_response = turn_responses[-1]
            if last_response.metrics is None:
                last_response.metrics = {}
            last_response.metrics["env_rounds"] = self._env_rounds
            last_response.metrics["env_done"] = 1.0 if self._env_done else 0.0
            last_response.metrics["env_success"] = 1.0 if self._env_success else 0.0
            last_response.metrics["score"] = self._score
            last_response.metrics["kl_divergence"] = sum(per_turn_kl_sums)
        self._stage_log(
            "ACTION_FIRST_EPISODE_RETURN",
            turns=len(turn_responses),
            env_done=self._env_done,
            env_rounds=self._env_rounds,
            score=self._score,
            elapsed=f"{time.time() - episode_start:.3f}s",
        )
        return turn_responses
