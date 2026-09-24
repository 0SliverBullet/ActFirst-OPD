# -*- coding: utf-8 -*-
"""Action-first, reasoning-later OPD workflow for WebShop.

This shared rollout implements wo-ID and ActionCompletion ActFirst. Evaluation uses
``OPD_webshop_workflow`` so the reported benchmark protocol remains unchanged.
"""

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
from trinity.common.workflows.envs.TCOD.webshop.OPD_workflow import (
    OnPolicyDistillVerlAgentWebshopWorkflow,
)
from trinity.common.workflows.envs.TCOD.webshop.utils import (
    WEBSHOP_ACTION_FIRST_SYSTEM_PROMPT,
    WEBSHOP_ACTION_FIRST_TEMPLATE,
    WEBSHOP_ACTION_FIRST_TEMPLATE_NO_HIS,
    WEBSHOP_TEMPLATE,
    WEBSHOP_TEMPLATE_NO_HIS,
    build_webshop_turn_messages,
    _format_available_actions,
    _format_history,
    format_observation,
    reward_to_score,
    score_to_success,
    validate_action,
)


def _action_first_messages(
    *,
    base_messages: List[dict],
    task_description: str,
    history: List[str],
    observation: str,
    available_actions: str,
    turn: int,
    model_config,
    max_prompt_tokens,
    enable_state_compaction: bool = False,
) -> List[dict]:
    messages, _history_window_info = build_webshop_turn_messages(
        base_messages=base_messages,
        history=history,
        task_description=task_description,
        step_count=turn - 1,
        current_step=turn,
        current_observation=observation,
        available_actions=available_actions,
        model_config=model_config,
        max_prompt_tokens=max_prompt_tokens,
        enable_state_compaction=enable_state_compaction,
        template_no_his=WEBSHOP_ACTION_FIRST_TEMPLATE_NO_HIS,
        template=WEBSHOP_ACTION_FIRST_TEMPLATE,
    )
    return messages


@WORKFLOWS.register_module("action_first_opd_webshop_workflow")
class ActionFirstOpdWebshopWorkflow(OnPolicyDistillVerlAgentWebshopWorkflow):
    """WebShop OPD with early action commit and delayed Vanilla-style response."""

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
                "action_first_opd_webshop_workflow requires a vLLM rollout model "
                "because it depends on streaming generation."
            )
        self.assistant_prefix = task.workflow_args.get("assistant_prefix", "<action>")
        self.action_end = task.workflow_args.get("action_end", "</action>")

    def format_action_first_messages(self):
        return [{"role": "system", "content": WEBSHOP_ACTION_FIRST_SYSTEM_PROMPT}]

    def _prepare_action_first_episode(
        self,
        *,
        session_id: int,
        task_description: str,
        observation: str,
    ) -> None:
        """Initialize per-episode state for action completion."""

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
        messages = _action_first_messages(
            base_messages=base_messages,
            task_description=task_description,
            history=history,
            observation=observation,
            available_actions=available_actions,
            turn=turn,
            model_config=model_config,
            max_prompt_tokens=max_prompt_tokens,
            enable_state_compaction=False,
        )
        return messages, {}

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
        """Hook called after the committed action is applied to the environment."""

        return {}

    def _after_action_first_episode(self) -> Dict[str, Any]:
        """Hook called once after environment interaction finishes."""

        return {}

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
        """Validate the committed action and allow action completion to retry it."""

        action_valid, error_msg = validate_action(action, available_actions)
        return {
            "commit": commit,
            "action": action,
            "parse_failed": parse_failed,
            "control_response_text": control_response_text,
            "control_messages": control_messages,
            "control_metadata": control_metadata,
            "action_valid": bool(action_valid),
            "error_msg": error_msg,
            "invalid_retry_artifacts": None,
        }

    def _available_actions_for_turn(self) -> Dict[str, Any]:
        """Reuse actions already parsed while validating the previous state."""

        cached = getattr(self, "_next_available_actions_cache", None)
        self._next_available_actions_cache = None
        if cached is not None:
            return cached
        return self.env.get_available_actions()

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
        task = f"task_id={getattr(self.task, 'task_id', None)} session={self.task_desc}"
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        try:
            os.makedirs(os.path.dirname(progress_log), exist_ok=True)
            with open(progress_log, "a", encoding="utf-8") as f:
                f.write(f"{timestamp} WORKFLOW_STAGE stage={stage} {task} {' '.join(formatted)}\n")
        except Exception:
            pass

    def _save_action_first_turn_artifacts(
        self,
        *,
        turn: int,
        run_id: int,
        pending: Dict[str, Any],
        response: Experience,
        fast_prompt_text: str,
        fast_response_text: str,
    ) -> None:
        artifact_root = os.environ.get("CAUSAL_OPD_ACTION_FIRST_ARTIFACT_DIR")
        if not artifact_root:
            return
        task_index = getattr(self.task, "index", None)
        if isinstance(task_index, dict):
            task_index = task_index.get("index", task_index)
        task_dir = os.path.join(
            artifact_root,
            f"task_{task_index}_session_{self.task_desc}_run_{run_id}",
        )
        metadata = {
            "turn": turn,
            "committed_action": pending.get("committed_action"),
            "control_source": pending.get("control_source"),
            "delayed_action": response.info.get("delayed_reasoning_generated_action"),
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
            invalid_retry_artifacts = pending.get("invalid_retry_artifacts")
            if isinstance(invalid_retry_artifacts, dict):
                artifacts.update(
                    {
                        f"turn{turn:02d}.fast.invalid_action_completion.prompt.txt": (
                            invalid_retry_artifacts.get("prompt_text") or ""
                        ),
                        f"turn{turn:02d}.fast.invalid_action_completion.response.txt": (
                            invalid_retry_artifacts.get("response_text") or ""
                        ),
                    }
                )
            for filename, content in artifacts.items():
                with open(os.path.join(task_dir, filename), "w", encoding="utf-8") as f:
                    f.write(content)
            with open(
                os.path.join(task_dir, f"turn{turn:02d}.metadata.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)
                f.write("\n")
        except Exception:
            pass

    def _build_delayed_reasoning_messages(
        self,
        *,
        base_memory: List[dict],
        task_description: str,
        history: List[str],
        observation: str,
        available_actions: str,
        turn: int,
    ) -> List[dict]:
        max_prompt_tokens = getattr(getattr(self.model, "config", None), "max_prompt_tokens", None)
        messages, _history_window_info = build_webshop_turn_messages(
            base_messages=base_memory,
            history=history,
            task_description=task_description,
            step_count=turn - 1,
            current_step=turn,
            current_observation=observation,
            available_actions=available_actions,
            model_config=getattr(self.model, "config", None),
            max_prompt_tokens=max_prompt_tokens,
            enable_state_compaction=False,
            template_no_his=WEBSHOP_TEMPLATE_NO_HIS,
            template=WEBSHOP_TEMPLATE,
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
        responses = await self.model.chat_async(messages, **kwargs)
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
    async def _run_episode(self, session_id: int, run_id: int) -> List[Experience]:
        episode_start = time.time()
        self.env.reset(session=session_id)
        observation = self.env.observation
        self._env_done = False
        self._env_rounds = 0
        self._final_reward = 0.0
        self._score = 0.0
        self._next_available_actions_cache = None

        from trinity.common.workflows.envs.TCOD.webshop.utils import _extract_task_description

        task_description = _extract_task_description(observation)
        self._prepare_action_first_episode(
            session_id=session_id,
            task_description=task_description,
            observation=observation,
        )
        history: List[str] = []
        action_first_base_messages = self.format_action_first_messages()
        max_prompt_tokens = getattr(getattr(self.model, "config", None), "max_prompt_tokens", None)
        pending_turns = []
        self._stage_log(
            "ACTION_FIRST_CONTROL_SOURCE",
            source="student_fast_action",
        )

        kwargs = {**self.rollout_args_for_run(run_id), "n": 1}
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
            available_actions = self._available_actions_for_turn()
            formatted_observation = format_observation(observation)
            formatted_actions = _format_available_actions(available_actions)

            control_max_prompt_tokens = (
                max_prompt_tokens - 8
                if isinstance(max_prompt_tokens, int) and max_prompt_tokens > 8
                else max_prompt_tokens
            )
            control_messages, control_metadata = self._build_action_first_control_messages(
                base_messages=action_first_base_messages,
                task_description=task_description,
                history=history,
                observation=formatted_observation,
                available_actions=formatted_actions,
                turn=r + 1,
                model_config=getattr(self.model, "config", None),
                max_prompt_tokens=control_max_prompt_tokens,
            )

            self._stage_log("ACTION_COMMIT_START", turn=r + 1, messages=len(control_messages))
            commit = await self.model.start_action_first_chat_async(
                control_messages,
                assistant_prefix=self.assistant_prefix,
                action_end=self.action_end,
                **action_commit_kwargs,
            )
            action = (commit.action or "").strip()
            parse_failed = commit.action_first_parse_failed
            control_response_text = commit.control_response_text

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
                available_actions=dict(available_actions),
                formatted_actions=formatted_actions,
                model_config=getattr(self.model, "config", None),
                max_prompt_tokens=control_max_prompt_tokens,
            )
            commit = resolved_control["commit"]
            action = resolved_control["action"]
            parse_failed = resolved_control["parse_failed"]
            control_response_text = resolved_control["control_response_text"]
            control_messages = resolved_control["control_messages"]
            control_metadata = resolved_control["control_metadata"]
            action_valid = resolved_control["action_valid"]
            error_msg = resolved_control["error_msg"]

            history_before_action = list(history)
            delayed_messages = self._build_delayed_reasoning_messages(
                base_memory=self.format_messages(),
                task_description=task_description,
                history=history_before_action,
                observation=formatted_observation,
                available_actions=formatted_actions,
                turn=r + 1,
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
                "committed_action": action,
                "control_response_text": control_response_text,
                "action_first_parse_failed": parse_failed,
                "control_source": "student_fast_action",
                "available_actions": dict(available_actions),
                "control_metadata": dict(control_metadata),
                "invalid_retry_artifacts": resolved_control.get(
                    "invalid_retry_artifacts"
                ),
                "delayed_reasoning_task": delayed_task,
            }
            pending_turns.append(pending_turn)
            history.append(_format_history(formatted_observation, r + 1, action))
            if action_valid:
                observation, reward, done, _ = self.env.step(action)
            else:
                observation = error_msg
                reward = 0.0
                done = False
            transition_metadata = self._after_action_first_transition(
                turn=r + 1,
                observation_before=formatted_observation,
                available_actions_before=dict(available_actions),
                action=action,
                action_valid=bool(action_valid),
                observation_after=format_observation(observation),
                done=bool(done),
            )
            pending_turn["control_metadata"].update(transition_metadata)
            if done:
                self._env_rounds = r + 1
                self._final_reward = float(reward)
                self._score = reward_to_score(self._final_reward)
                self._env_done = score_to_success(self._score)
                break
            if transition_metadata.get("terminate_episode", False):
                self._env_rounds = r + 1
                self._final_reward = 0.0
                self._score = 0.0
                self._env_done = False
                self._stage_log(
                    "ACTION_FIRST_EARLY_STOP_WORKFLOW",
                    turn=r + 1,
                    reason=repr(transition_metadata.get("terminate_reason", "")),
                )
                break
        else:
            self._env_rounds = self.max_env_steps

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
            first_stage_response = await self.model.finish_action_first_chat_async(
                pending["stream_id"]
            )
            first_stage_response_text = first_stage_response.response_text
            first_stage_finish_reason = first_stage_response.info.get("finish_reason")
            first_stage_generated_suffix_tokens = first_stage_response.info.get(
                "generated_suffix_tokens"
            )
            forced_prefix_token_count = (
                first_stage_response.info.get("forced_prefix_token_count") or 0
            )
            fast_prompt_text = first_stage_response.prompt_text or commit.prompt_text or ""
            response = await pending["delayed_reasoning_task"]
            if response.logprobs is None:
                raise RuntimeError(
                    "ActionFirstOpdWebshopWorkflow requires student model to return logprobs."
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
                    "reasoning_overlap_latency": max(
                        0.0, full_response_latency - action_commit_latency
                    ),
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
                }
            )
            for key, value in pending.get("control_metadata", {}).items():
                response.info[key] = value
                if isinstance(value, bool):
                    response.metrics[key] = float(value)
                elif isinstance(value, (int, float)):
                    response.metrics[key] = float(value)
            self._save_action_first_turn_artifacts(
                turn=int(pending["turn"]),
                run_id=run_id,
                pending=pending,
                response=response,
                fast_prompt_text=fast_prompt_text,
                fast_response_text=first_stage_response_text,
            )
            generated_action = response.info.get("delayed_reasoning_generated_action", "")
            committed_action = pending.get("committed_action", "")
            response.info.update(
                {
                    "action_consistency_committed_action": committed_action,
                    "action_consistency_deliberative_action": generated_action,
                    "action_consistency_action_match": bool(generated_action)
                    and generated_action == committed_action,
                }
            )
            response.metrics["action_consistency_action_match"] = float(
                response.info["action_consistency_action_match"]
            )
            turn_responses.append(response)

        per_turn_kl_sums: List[float] = []
        for i, response in enumerate(turn_responses):
            if response.metrics is None:
                response.metrics = {}
            response.reward = self.compute_reward(response)
            response.eid.run = run_id
            response.eid.step = i
            if self.teacher_model is not None:
                teacher_logprobs = await self.teacher_model.logprobs_async(
                    tokens=response.tokens.tolist(),
                    temperature=self.temperature,
                )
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
            last_response.metrics["score"] = self._score
            last_response.metrics["kl_divergence"] = sum(per_turn_kl_sums)
            last_response.metrics["session_id"] = float(session_id)
        self._stage_log(
            "ACTION_FIRST_EPISODE_RETURN",
            turns=len(turn_responses),
            env_done=self._env_done,
            env_rounds=self._env_rounds,
            elapsed=f"{time.time() - episode_start:.3f}s",
        )
        return turn_responses
