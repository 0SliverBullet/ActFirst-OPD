# -*- coding: utf-8 -*-
"""On-Policy Distillation (OPD) workflow for WebShop."""

import json
import os
import time
from dataclasses import asdict
from typing import List, Optional

from trinity.common.experience import Experience
from trinity.common.models.model import ModelWrapper
from trinity.common.workflows import WORKFLOWS, Task, Workflow
from trinity.common.workflows.envs.TCOD.agent_memory import response_text_for_memory

from trinity.common.workflows.envs.TCOD.webshop.utils import (
    WEBSHOP_SYSTEM_PROMPT,
    WEBSHOP_TEMPLATE,
    WEBSHOP_TEMPLATE_NO_HIS,
    build_webshop_turn_messages,
    _create_webshop_env,
    _extract_task_description,
    _format_available_actions,
    _format_history,
    format_observation,
    parse_action,
    reward_to_score,
    score_to_success,
    validate_action,
)

@WORKFLOWS.register_module("OPD_webshop_workflow")
class OnPolicyDistillVerlAgentWebshopWorkflow(Workflow):
    """On-policy distillation workflow for WebShop."""

    is_async: bool = True
    can_reset: bool = True
    can_repeat: bool = True

    def __init__(
        self,
        *,
        task: Task,
        model: ModelWrapper,
        auxiliary_models: Optional[List[ModelWrapper]] = None,
    ):
        super().__init__(
            task=task,
            model=model,
            auxiliary_models=auxiliary_models,
        )
        self.reset(task)

        self.teacher_model = (
            self.auxiliary_model_wrappers[0] if self.auxiliary_model_wrappers else None
        )
        if self.teacher_model is None and not task.is_eval:
            raise ValueError(
                "On-policy distillation training requires at least one auxiliary "
                "model as teacher. Eval-only base-model benchmarking can omit it."
            )

        self.temperature = task.workflow_args.get("temperature", 1.0)
        self.max_env_steps = task.workflow_args.get("max_env_steps", 15)
        self.episode_action_log_path = task.workflow_args.get(
            "episode_action_log_path"
        )
        self.episode_action_log_source = task.workflow_args.get(
            "episode_action_log_source", "unknown"
        )
        self.env = _create_webshop_env()

    def reset(self, task: Task):
        self.task = task
        self.format_args = task.format_args
        self.raw_task = task.raw_task
        self.task_desc = task.task_desc or "0"
        self.is_eval = task.is_eval
        self.repeat_times = task.repeat_times or 1

    def set_repeat_times(self, repeat_times, run_id_base):
        self.repeat_times = repeat_times
        self.task.rollout_args.n = repeat_times
        self.run_id_base = run_id_base

    def compute_reward(self, response: Experience) -> float:
        return getattr(self, "_final_reward", 0.0)

    @property
    def rollout_args(self):
        return asdict(self.task.rollout_args)

    def rollout_args_for_run(self, run_id: int):
        kwargs = self.rollout_args
        if kwargs.get("seed") is not None:
            kwargs["seed"] = kwargs["seed"] + run_id
        return kwargs

    def format_messages(self):
        return [{"role": "system", "content": WEBSHOP_SYSTEM_PROMPT}]

    def _save_turn_artifacts(self, turn: int, response: Experience) -> None:
        artifact_root = os.environ.get("CAUSAL_OPD_TURN_ARTIFACT_DIR")
        if not artifact_root:
            return
        task_index = getattr(self.task, "index", None)
        if isinstance(task_index, dict):
            task_index = task_index.get("index", task_index)
        task_dir = os.path.join(
            artifact_root,
            f"task_{task_index}_session_{self.task_desc}_run_{getattr(self, 'run_id_base', 0)}",
        )
        try:
            os.makedirs(task_dir, exist_ok=True)
            with open(
                os.path.join(task_dir, f"turn{turn:02d}.prompt.txt"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(response.prompt_text or "")
            with open(
                os.path.join(task_dir, f"turn{turn:02d}.response.txt"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(response.response_text or "")
        except Exception:
            pass

    async def run_async(self) -> List[Experience]:
        session_id = int(self.task_desc)
        all_turn_responses: List[Experience] = []

        for rollout_idx in range(self.repeat_times):
            rollout_responses = await self._run_episode(
                session_id=session_id,
                run_id=self.run_id_base + rollout_idx,
            )
            all_turn_responses.extend(rollout_responses)

        return all_turn_responses

    async def _run_episode(self, session_id: int, run_id: int) -> List[Experience]:
        episode_start = time.time()
        self.env.reset(session=session_id)
        observation = self.env.observation
        self._env_done = False
        self._env_rounds = 0
        self._final_reward = 0.0
        self._score = 0.0

        task_description = _extract_task_description(observation)
        history: List[str] = []
        base_messages = self.format_messages()
        turn_responses: List[Experience] = []
        actions: List[str] = []
        invalid_actions = 0
        max_prompt_tokens = getattr(getattr(self.model, "config", None), "max_prompt_tokens", None)

        kwargs = {**self.rollout_args_for_run(run_id), "n": 1}
        if kwargs.get("logprobs") is None:
            kwargs["logprobs"] = 0

        for r in range(self.max_env_steps):
            available_actions = self.env.get_available_actions()
            formatted_observation = format_observation(observation)
            formatted_actions = _format_available_actions(available_actions)

            messages, _history_window_info = build_webshop_turn_messages(
                base_messages=base_messages,
                history=history,
                task_description=task_description,
                step_count=r,
                current_step=r + 1,
                current_observation=formatted_observation,
                available_actions=formatted_actions,
                model_config=getattr(self.model, "config", None),
                max_prompt_tokens=max_prompt_tokens,
                enable_state_compaction=False,
                template_no_his=WEBSHOP_TEMPLATE_NO_HIS,
                template=WEBSHOP_TEMPLATE,
            )

            responses = await self.model.chat_async(messages, **kwargs)
            response = responses[0]
            response_text = response.response_text or ""
            self._save_turn_artifacts(r + 1, response)
            memory_response_text = response_text_for_memory(response, response_text)

            if response.logprobs is None:
                raise RuntimeError(
                    "OnPolicyDistillVerlAgentWebshopWorkflow requires student model "
                    "to return logprobs. Set rollout_args.logprobs (e.g. 0) in task config."
                )
            turn_responses.append(response)

            action = parse_action(memory_response_text)
            action_valid, error_msg = validate_action(action, available_actions)
            actions.append(action)
            history.append(_format_history(formatted_observation, r + 1, action))

            if action_valid:
                observation, reward, done, _ = self.env.step(action)
            else:
                invalid_actions += 1
                observation = error_msg
                reward = 0.0
                done = False

            if done:
                self._env_rounds = r + 1
                self._final_reward = float(reward)
                self._score = reward_to_score(self._final_reward)
                self._env_done = score_to_success(self._score)
                break
        else:
            self._env_rounds = self.max_env_steps

        self._write_episode_action_log(
            session_id=session_id,
            run_id=run_id,
            actions=actions,
            env_done=self._env_done,
            env_rounds=self._env_rounds,
            reward=self._final_reward,
            score=self._score,
            invalid_actions=invalid_actions,
            elapsed=time.time() - episode_start,
        )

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
                kl_sum = (student_resp_logprobs - teacher_resp_logprobs).sum().item()
                per_turn_kl_sums.append(kl_sum)

        trajectory_kl_divergence = sum(per_turn_kl_sums)
        if turn_responses:
            last_response = turn_responses[-1]
            if last_response.metrics is None:
                last_response.metrics = {}
            last_response.metrics["env_rounds"] = self._env_rounds
            last_response.metrics["env_done"] = 1.0 if self._env_done else 0.0
            last_response.metrics["score"] = self._score
            last_response.metrics["kl_divergence"] = trajectory_kl_divergence
            last_response.metrics["session_id"] = float(session_id)

        return turn_responses

    def _write_episode_action_log(
        self,
        *,
        session_id: int,
        run_id: int,
        actions: List[str],
        env_done: bool,
        env_rounds: int,
        reward: float,
        score: float,
        invalid_actions: int,
        elapsed: float,
    ) -> None:
        action_log = self.episode_action_log_path or os.environ.get(
            "CAUSAL_OPD_EPISODE_ACTION_LOG"
        )
        if not action_log:
            return
        task_index = getattr(self.task, "index", None)
        if isinstance(task_index, dict):
            task_index = task_index.get("index", task_index)
        raw_task = self.raw_task if isinstance(self.raw_task, dict) else {}
        payload = {
            "source": self.episode_action_log_source
            or os.environ.get("CAUSAL_OPD_ACTION_LOG_SOURCE", "unknown"),
            "task_index": task_index,
            "task_id": raw_task.get("task_id", session_id),
            "source_task_index": raw_task.get("source_task_index"),
            "pass_id": raw_task.get("pass_id"),
            "target": raw_task.get("target", ""),
            "actions": list(actions),
            "success": bool(env_done),
            "rounds": int(env_rounds),
            "reward": float(reward),
            "score": float(score),
            "invalid_actions": int(invalid_actions),
            "run_id": int(run_id),
            "elapsed_seconds": float(elapsed),
        }
        try:
            os.makedirs(os.path.dirname(action_log), exist_ok=True)
            with open(action_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass
