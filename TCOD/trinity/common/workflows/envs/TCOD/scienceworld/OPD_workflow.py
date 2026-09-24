# -*- coding: utf-8 -*-
"""On-Policy Distillation (OPD) workflow for ScienceWorld."""

import asyncio
import json
import os
import time
from dataclasses import asdict
from typing import List, Optional

from trinity.common.experience import Experience
from trinity.common.models.model import ModelWrapper
from trinity.common.workflows import WORKFLOWS, Task, Workflow
from trinity.common.workflows.envs.TCOD.agent_memory import response_text_for_memory
from trinity.common.workflows.envs.TCOD.scienceworld.utils import (
    SCIWORLD_SYSTEM_PROMPT,
    SCIWORLD_TEMPLATE,
    SCIWORLD_TEMPLATE_NO_HIS,
    _create_scienceworld_env,
    _format_compact_action_items,
    _format_admissible_actions,
    _format_history,
    _get_compact_action_info,
    _load_scienceworld_task,
    _new_scienceworld_env,
    _scienceworld_env_cache_key,
    _scienceworld_env_spec,
    build_scienceworld_turn_messages,
    format_observation,
    normalize_score,
    parse_action,
    scienceworld_reset_async,
    scienceworld_step_async,
    score_to_success,
)


@WORKFLOWS.register_module("OPD_scienceworld_workflow")
class OnPolicyDistillVerlAgentScienceworldWorkflow(Workflow):
    """On-policy distillation workflow for ScienceWorld."""

    is_async: bool = True
    can_reset: bool = True
    can_repeat: bool = False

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
        self.max_env_steps = task.workflow_args.get("max_env_steps", 30)
        self.scienceworld_step_timeout_seconds = float(
            task.workflow_args.get("scienceworld_step_timeout_seconds", 180)
        )
        self.scienceworld_episode_timeout_seconds = float(
            task.workflow_args.get("scienceworld_episode_timeout_seconds", 900)
        )
        self.scienceworld_model_timeout_seconds = float(
            task.workflow_args.get("scienceworld_model_timeout_seconds", 240)
        )
        self.is_eval = task.is_eval
        self._scienceworld_env = None
        self._scienceworld_env_key = None

    def reset(self, task: Task):
        self.task = task
        self.format_args = task.format_args
        self.raw_task = task.raw_task
        self.task_desc = task.task_desc or "0"
        self.is_eval = task.is_eval
        self.temperature = task.workflow_args.get(
            "temperature", getattr(self, "temperature", 1.0)
        )
        self.max_env_steps = task.workflow_args.get(
            "max_env_steps", getattr(self, "max_env_steps", 30)
        )
        self.scienceworld_step_timeout_seconds = float(
            task.workflow_args.get(
                "scienceworld_step_timeout_seconds",
                getattr(self, "scienceworld_step_timeout_seconds", 180),
            )
        )
        self.scienceworld_episode_timeout_seconds = float(
            task.workflow_args.get(
                "scienceworld_episode_timeout_seconds",
                getattr(self, "scienceworld_episode_timeout_seconds", 900),
            )
        )
        self.scienceworld_model_timeout_seconds = float(
            task.workflow_args.get(
                "scienceworld_model_timeout_seconds",
                getattr(self, "scienceworld_model_timeout_seconds", 240),
            )
        )
        self.episode_action_log_path = task.workflow_args.get(
            "episode_action_log_path",
            getattr(self, "episode_action_log_path", None),
        )
        self.episode_action_log_source = task.workflow_args.get(
            "episode_action_log_source",
            getattr(self, "episode_action_log_source", "unknown"),
        )

    def set_repeat_times(self, repeat_times, run_id_base):
        self.repeat_times = repeat_times
        self.task.rollout_args.n = repeat_times
        self.run_id_base = run_id_base

    def compute_reward(self, response: Experience) -> float:
        return getattr(self, "_final_reward", 0.0)

    @property
    def rollout_args(self):
        return asdict(self.task.rollout_args)

    def format_messages(self):
        return [{"role": "system", "content": SCIWORLD_SYSTEM_PROMPT}]

    def _get_reusable_env(self, *, generate_gold_path: bool = False):
        if generate_gold_path:
            return _create_scienceworld_env(
                self.task_desc,
                max_env_steps=self.max_env_steps,
                generate_gold_path=True,
            )
        cache_key = _scienceworld_env_cache_key(
            self.task_desc,
            max_env_steps=self.max_env_steps,
        )
        if self._scienceworld_env is None or self._scienceworld_env_key != cache_key:
            if self._scienceworld_env is not None:
                try:
                    self._scienceworld_env.close()
                except Exception:
                    pass
            self._scienceworld_env = _new_scienceworld_env(
                _scienceworld_env_spec(
                    self.task_desc,
                    max_env_steps=self.max_env_steps,
                )
            )
            self._scienceworld_env_key = cache_key
        _load_scienceworld_task(
            self._scienceworld_env,
            self.task_desc,
            max_env_steps=self.max_env_steps,
            generate_gold_path=False,
        )
        return self._scienceworld_env

    def _stage_log(self, stage: str, **fields) -> None:
        progress_log = os.environ.get("CAUSAL_OPD_PROGRESS_LOG")
        if not progress_log:
            return
        parts = []
        for key, value in fields.items():
            text = str(value).replace("\n", "\\n")
            if len(text) > 300:
                text = text[:297] + "..."
            parts.append(f"{key}={text}")
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        try:
            os.makedirs(os.path.dirname(progress_log), exist_ok=True)
            with open(progress_log, "a", encoding="utf-8") as f:
                f.write(
                    f"{timestamp} WORKFLOW_STAGE stage={stage} "
                    f"task_id={getattr(self.task, 'task_id', None)} {' '.join(parts)}\n"
                )
        except Exception:
            pass

    def _invalidate_scienceworld_env(self) -> None:
        env = self._scienceworld_env
        self._scienceworld_env = None
        self._scienceworld_env_key = None
        if env is not None:
            try:
                env.close()
            except Exception:
                pass

    async def _reset_env_with_timeout(self, env):
        try:
            return await scienceworld_reset_async(
                env,
                timeout_seconds=self.scienceworld_step_timeout_seconds,
            )
        except (asyncio.TimeoutError, TimeoutError) as exc:
            self._stage_log(
                "SCIENCEWORLD_RESET_TIMEOUT",
                timeout_seconds=self.scienceworld_step_timeout_seconds,
                error=repr(exc),
            )
            self._invalidate_scienceworld_env()
            raise

    async def _step_env_with_timeout(self, env, action: str):
        try:
            return await scienceworld_step_async(
                env,
                action,
                timeout_seconds=self.scienceworld_step_timeout_seconds,
            )
        except (asyncio.TimeoutError, TimeoutError) as exc:
            self._stage_log(
                "SCIENCEWORLD_STEP_TIMEOUT",
                timeout_seconds=self.scienceworld_step_timeout_seconds,
                action=repr(action),
                error=repr(exc),
            )
            self._invalidate_scienceworld_env()
            raise

    async def _chat_with_timeout(self, model, messages, kwargs: dict, *, label: str):
        try:
            return await asyncio.wait_for(
                model.chat_async(messages, **kwargs),
                timeout=self.scienceworld_model_timeout_seconds,
            )
        except (asyncio.TimeoutError, TimeoutError) as exc:
            self._stage_log(
                "SCIENCEWORLD_MODEL_CHAT_TIMEOUT",
                label=label,
                timeout_seconds=self.scienceworld_model_timeout_seconds,
                messages=len(messages),
                error=repr(exc),
            )
            raise

    async def _logprobs_with_timeout(self, model, *, tokens: list, temperature: float, label: str):
        try:
            return await asyncio.wait_for(
                model.logprobs_async(tokens=tokens, temperature=temperature),
                timeout=self.scienceworld_model_timeout_seconds,
            )
        except (asyncio.TimeoutError, TimeoutError) as exc:
            self._stage_log(
                "SCIENCEWORLD_LOGPROBS_TIMEOUT",
                label=label,
                timeout_seconds=self.scienceworld_model_timeout_seconds,
                token_count=len(tokens),
                error=repr(exc),
            )
            raise

    async def run_async(self) -> List[Experience]:
        env = self._get_reusable_env(generate_gold_path=False)
        return await self._run_episode(env)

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

        history: List[str] = []
        base_messages = self.format_messages()
        turn_responses: List[Experience] = []
        episode_actions: List[str] = []
        best_score = info.get("score", 0)
        max_prompt_tokens = getattr(
            getattr(self.model, "config", None),
            "max_prompt_tokens",
            None,
        )

        kwargs = {**self.rollout_args, "n": 1}
        if kwargs.get("logprobs") is None:
            kwargs["logprobs"] = 0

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
            format_obs = format_observation(observation)
            reformatted_actions = _format_admissible_actions(info)
            action_templates, objects = _get_compact_action_info(env)

            messages, _history_window_info = build_scienceworld_turn_messages(
                base_messages=base_messages,
                history=history,
                task_description=task_description,
                step_count=r,
                current_step=r + 1,
                current_observation=format_obs,
                admissible_actions=reformatted_actions,
                action_templates=_format_compact_action_items(action_templates),
                objects=_format_compact_action_items(objects),
                model_config=getattr(self.model, "config", None),
                max_prompt_tokens=max_prompt_tokens,
                template_no_his=SCIWORLD_TEMPLATE_NO_HIS,
                template=SCIWORLD_TEMPLATE,
            )

            try:
                responses = await self._chat_with_timeout(
                    self.model, messages, kwargs, label=f"student_turn_{r + 1}"
                )
                response = responses[0]
            except (asyncio.TimeoutError, TimeoutError):
                self._env_rounds = r
                break
            response_text = response.response_text or ""
            memory_response_text = response_text_for_memory(response, response_text)

            if response.logprobs is None:
                raise RuntimeError(
                    "OnPolicyDistillScienceworldWorkflow requires student model to return "
                    "logprobs. Set rollout_args.logprobs (e.g. 0) in task config."
                )
            turn_responses.append(response)

            action = parse_action(memory_response_text)
            episode_actions.append(action)
            history.append(_format_history(format_obs, r + 1, action))
            try:
                observation, reward, done, info = await self._step_env_with_timeout(
                    env, action
                )
            except (asyncio.TimeoutError, TimeoutError):
                self._env_rounds = r + 1
                break
            best_score = max(best_score, info.get("score", best_score + reward))
            if done:
                self._env_done = True
                self._env_rounds = r + 1
                break
        else:
            self._env_rounds = self.max_env_steps

        self._score = normalize_score(best_score)
        self._env_success = score_to_success(self._score)
        self._final_reward = self._score / 100.0
        self._write_episode_action_log(
            actions=episode_actions,
            env_done=self._env_done,
            env_success=self._env_success,
            env_rounds=self._env_rounds,
            score=self._score,
            reward=self._final_reward,
            elapsed=time.time() - episode_start,
        )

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
                kl_sum = (student_resp_logprobs - teacher_resp_logprobs).sum().item()
                per_turn_kl_sums.append(kl_sum)

        trajectory_kl_divergence = sum(per_turn_kl_sums)
        if turn_responses:
            last_response = turn_responses[-1]
            if last_response.metrics is None:
                last_response.metrics = {}
            last_response.metrics["env_rounds"] = self._env_rounds
            last_response.metrics["env_done"] = 1.0 if self._env_done else 0.0
            last_response.metrics["env_success"] = 1.0 if self._env_success else 0.0
            last_response.metrics["score"] = self._score
            last_response.metrics["kl_divergence"] = trajectory_kl_divergence

        return turn_responses

    def _write_episode_action_log(
        self,
        *,
        actions: List[str],
        env_done: bool,
        env_success: bool,
        env_rounds: int,
        score: float,
        reward: float,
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
            "source_task_index": raw_task.get("source_task_index"),
            "pass_id": raw_task.get("pass_id"),
            "task_desc": raw_task.get("task_desc", self.task_desc),
            "target": raw_task.get("target", raw_task.get("targe", "")),
            "actions": list(actions),
            "success": bool(env_success),
            "env_done": bool(env_done),
            "rounds": int(env_rounds),
            "score": float(score),
            "reward": float(reward),
            "elapsed_seconds": float(elapsed),
        }
        try:
            os.makedirs(os.path.dirname(action_log), exist_ok=True)
            with open(action_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as exc:
            self._stage_log("EPISODE_ACTION_LOG_FAILED", error=repr(exc))
