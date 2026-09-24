# -*- coding: utf-8 -*-
"""TCOD Forward-to-Backward workflow for ScienceWorld."""

import asyncio
import os
import re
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


@WORKFLOWS.register_module("TCOD_f2b_scienceworld_workflow")
class TCOD_f2b_scienceworld_workflow(Workflow):
    """TCOD Forward-to-Backward workflow for ScienceWorld."""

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
        self.is_eval = task.is_eval

        assert (
            self.auxiliary_model_wrappers is not None
            and len(self.auxiliary_model_wrappers) >= 1
        ), "On-policy distillation requires at least one auxiliary model as teacher."
        self.teacher_model = self.auxiliary_model_wrappers[0]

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
        self.checkpoint_strategy = task.workflow_args.get("checkpoint_strategy", "linear")
        self.checkpoint_steps = task.workflow_args.get("checkpoint_steps", 5)
        self.total_steps = task.workflow_args.get("total_steps", 200)

        self._current_training_step = 0
        self._total_training_steps = 0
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

    def set_repeat_times(self, repeat_times, run_id_base):
        self.repeat_times = repeat_times
        self.task.rollout_args.n = repeat_times
        self.run_id_base = run_id_base

    def set_training_progress(self, current_step: int, total_steps: int):
        self._current_training_step = current_step
        self._total_training_steps = total_steps

    def _compute_distill_window(self) -> int:
        return 1 + (self._current_training_step // self.checkpoint_steps)

    def compute_reward(self, response: Experience) -> float:
        return getattr(self, "_final_reward", 0.0)

    @property
    def rollout_args(self):
        return asdict(self.task.rollout_args)

    def format_messages(self):
        return [{"role": "system", "content": SCIWORLD_SYSTEM_PROMPT}]

    def _get_reusable_env(self):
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
        current_step = 0
        if hasattr(self.task, "batch_id"):
            batch_id = self.task.batch_id
            if isinstance(batch_id, int):
                current_step = batch_id
            elif isinstance(batch_id, str):
                match = re.match(r"^(\d+)", batch_id)
                if match:
                    current_step = int(match.group(1))

        self.set_training_progress(current_step, self.total_steps)

        env = self._get_reusable_env()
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
        best_score = info.get("score", 0)
        max_prompt_tokens = getattr(
            getattr(self.model, "config", None),
            "max_prompt_tokens",
            None,
        )

        kwargs = {**self.rollout_args, "n": 1}
        if kwargs.get("logprobs") is None:
            kwargs["logprobs"] = 0

        distill_window = self._compute_distill_window()
        effective_steps = self.max_env_steps if self.is_eval else min(
            distill_window, self.max_env_steps
        )

        for r in range(effective_steps):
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
                    "TCOD_f2b_scienceworld_workflow requires student model to return "
                    "logprobs. Set rollout_args.logprobs (e.g. 0) in task config."
                )
            turn_responses.append(response)

            action = parse_action(memory_response_text)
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
            self._env_rounds = effective_steps

        self._score = normalize_score(best_score)
        self._env_success = score_to_success(self._score)
        self._final_reward = self._score / 100.0

        per_turn_kl_sums: List[float] = []

        for i, response in enumerate(turn_responses):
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

            if response.metrics is None:
                response.metrics = {}
            response.reward = self.compute_reward(response)
            response.eid.run = getattr(self, "run_id_base", 0)
            response.eid.step = i

        trajectory_kl_divergence = sum(per_turn_kl_sums)
        total_expert_actions = 0 if self.is_eval else len(
            self.raw_task.get("actions", [])
        )

        if turn_responses:
            last_response = turn_responses[-1]
            if last_response.metrics is None:
                last_response.metrics = {}
            expected_teacher_env_rounds = max(
                total_expert_actions - self._env_rounds,
                0,
            )
            last_response.metrics["student_env_rounds"] = self._env_rounds
            last_response.metrics["teacher_env_rounds"] = 0
            last_response.metrics["expected_teacher_env_rounds"] = (
                expected_teacher_env_rounds
            )
            last_response.metrics["if_teacher"] = (
                0
                if self.is_eval
                else 1 if expected_teacher_env_rounds > 0 and not self._env_done else 0
            )
            last_response.metrics["env_rounds"] = self._env_rounds
            last_response.metrics["env_done"] = 1.0 if self._env_done else 0.0
            last_response.metrics["env_success"] = 1.0 if self._env_success else 0.0
            last_response.metrics["score"] = self._score
            last_response.metrics["kl_divergence"] = trajectory_kl_divergence

        return turn_responses
