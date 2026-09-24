# -*- coding: utf-8 -*-
"""ALFWorld TurnOPD workflow.

This opt-in workflow keeps the original OPD workflow untouched.  It adds an
adaptive rollout horizon controller and annotates each turn-level experience
with a turn index for the turn-balanced policy loss.
"""

from __future__ import annotations

import re
import time
from typing import List

import torch

from trinity.common.experience import CustomField, Experience
from trinity.common.workflows import WORKFLOWS
from trinity.common.workflows.envs.TCOD.agent_memory import (
    response_log_fields,
    response_text_for_memory,
)
from trinity.common.workflows.envs.TCOD.alfworld.OPD_workflow import (
    OnPolicyDistillVerlAgentAlfworldWorkflow,
)
from trinity.common.workflows.envs.TCOD.alfworld.turnopd_controller import (
    TurnOPDController,
)
from trinity.common.workflows.envs.TCOD.alfworld.utils import (
    _create_alfworld_env,
    _extract_task,
    _format_history,
    build_alfworld_turn_messages,
    format_observation,
    parse_action,
)


TURNOPD_TURN_INDEX_FIELD = CustomField(
    source_field="turnopd_turn_index",
    destination_field="turnopd_turn_index",
    data_type=torch.int64,
)


@WORKFLOWS.register_module("turnopd_alfworld_workflow")
class TurnOPDAlfworldWorkflow(OnPolicyDistillVerlAgentAlfworldWorkflow):
    """OPD workflow with adaptive rollout depth for ALFWorld training."""

    async def run_async(self) -> List[Experience]:
        game_file_path = self.task_desc
        self._stage_log("TURNOPD_EPISODE_CREATE_ENV_START", max_env_steps=self.max_env_steps)
        env = _create_alfworld_env(game_file_path)
        self._stage_log("TURNOPD_EPISODE_CREATE_ENV_DONE")
        try:
            return await self._run_episode(env)
        except Exception as exc:
            self._stage_log("TURNOPD_EPISODE_EXCEPTION", error=repr(exc))
            raise
        finally:
            env.close()
            self._stage_log("TURNOPD_EPISODE_ENV_CLOSED")

    def _controller(self) -> TurnOPDController | None:
        if self.is_eval:
            return None
        args = self.task.workflow_args
        state_path = args.get("turnopd_state_path")
        if not state_path:
            return None
        return TurnOPDController(
            state_path=state_path,
            progress_log=args.get("turnopd_progress_log") or self._progress_log_path(),
            hmin=args.get("turnopd_hmin", 2),
            hmax=args.get("turnopd_hmax", self.max_env_steps),
            warmup_steps=args.get("turnopd_warmup_steps", 3),
            probe_interval=args.get("turnopd_probe_interval", 8),
            ema_alpha=args.get("turnopd_ema_alpha", 0.30),
            coverage_quantile=args.get("turnopd_coverage_quantile", 0.80),
            coverage_use_success=args.get("turnopd_coverage_use_success", True),
            min_cov_traj=args.get("turnopd_min_cov_traj", 8),
            expected_batch_size=args.get("turnopd_expected_batch_size", 16),
        )

    def _progress_log_path(self) -> str | None:
        import os

        return os.environ.get("CAUSAL_OPD_PROGRESS_LOG")

    def _turnopd_batch_id(self) -> int:
        """Return Trinity's rollout batch id for TurnOPD scheduling.

        ``run_id_base`` is the repeat/run id.  TurnOPD's adaptive-depth schedule
        must use the task batch id assigned by the task pipeline, otherwise all
        episodes look like batch 0 and every batch is treated as a warmup probe.
        """
        batch_id = getattr(self.task, "batch_id", 0)
        if isinstance(batch_id, int):
            return batch_id
        if isinstance(batch_id, str):
            match = re.match(r"^(\d+)", batch_id)
            if match:
                return int(match.group(1))
        return 0

    async def _run_episode(self, env) -> List[Experience]:  # noqa: C901
        episode_start = time.time()
        self._stage_log("EPISODE_RESET_START")
        observation, info = env.reset()
        self._stage_log("EPISODE_RESET_DONE", elapsed=f"{time.time() - episode_start:.3f}s")
        self._env_done = False
        self._env_rounds = 0

        controller = self._controller()
        batch_id = self._turnopd_batch_id()
        if controller is None:
            decision = None
            effective_max_env_steps = self.max_env_steps
            is_probe = False
        else:
            decision = controller.decide(batch_id)
            effective_max_env_steps = min(self.max_env_steps, decision.horizon)
            is_probe = decision.is_probe
        self._stage_log(
            "TURNOPD_HORIZON_DECIDED",
            batch=batch_id,
            effective_max_env_steps=effective_max_env_steps,
            original_max_env_steps=self.max_env_steps,
            is_probe=is_probe,
            hbar=f"{decision.hbar:.3f}" if decision else "none",
            hhat=decision.hhat if decision else "none",
        )

        task_description = _extract_task(observation)
        history: List[str] = []
        base_messages = self.format_messages()
        turn_responses: List[Experience] = []
        max_prompt_tokens = getattr(getattr(self.model, "config", None), "max_prompt_tokens", None)

        kwargs = {**self.rollout_args, "n": 1}
        if kwargs.get("logprobs") is None:
            kwargs["logprobs"] = 0

        for r in range(effective_max_env_steps):
            format_obs = format_observation(observation)
            admissible_commands = info.get("admissible_commands", [])
            if admissible_commands and isinstance(admissible_commands[0], list):
                admissible_commands = admissible_commands[0]
            reformatted_admissible = "\n ".join(
                f"'{s}'" for s in admissible_commands if s != "help"
            )

            messages, history_window_info = build_alfworld_turn_messages(
                base_messages=base_messages,
                history=history,
                task_description=task_description,
                step_count=r,
                current_step=r + 1,
                current_observation=format_obs,
                admissible_actions=reformatted_admissible,
                model_config=getattr(self.model, "config", None),
                max_prompt_tokens=max_prompt_tokens,
            )

            prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
            self._stage_log(
                "STUDENT_CHAT_START",
                turn=r + 1,
                turnopd_horizon=effective_max_env_steps,
                turnopd_probe=is_probe,
                messages=len(messages),
                prompt_chars=prompt_chars,
                admissible_actions=len(admissible_commands),
                **history_window_info,
            )
            student_start = time.time()
            responses = await self.model.chat_async(messages, **kwargs)
            response = responses[0]
            response_text = response.response_text or ""
            self._save_turn_artifacts(r + 1, response)
            memory_response_text = response_text_for_memory(response, response_text)
            self._stage_log(
                "STUDENT_CHAT_DONE",
                turn=r + 1,
                turnopd_horizon=effective_max_env_steps,
                turnopd_probe=is_probe,
                elapsed=f"{time.time() - student_start:.3f}s",
                response_chars=len(response_text),
                memory_response_chars=len(memory_response_text),
                **response_log_fields(response, memory_response_text),
            )

            if response.logprobs is None:
                raise RuntimeError(
                    "TurnOPDAlfworldWorkflow requires student model logprobs. "
                    "Set rollout_args.logprobs (e.g. 0) in task config."
                )
            response.info["turnopd_turn_index"] = int(r)
            response.custom_fields = [TURNOPD_TURN_INDEX_FIELD]
            response.metrics["turnopd_horizon"] = float(effective_max_env_steps)
            response.metrics["turnopd_is_probe"] = 1.0 if is_probe else 0.0
            turn_responses.append(response)

            action = parse_action(memory_response_text)
            history.append(_format_history(format_obs, r + 1, action))
            self._stage_log("ENV_STEP_START", turn=r + 1, action=repr(action))
            env_step_start = time.time()
            observation, reward, done, info = env.step(action)
            self._stage_log(
                "ENV_STEP_DONE",
                turn=r + 1,
                elapsed=f"{time.time() - env_step_start:.3f}s",
                reward=reward,
                done=done,
            )
            if done:
                self._env_done = True
                self._env_rounds = r + 1
                self._final_reward = 1.0
                break
        else:
            self._env_rounds = effective_max_env_steps
            self._final_reward = 0.0

        self._stage_log(
            "EPISODE_ROLLOUT_DONE",
            env_done=self._env_done,
            env_rounds=self._env_rounds,
            turns=len(turn_responses),
            turnopd_horizon=effective_max_env_steps,
            turnopd_probe=is_probe,
            elapsed=f"{time.time() - episode_start:.3f}s",
        )

        per_turn_kl_sums: List[float] = []
        per_turn_token_counts: List[int] = []
        for i, response in enumerate(turn_responses):
            if response.metrics is None:
                response.metrics = {}
            response.reward = self.compute_reward(response)
            response.eid.run = getattr(self, "run_id_base", 0)
            response.eid.step = i
            response.info["turnopd_turn_index"] = int(i)
            response.custom_fields = [TURNOPD_TURN_INDEX_FIELD]

            if self.teacher_model is not None:
                tokens = response.tokens.tolist()
                self._stage_log(
                    "TEACHER_LOGPROBS_START",
                    turn=i + 1,
                    token_count=len(tokens),
                    prompt_length=response.prompt_length,
                    turnopd_horizon=effective_max_env_steps,
                    turnopd_probe=is_probe,
                )
                teacher_start = time.time()
                teacher_logprobs = await self.teacher_model.logprobs_async(
                    tokens=tokens,
                    temperature=self.temperature,
                )
                self._stage_log(
                    "TEACHER_LOGPROBS_DONE",
                    turn=i + 1,
                    elapsed=f"{time.time() - teacher_start:.3f}s",
                    teacher_logprobs=len(teacher_logprobs),
                    student_logprobs=len(response.logprobs),
                    turnopd_horizon=effective_max_env_steps,
                    turnopd_probe=is_probe,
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
                per_turn_token_counts.append(len(student_resp_logprobs))

        trajectory_kl_divergence = sum(per_turn_kl_sums)
        if turn_responses:
            last_response = turn_responses[-1]
            if last_response.metrics is None:
                last_response.metrics = {}
            last_response.metrics["env_rounds"] = self._env_rounds
            last_response.metrics["env_done"] = 1.0 if self._env_done else 0.0
            last_response.metrics["kl_divergence"] = trajectory_kl_divergence
            last_response.metrics["turnopd_horizon"] = float(effective_max_env_steps)
            last_response.metrics["turnopd_is_probe"] = 1.0 if is_probe else 0.0

        if controller is not None:
            controller.update_after_episode(
                batch_id=batch_id,
                is_probe=is_probe,
                turns=len(turn_responses),
                success=self._env_done,
                per_turn_kl_sums=per_turn_kl_sums,
                per_turn_token_counts=per_turn_token_counts,
            )

        self._stage_log(
            "EPISODE_RETURN",
            experiences=len(turn_responses),
            env_done=self._env_done,
            env_rounds=self._env_rounds,
            turnopd_horizon=effective_max_env_steps,
            turnopd_probe=is_probe,
            total_elapsed=f"{time.time() - episode_start:.3f}s",
        )
        return turn_responses
