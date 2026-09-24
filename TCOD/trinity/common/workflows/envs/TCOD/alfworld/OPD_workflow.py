# -*- coding: utf-8 -*-
"""On-Policy Distillation (OPD) workflow for AlfWorld.

Reference: OnPolicyDistillWorkflow logic; adapted for multi-turn AlfWorld.

Algorithm:
1. Student pre-samples trajectory (runs episode turn-by-turn with logprobs)
2. Split by turns: each turn uses one structured prompt with recent observation-action history
3. Teacher computes logprobs on same (prefix + response) per turn
4. Store teacher_logprobs in experience; advantage_fn uses teacher_logprobs - student_logprobs
5. Return one Experience per turn (like OPD returning one per sample)
"""

import json
import os
import time
from dataclasses import asdict
from typing import List, Optional

from trinity.common.experience import Experience
from trinity.common.models.model import ModelWrapper
from trinity.common.workflows import WORKFLOWS, Task, Workflow
from trinity.common.workflows.envs.TCOD.agent_memory import (
    response_log_fields,
    response_text_for_memory,
)

from trinity.common.workflows.envs.TCOD.alfworld.utils import (
    ALFWORLD_SYSTEM_PROMPT,
    build_alfworld_turn_messages,
    parse_action,
    format_observation,
    _extract_task,
    _format_history,
    _create_alfworld_env,
)

@WORKFLOWS.register_module("OPD_alfworld_workflow")
class OnPolicyDistillVerlAgentAlfworldWorkflow(Workflow):
    """On-policy distillation workflow for AlfWorld.

    Computes and stores teacher_logprobs in each turn's experience.
    The advantage_fn in trainer will compute:
        advantages = teacher_logprobs - student_logprobs

    Use advantage_fn: multi_turn_opd (MultiTurnOpdAdvantage) for this workflow,
    since it returns List[Experience] (one per turn), not a single response.

    Logic aligned with OnPolicyDistillWorkflow:
    - Student samples (with logprobs); teacher computes logprobs on same sequences.
    - Per-turn split: one structured prompt per turn, one Experience per turn.
    - compute_reward() can be overridden by subclasses (default: episode final reward).
    """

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
        self.episode_action_log_path = task.workflow_args.get(
            "episode_action_log_path"
        )
        self.episode_action_log_source = task.workflow_args.get(
            "episode_action_log_source", "unknown"
        )
        self.is_eval = task.is_eval

    def reset(self, task: Task):
        """Reset the workflow with a new task.

        Unlike BaseSimpleWorkflow, this does NOT require reward_fn.
        """
        self.task = task
        self.format_args = task.format_args
        self.raw_task = task.raw_task
        self.task_desc = task.task_desc or "0"
        self.is_eval = task.is_eval

    def set_repeat_times(self, repeat_times, run_id_base):
        self.repeat_times = repeat_times
        self.task.rollout_args.n = repeat_times
        self.run_id_base = run_id_base

    def compute_reward(self, response: Experience) -> float:
        """Return episode-level reward (same for all turns in the trajectory).

        Set in _run_episode: env reward when done, 0.0 when max steps exhausted.
        """
        return getattr(self, "_final_reward", 0.0)

    def _task_identity(self) -> str:
        task_index = getattr(self.task, "index", None)
        if isinstance(task_index, dict):
            task_index = task_index.get("index", task_index)
        raw_task = getattr(self, "raw_task", None)
        game_file = raw_task.get("game_file") if isinstance(raw_task, dict) else self.task_desc
        parts = [
            f"task_id={getattr(self.task, 'task_id', None)}",
            f"task_index={task_index}",
            f"run_id_base={getattr(self, 'run_id_base', None)}",
        ]
        if game_file:
            parts.append(f"game_file={game_file}")
        return " ".join(parts)

    def _stage_log(self, stage: str, **fields) -> None:
        progress_log = os.environ.get("CAUSAL_OPD_PROGRESS_LOG")
        if not progress_log:
            return
        formatted_fields = []
        for key, value in fields.items():
            text = str(value).replace("\n", "\\n")
            if len(text) > 300:
                text = text[:297] + "..."
            formatted_fields.append(f"{key}={text}")
        message = " ".join(
            ["WORKFLOW_STAGE", f"stage={stage}", self._task_identity(), *formatted_fields]
        )
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        try:
            os.makedirs(os.path.dirname(progress_log), exist_ok=True)
            with open(progress_log, "a", encoding="utf-8") as f:
                f.write(f"{timestamp} {message}\n")
        except Exception:
            pass

    def _save_turn_artifacts(self, turn: int, response: Experience) -> None:
        artifact_root = os.environ.get("CAUSAL_OPD_TURN_ARTIFACT_DIR")
        if not artifact_root:
            return
        task_index = getattr(self.task, "index", None)
        if isinstance(task_index, dict):
            task_index = task_index.get("index", task_index)
        task_dir = os.path.join(
            artifact_root,
            f"task_{task_index}_run_{getattr(self, 'run_id_base', 0)}",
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
        except Exception as exc:
            self._stage_log("TURN_ARTIFACT_SAVE_FAILED", turn=turn, error=repr(exc))

    @property
    def rollout_args(self):
        return asdict(self.task.rollout_args)

    def format_messages(self):
        """Format initial messages for the episode.

        Uses an ALFWorld system prompt plus one structured user prompt per turn.
        """
        return [{"role": "system", "content": ALFWORLD_SYSTEM_PROMPT}]

    async def run_async(self) -> List[Experience]:
        game_file_path = self.task_desc
        self._stage_log("EPISODE_CREATE_ENV_START", max_env_steps=self.max_env_steps)
        env = _create_alfworld_env(game_file_path)
        self._stage_log("EPISODE_CREATE_ENV_DONE")
        try:
            return await self._run_episode(env)
        except Exception as exc:
            self._stage_log("EPISODE_EXCEPTION", error=repr(exc))
            raise
        finally:
            env.close()
            self._stage_log("EPISODE_ENV_CLOSED")

    async def _run_episode(self, env) -> List[Experience]:
        episode_start = time.time()
        self._stage_log("EPISODE_RESET_START")
        observation, info = env.reset()
        self._stage_log("EPISODE_RESET_DONE", elapsed=f"{time.time() - episode_start:.3f}s")
        self._env_done = False
        self._env_rounds = 0

        task_description = _extract_task(observation)
        history: List[str] = []
        episode_actions: List[str] = []
        base_messages = self.format_messages()
        turn_responses: List[Experience] = []
        max_prompt_tokens = getattr(getattr(self.model, "config", None), "max_prompt_tokens", None)

        kwargs = {**self.rollout_args, "n": 1}
        if kwargs.get("logprobs") is None:
            kwargs["logprobs"] = 0

        for r in range(self.max_env_steps):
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
                messages=len(messages),
                prompt_chars=prompt_chars,
                admissible_actions=len(admissible_commands),
                **history_window_info,
            )
            student_start = time.time()
            # Step 1: Student samples this turn (same pattern as OnPolicyDistillWorkflow)
            responses = await self.model.chat_async(messages, **kwargs)
            response = responses[0]
            response_text = response.response_text or ""
            self._save_turn_artifacts(r + 1, response)
            memory_response_text = response_text_for_memory(response, response_text)
            self._stage_log(
                "STUDENT_CHAT_DONE",
                turn=r + 1,
                elapsed=f"{time.time() - student_start:.3f}s",
                response_chars=len(response_text),
                memory_response_chars=len(memory_response_text),
                **response_log_fields(response, memory_response_text),
            )

            if response.logprobs is None:
                raise RuntimeError(
                    "OnPolicyDistillAlfworldWorkflow requires student model to return logprobs. "
                    "Set rollout_args.logprobs (e.g. 0) in task config."
                )
            turn_responses.append(response)

            action = parse_action(memory_response_text)
            episode_actions.append(action)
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
            self._env_rounds = self.max_env_steps
            self._final_reward = 0.0  # failure: exhausted max steps
        self._stage_log(
            "EPISODE_ROLLOUT_DONE",
            env_done=self._env_done,
            env_rounds=self._env_rounds,
            turns=len(turn_responses),
            elapsed=f"{time.time() - episode_start:.3f}s",
        )
        self._write_episode_action_log(
            actions=episode_actions,
            env_done=self._env_done,
            env_rounds=self._env_rounds,
            elapsed=time.time() - episode_start,
        )

        # Step 2 & 3: Teacher logprobs and fill experience (mirror OnPolicyDistillWorkflow.run_async)
        # response.tokens is the full sequence for this turn: [structured prompt | response].
        per_turn_kl_sums: List[float] = []
        for i, response in enumerate(turn_responses):
            if response.metrics is None:
                response.metrics = {}
            response.reward = self.compute_reward(response)
            response.eid.run = getattr(self, "run_id_base", 0)
            response.eid.step = i

            if self.teacher_model is not None:
                tokens = response.tokens.tolist()
                self._stage_log(
                    "TEACHER_LOGPROBS_START",
                    turn=i + 1,
                    token_count=len(tokens),
                    prompt_length=response.prompt_length,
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

        # Trajectory-level metrics (computed once for the whole trajectory)
        trajectory_kl_divergence = sum(per_turn_kl_sums)
        if turn_responses:
            last_response = turn_responses[-1]
            if last_response.metrics is None:
                last_response.metrics = {}
            last_response.metrics["env_rounds"] = self._env_rounds
            last_response.metrics["env_done"] = 1.0 if self._env_done else 0.0
            last_response.metrics["kl_divergence"] = trajectory_kl_divergence

        self._stage_log(
            "EPISODE_RETURN",
            experiences=len(turn_responses),
            env_done=self._env_done,
            env_rounds=self._env_rounds,
            total_elapsed=f"{time.time() - episode_start:.3f}s",
        )
        return turn_responses

    def _write_episode_action_log(
        self,
        *,
        actions: List[str],
        env_done: bool,
        env_rounds: int,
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
            "game_file": raw_task.get("game_file", self.task_desc),
            "target": raw_task.get("target", ""),
            "actions": list(actions),
            "success": bool(env_done),
            "rounds": int(env_rounds),
            "elapsed_seconds": float(elapsed),
        }
        try:
            os.makedirs(os.path.dirname(action_log), exist_ok=True)
            with open(action_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as exc:
            self._stage_log("EPISODE_ACTION_LOG_FAILED", error=repr(exc))
