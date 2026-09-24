# -*- coding: utf-8 -*-
"""Action-first, reasoning-later OPD workflow for ALFWorld.

This shared rollout implements wo-ID and the ActionCompletion ActFirst workflow.
It commits the student action before generating delayed reasoning.
"""

import time
import re
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


from trinity.common.experience import Experience
from trinity.common.models.model import ModelWrapper
from trinity.common.models.action_first import (
    action_first_generation_scope,
    create_action_first_task,
)
from trinity.common.workflows import WORKFLOWS, Task
from trinity.common.workflows.envs.TCOD.alfworld.OPD_workflow import (
    OnPolicyDistillVerlAgentAlfworldWorkflow,
)
from trinity.common.workflows.envs.TCOD.alfworld.utils import (
    ALFWORLD_ACTION_FIRST_SYSTEM_PROMPT,
    ALFWORLD_ACTION_FIRST_TEMPLATE,
    ALFWORLD_ACTION_FIRST_TEMPLATE_NO_HIS,
    build_alfworld_turn_messages,
    _create_alfworld_env,
    _extract_task,
    _format_history,
    format_observation,
)
from trinity.common.workflows.envs.TCOD.agent_memory import response_log_fields


def _alfworld_game_key(game_file: str) -> str:
    """Return a stable ALFWorld train/test instance key from a game path."""
    parts = Path(game_file).parts
    if len(parts) >= 3:
        return "/".join(parts[-3:])
    return game_file


@WORKFLOWS.register_module("action_first_opd_alfworld_workflow")
class ActionFirstOpdAlfworldWorkflow(OnPolicyDistillVerlAgentAlfworldWorkflow):
    """ALFWorld OPD with early action commit and delayed reasoning."""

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
                "action_first_opd_alfworld_workflow requires a vLLM rollout model "
                "because it depends on streaming generation."
            )
        self.assistant_prefix = task.workflow_args.get("assistant_prefix", "<action>")
        self.action_end = task.workflow_args.get("action_end", "</action>")
        self.invalid_state_patience = int(
            task.workflow_args.get("invalid_state_patience", 3)
        )

    def format_action_first_messages(self) -> List[dict]:
        """System message used only by the fast action-commit stage."""
        return [{"role": "system", "content": ALFWORLD_ACTION_FIRST_SYSTEM_PROMPT}]

    def _prepare_action_first_episode(
        self,
        *,
        env: Any,
        task_description: str,
        observation: str,
        info: Dict[str, Any],
    ) -> None:
        """Initialize per-episode state for action completion."""

    def _build_action_first_control_messages(
        self,
        *,
        base_messages: List[dict],
        history: List[str],
        task_description: str,
        observation: str,
        admissible_actions: List[str],
        formatted_admissible_actions: str,
        turn: int,
        model_config: Any,
        max_prompt_tokens: Optional[int],
    ) -> Tuple[List[dict], Dict[str, Any]]:
        messages, history_window_info = build_alfworld_turn_messages(
            base_messages=base_messages,
            history=history,
            task_description=task_description,
            step_count=turn - 1,
            current_step=turn,
            current_observation=observation,
            admissible_actions=formatted_admissible_actions,
            model_config=model_config,
            max_prompt_tokens=max_prompt_tokens,
            template_no_his=ALFWORLD_ACTION_FIRST_TEMPLATE_NO_HIS,
            template=ALFWORLD_ACTION_FIRST_TEMPLATE,
        )
        return messages, history_window_info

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
        admissible_actions: List[str],
        formatted_admissible_actions: str,
        model_config: Any,
        max_prompt_tokens: Optional[int],
    ) -> Dict[str, Any]:
        del (
            turn,
            action_commit_kwargs,
            base_messages,
            task_description,
            history,
            observation,
            formatted_admissible_actions,
            model_config,
            max_prompt_tokens,
        )
        valid_actions = {candidate for candidate in admissible_actions if candidate != "help"}
        return {
            "commit": commit,
            "action": action,
            "parse_failed": parse_failed,
            "control_response_text": control_response_text,
            "control_messages": control_messages,
            "control_metadata": control_metadata,
            "action_valid": bool(action) and (not valid_actions or action in valid_actions),
            "invalid_retry_artifacts": None,
        }

    def _after_action_first_transition(
        self,
        *,
        env: Any,
        turn: int,
        observation_before: str,
        admissible_actions_before: List[str],
        action: str,
        action_valid: bool,
        observation_after: str,
        info_after: Dict[str, Any],
        done: bool,
    ) -> Dict[str, Any]:
        """Hook called after the committed action changes the environment."""

        return {}

    def _after_action_first_episode(self) -> Dict[str, Any]:
        """Hook called once after environment interaction finishes."""

        return {}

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
        task_index = getattr(self.task, "index", None)
        if isinstance(task_index, dict):
            task_index = task_index.get("index", task_index)
        task_dir = os.path.join(
            artifact_root,
            f"task_{task_index}_{_alfworld_game_key(self.task_desc).replace('/', '__')}",
        )
        metadata = {
            "turn": turn,
            "committed_action": pending.get("committed_action"),
            "control_source": pending.get("control_source"),
            "delayed_action": response.info.get("delayed_reasoning_generated_action"),
            **pending.get("control_metadata", {}),
            **pending.get("transition_metadata", {}),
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
                with open(os.path.join(task_dir, filename), "w", encoding="utf-8") as stream:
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

    def _build_delayed_reasoning_messages(
        self,
        *,
        base_memory: List[dict],
        task_description: str,
        history: List[str],
        format_obs: str,
        admissible_actions: List[str],
        turn: int,
    ) -> List[dict]:
        reformatted_admissible = "\n ".join(
            f"'{s}'" for s in admissible_actions if s != "help"
        )
        messages, _history_window_info = build_alfworld_turn_messages(
            base_messages=base_memory,
            history=history,
            task_description=task_description,
            step_count=turn - 1,
            current_step=turn,
            current_observation=format_obs,
            admissible_actions=reformatted_admissible,
            model_config=getattr(self.model, "config", None),
            max_prompt_tokens=getattr(
                getattr(self.model, "config", None),
                "max_prompt_tokens",
                None,
            ),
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
        self._stage_log(
            "DELAYED_REASONING_START",
            turn=turn,
            action=repr(action),
            messages=len(messages),
            prompt_chars=sum(len(str(m.get("content", ""))) for m in messages),
        )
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
            response_chars=len(response_text),
            **response_log_fields(response, response_text),
            action_match=action_match,
            has_think=has_think,
            generated_action=repr(generated_action),
        )
        return response

    @staticmethod
    def _extract_generated_action(response_text: str) -> str:
        match = re.search(r"<action>(.*?)</action>", response_text or "", re.S)
        return match.group(1).strip() if match else ""

    async def run_async(self) -> List[Experience]:
        game_file_path = self.task_desc
        self._stage_log(
            "ACTION_FIRST_EPISODE_CREATE_ENV_START",
            max_env_steps=self.max_env_steps,
        )
        env = _create_alfworld_env(game_file_path)
        self._stage_log("ACTION_FIRST_EPISODE_CREATE_ENV_DONE")
        try:
            return await self._run_episode(env)
        except Exception as exc:
            self._stage_log("ACTION_FIRST_EPISODE_EXCEPTION", error=repr(exc))
            raise
        finally:
            env.close()
            self._stage_log("ACTION_FIRST_EPISODE_ENV_CLOSED")

    @action_first_generation_scope
    async def _run_episode(self, env) -> List[Experience]:
        episode_start = time.time()
        self._stage_log("ACTION_FIRST_EPISODE_RESET_START")
        observation, info = env.reset()
        self._stage_log(
            "ACTION_FIRST_EPISODE_RESET_DONE",
            elapsed=f"{time.time() - episode_start:.3f}s",
        )
        self._env_done = False
        self._env_rounds = 0

        task_description = _extract_task(observation)
        history: List[str] = []
        base_messages = self.format_action_first_messages()
        pending_turns = []
        max_prompt_tokens = getattr(getattr(self.model, "config", None), "max_prompt_tokens", None)
        repeated_invalid_state_count = 0
        previous_committed_action: Optional[str] = None
        self._prepare_action_first_episode(
            env=env,
            task_description=task_description,
            observation=format_observation(observation),
            info=info,
        )
        self._stage_log(
            "ACTION_FIRST_CONTROL_SOURCE",
            source="student_fast_action",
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
            format_obs = format_observation(observation)
            admissible_commands = info.get("admissible_commands", [])
            if admissible_commands and isinstance(admissible_commands[0], list):
                admissible_commands = admissible_commands[0]
            reformatted_admissible = "\n ".join(
                f"'{s}'" for s in admissible_commands if s != "help"
            )

            control_messages, control_metadata = self._build_action_first_control_messages(
                base_messages=base_messages,
                history=history,
                task_description=task_description,
                observation=format_obs,
                admissible_actions=list(admissible_commands),
                formatted_admissible_actions=reformatted_admissible,
                turn=r + 1,
                model_config=getattr(self.model, "config", None),
                max_prompt_tokens=(
                    max_prompt_tokens - 8
                    if isinstance(max_prompt_tokens, int) and max_prompt_tokens > 8
                    else max_prompt_tokens
                ),
            )
            prompt_chars = sum(len(str(m.get("content", ""))) for m in control_messages)
            self._stage_log(
                "ACTION_COMMIT_START",
                turn=r + 1,
                messages=len(control_messages),
                prompt_chars=prompt_chars,
                admissible_actions=len(admissible_commands),
                **control_metadata,
            )
            commit = await self.model.start_action_first_chat_async(
                control_messages,
                assistant_prefix=self.assistant_prefix,
                action_end=self.action_end,
                **action_commit_kwargs,
            )
            action = commit.action
            parse_failed = commit.action_first_parse_failed
            control_response_text = commit.control_response_text
            self._stage_log(
                "ACTION_COMMIT_DONE",
                turn=r + 1,
                action=repr(action),
                elapsed=f"{commit.action_commit_latency:.3f}s",
                parse_failed=parse_failed,
                stream_id=commit.stream_id,
                control_source="student_fast_action",
            )

            validated = await self._validate_or_retry_action_first_control(
                turn=r + 1,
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
                observation=format_obs,
                admissible_actions=list(admissible_commands),
                formatted_admissible_actions=reformatted_admissible,
                model_config=getattr(self.model, "config", None),
                max_prompt_tokens=(
                    max_prompt_tokens - 8
                    if isinstance(max_prompt_tokens, int) and max_prompt_tokens > 8
                    else max_prompt_tokens
                ),
            )
            commit = validated["commit"]
            action = validated["action"]
            parse_failed = validated["parse_failed"]
            control_response_text = validated["control_response_text"]
            control_messages = validated["control_messages"]
            control_metadata = validated["control_metadata"]
            action_valid = bool(validated["action_valid"])
            invalid_retry_artifacts = validated.get("invalid_retry_artifacts")

            pending_turns.append(
                {
                    "turn": r + 1,
                    "stream_id": commit.stream_id,
                    "commit": commit,
                    "committed_action": action,
                    "control_response_text": control_response_text,
                    "action_first_parse_failed": parse_failed,
                    "control_source": "student_fast_action",
                    "admissible_actions": list(admissible_commands),
                    "action_valid": action_valid,
                    "control_metadata": control_metadata,
                    "invalid_retry_artifacts": invalid_retry_artifacts,
                }
            )
            delayed_reasoning_messages = self._build_delayed_reasoning_messages(
                base_memory=self.format_messages(),
                task_description=task_description,
                history=history,
                format_obs=format_obs,
                admissible_actions=admissible_commands,
                turn=r + 1,
            )
            delayed_reasoning_task = create_action_first_task(
                self._generate_delayed_reasoning_response(
                    turn=r + 1,
                    messages=delayed_reasoning_messages,
                    action=action,
                    kwargs=dict(kwargs),
                )
            )
            pending_turns[-1]["delayed_reasoning_task"] = delayed_reasoning_task
            history.append(_format_history(format_obs, r + 1, action))

            self._stage_log("ENV_STEP_START", turn=r + 1, action=repr(action))
            env_step_start = time.time()
            observation, reward, done, info = env.step(action)
            next_format_obs = format_observation(observation)
            transition_metadata = self._after_action_first_transition(
                env=env,
                turn=r + 1,
                observation_before=format_obs,
                admissible_actions_before=list(admissible_commands),
                action=action,
                action_valid=action_valid,
                observation_after=next_format_obs,
                info_after=info,
                done=bool(done),
            )
            pending_turns[-1]["transition_metadata"] = transition_metadata
            repeated_invalid_state = (
                next_format_obs == "Nothing happens."
                or (
                    previous_committed_action == action
                    and next_format_obs == format_obs
                )
            )
            if repeated_invalid_state:
                repeated_invalid_state_count += 1
            else:
                repeated_invalid_state_count = 0
            previous_committed_action = action
            self._stage_log(
                "ENV_STEP_DONE",
                turn=r + 1,
                elapsed=f"{time.time() - env_step_start:.3f}s",
                reward=reward,
                done=done,
                repeated_invalid_state=repeated_invalid_state,
                repeated_invalid_state_count=repeated_invalid_state_count,
            )
            if done:
                self._env_done = True
                self._env_rounds = r + 1
                self._final_reward = 1.0
                break
            if transition_metadata.get("terminate_episode", False):
                self._env_done = False
                self._env_rounds = r + 1
                self._final_reward = 0.0
                self._stage_log(
                    "ACTION_FIRST_EARLY_STOP_WORKFLOW",
                    turn=r + 1,
                    reason=repr(transition_metadata.get("terminate_reason", "")),
                )
                break
            if (
                self.invalid_state_patience > 0
                and repeated_invalid_state_count >= self.invalid_state_patience
            ):
                self._env_done = False
                self._env_rounds = r + 1
                self._final_reward = 0.0
                self._stage_log(
                    "ACTION_FIRST_EARLY_STOP_INVALID_STATE",
                    turn=r + 1,
                    patience=self.invalid_state_patience,
                    action=repr(action),
                    observation=repr(next_format_obs),
                )
                break
        else:
            self._env_rounds = self.max_env_steps
            self._final_reward = 0.0

        episode_metadata = self._after_action_first_episode()
        if pending_turns and episode_metadata:
            pending_turns[-1]["control_metadata"].update(episode_metadata)

        self._stage_log(
            "ACTION_FIRST_ROLLOUT_DONE",
            env_done=self._env_done,
            env_rounds=self._env_rounds,
            turns=len(pending_turns),
            elapsed=f"{time.time() - episode_start:.3f}s",
        )

        turn_responses: List[Experience] = []
        for pending in pending_turns:
            turn = pending["turn"]
            commit = pending["commit"]
            first_stage_response_text = pending.get("control_response_text") or ""
            first_stage_generated_suffix_tokens = 0
            first_stage_finish_reason = None
            forced_prefix_token_count = 0
            finish_start = time.time()
            try:
                first_stage_response = await self.model.finish_action_first_chat_async(
                    pending["stream_id"]
                )
            except Exception as exc:
                self._stage_log(
                    "ACTION_STREAM_FINISH_FAILED",
                    turn=turn,
                    stream_id=pending["stream_id"],
                    error=repr(exc),
                )
                raise
            first_stage_response_text = first_stage_response.response_text
            first_stage_generated_suffix_tokens = first_stage_response.info.get(
                "generated_suffix_tokens"
            )
            first_stage_finish_reason = first_stage_response.info.get("finish_reason")
            forced_prefix_token_count = (
                first_stage_response.info.get("forced_prefix_token_count") or 0
            )
            self._stage_log(
                "ACTION_STREAM_FINISH_DONE",
                turn=turn,
                elapsed=f"{time.time() - finish_start:.3f}s",
                generated_suffix_tokens=first_stage_generated_suffix_tokens,
            )
            reasoning_start = time.time()
            try:
                response = await pending["delayed_reasoning_task"]
            except Exception as exc:
                self._stage_log(
                    "REASONING_FINISH_FAILED",
                    turn=turn,
                    stream_id=pending["stream_id"],
                    error=repr(exc),
                )
                raise

            if response.metrics is None:
                response.metrics = {}
            action_commit_latency = float(
                (commit.action_commit_latency)
                or 0.0
            )
            full_response_latency = float(
                response.info.get("delayed_reasoning_latency")
                or response.info.get("full_response_latency")
                or (time.time() - reasoning_start)
            )
            response.metrics.update(
                {
                    "action_commit_latency": action_commit_latency,
                    "full_response_latency": full_response_latency,
                    "reasoning_overlap_latency": max(
                        0.0, full_response_latency - action_commit_latency
                    ),
                    "action_first_parse_failed": float(
                        bool(pending.get("action_first_parse_failed"))
                    ),
                    "forced_prefix_token_count": float(
                        forced_prefix_token_count
                    ),
                    "generated_suffix_tokens": float(
                        len(response.logprobs) if response.logprobs is not None else 0
                    ),
                }
            )
            response.info.update(
                {
                    "action_first_stream_id": pending["stream_id"],
                    "action_commit_latency": action_commit_latency,
                    "control_response_text": pending.get("control_response_text"),
                    "action_first_parse_failed": pending.get("action_first_parse_failed"),
                    "action_first_control_source": pending.get("control_source"),
                    "first_stage_response_text": first_stage_response_text,
                    "first_stage_finish_reason": first_stage_finish_reason,
                    "first_stage_generated_suffix_tokens": first_stage_generated_suffix_tokens,
                    **pending.get("control_metadata", {}),
                    **pending.get("transition_metadata", {}),
                }
            )
            response.info.update(
                {
                    "action_consistency_committed_action": pending.get("committed_action", ""),
                    "action_consistency_deliberative_action": response.info.get(
                        "delayed_reasoning_generated_action", ""
                    ),
                    "action_consistency_action_match": bool(
                        response.info.get("delayed_reasoning_generated_action", "")
                    )
                    and response.info.get("delayed_reasoning_generated_action", "")
                    == pending.get("committed_action", ""),
                }
            )
            if response.metrics is None:
                response.metrics = {}
            response.metrics.update(
                {
                    "action_consistency_action_match": float(
                        response.info["action_consistency_action_match"]
                    ),
                }
            )
            fast_prompt_text = (
                commit.prompt_text
                if commit is not None and commit.prompt_text is not None
                else ""
            )
            self._save_action_first_turn_artifacts(
                turn=turn,
                pending=pending,
                response=response,
                fast_prompt_text=fast_prompt_text,
                fast_response_text=first_stage_response_text,
            )
            self._stage_log(
                "REASONING_FINISH_DONE",
                turn=turn,
                elapsed=f"{time.time() - reasoning_start:.3f}s",
                action_commit_latency=f"{action_commit_latency:.3f}s",
                full_response_latency=f"{full_response_latency:.3f}s",
                **response_log_fields(response, response.response_text or ""),
                generated_suffix_tokens=(
                    len(response.logprobs) if response.logprobs is not None else None
                ),
                action_match=response.info.get("delayed_reasoning_action_match"),
                has_think=response.info.get("delayed_reasoning_has_think"),
            )
            if response.logprobs is None:
                raise RuntimeError(
                    "ActionFirstOpdAlfworldWorkflow requires student model to return "
                    "logprobs. Set rollout_args.logprobs (e.g. 0) in task config."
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

        trajectory_kl_divergence = sum(per_turn_kl_sums)
        if turn_responses:
            last_response = turn_responses[-1]
            if last_response.metrics is None:
                last_response.metrics = {}
            last_response.metrics["env_rounds"] = self._env_rounds
            last_response.metrics["env_done"] = 1.0 if self._env_done else 0.0
            last_response.metrics["kl_divergence"] = trajectory_kl_divergence

        self._stage_log(
            "ACTION_FIRST_EPISODE_RETURN",
            experiences=len(turn_responses),
            env_done=self._env_done,
            env_rounds=self._env_rounds,
            total_elapsed=f"{time.time() - episode_start:.3f}s",
        )
        return turn_responses
