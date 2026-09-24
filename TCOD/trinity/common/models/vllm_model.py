"""A wrapper around the vllm.AsyncEngine to handle async requests."""

import asyncio
import inspect
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from packaging.version import parse as parse_version
from PIL import Image
from transformers import AutoProcessor

from trinity.common.config import InferenceModelConfig
from trinity.common.experience import Experience
from trinity.common.models.action_first import (
    ActionFirstCommit,
    parse_committed_action,
    wait_for_generation_cleanup,
)
from trinity.common.models.mm_utils import (
    build_multi_modal_inputs,
    convert_messages_to_mm_format,
)
from trinity.common.models.model import BaseInferenceModel
from trinity.common.models.vllm_patch import get_vllm_version


def _ensure_tokenizer_special_tokens_extended() -> None:
    """Keep vLLM 0.11 compatible with transformers builds missing this property."""
    from transformers import PreTrainedTokenizerBase

    if hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
        return

    PreTrainedTokenizerBase.all_special_tokens_extended = property(  # type: ignore[attr-defined]
        lambda self: self.all_special_tokens
    )


def _extract_output_logprobs(output_logprobs) -> Optional[torch.Tensor]:
    """Convert vLLM sampled-token logprobs when the request asked for them."""
    if not output_logprobs:
        return None
    return torch.tensor(
        [list(logprob_dict.values())[0].logprob for logprob_dict in output_logprobs],
        dtype=torch.float32,
    )


QWEN3_THINK_END_TOKEN = "</think>"
QWEN3_IM_END_TOKEN = "<|im_end|>"
DEFAULT_THINKING_BUDGET_EARLY_STOP_TEXT = (
    "\n\nConsidering the limited time by the user, I have to give the action "
    "based on the thinking directly now.\n</think>\n\n<action>"
)


def _early_stop_text_open_action_only(close_think_text: str) -> str:
    """Remove the forced </think> bridge when the model already closed thinking."""
    before, sep, after = close_think_text.rpartition(QWEN3_THINK_END_TOKEN)
    if not sep or "<action>" not in after:
        return close_think_text
    return before.rstrip("\n") + "\n" + after.lstrip("\n")


# V0 engine is deprecated since vLLM v0.10.2, related code will be removed in the future.
class vLLMRolloutModel(BaseInferenceModel):
    """Wrapper around the vLLM engine to handle async requests.

    Args:
        config (Config): The config.
    """

    def __init__(
        self,
        config: InferenceModelConfig,
    ) -> None:
        super().__init__(config)

        import vllm
        from vllm.sampling_params import RequestOutputKind

        _ensure_tokenizer_special_tokens_extended()
        self.vllm_version = get_vllm_version()
        self.use_v1 = config.use_v1
        if config.tensor_parallel_size != 1:
            os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
            os.environ["VLLM_RAY_BUNDLE_INDICES"] = config.bundle_indices
        if self.vllm_version <= parse_version("0.11.0") and not vllm.envs.is_set("VLLM_USE_V1"):
            self.logger.info(f"Using vLLM v{int(config.use_v1)} engine")
            os.environ["VLLM_USE_V1"] = str(int(config.use_v1))
        if config.use_v1:
            os.environ["VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE"] = "shm"
            os.environ["VLLM_RAY_PER_WORKER_GPUS"] = str(int(config.use_v1))
            os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if self.vllm_version >= parse_version("0.11.0"):
            os.environ["VLLM_ALLREDUCE_USE_SYMM_MEM"] = "0"
        if self.config.enable_runtime_lora_updating:
            os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
        if not config.enforce_eager:
            # To avoid torch compile conflicts when multiple model are started simultaneously.
            # remove this when the following PR is released:
            # https://github.com/vllm-project/vllm/pull/27616
            cache_home = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
            os.environ["VLLM_CACHE_ROOT"] = os.path.join(
                cache_home, "vllm", config.bundle_indices
            )
        sampling_params_kwargs = dict(
            n=1,
            temperature=config.temperature,
            max_tokens=config.max_response_tokens,
            min_tokens=config.min_response_tokens,
            skip_special_tokens=True,
            include_stop_str_in_output=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
            logprobs=config.logprobs,
            top_p=config.top_p,
            top_k=config.top_k,
            ignore_eos=config.ignore_eos,
        )
        if self.vllm_version < parse_version("0.29.0"):
            sampling_params_kwargs["truncate_prompt_tokens"] = (
                config.max_prompt_tokens if config.enable_prompt_truncation else None
            )
        self.default_sampling_params = vllm.SamplingParams(**sampling_params_kwargs)
        self.ray_namespace = config.ray_namespace
        self.request_id = 0
        max_model_len = config.max_model_len
        self.enable_lora = config.enable_lora
        self.default_lora_path = config.lora_kwargs.pop("default_lora_path", None)
        if self.vllm_version >= parse_version("0.12.0"):
            rope_params = defaultdict(dict)
            if config.rope_scaling is not None:
                rope_params["rope_parameters"] = config.rope_scaling
            if config.rope_theta is not None:
                rope_params["rope_parameters"]["rope_theta"] = config.rope_theta
            if len(rope_params) > 0:
                rope_kwargs = {"hf_overrides": rope_params}
            else:
                rope_kwargs = {}
            self.logprobs_no_prefix_cache = True
        else:
            rope_kwargs = {
                key: getattr(config, key)
                for key in ["rope_scaling", "rope_theta"]
                if getattr(config, key) is not None
            }
            self.logprobs_no_prefix_cache = False
        engine_args = vllm.AsyncEngineArgs(
            model=config.model_path,
            enforce_eager=config.enforce_eager,
            worker_extension_cls="trinity.common.models.vllm_worker.WorkerExtension",
            tensor_parallel_size=config.tensor_parallel_size,
            seed=config.seed,
            distributed_executor_backend=("uni" if config.tensor_parallel_size == 1 else "ray"),
            max_model_len=max_model_len,
            enable_prefix_caching=config.enable_prefix_caching,
            enable_chunked_prefill=config.enable_chunked_prefill,
            dtype=config.dtype,
            trust_remote_code=True,
            gpu_memory_utilization=config.gpu_memory_utilization,
            override_generation_config={  # TODO: find a way to unittest this
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
                "max_new_tokens": config.max_response_tokens,
                "repetition_penalty": config.repetition_penalty,
            },
            disable_log_stats=True,
            enable_lora=config.enable_lora,
            logprobs_mode="processed_logprobs",
            **rope_kwargs,
            **config.lora_kwargs,
        )
        if self.vllm_version > parse_version("0.10.0"):
            engine_args.enable_log_requests = config.enable_log_requests
        else:
            engine_args.disable_log_requests = not config.enable_log_requests
        if self.vllm_version >= parse_version("0.11.0"):
            engine_args.reasoning_parser = config.reasoning_parser
        if self.vllm_version >= parse_version("0.13.0"):
            engine_args.async_scheduling = False
        self.async_llm = vllm.AsyncLLMEngine.from_engine_args(engine_args)
        self.processor = None
        self.state_dict_meta = None
        self.model_version = 0  # TODO: resume the value from the checkpoint
        self.api_server_host = None
        self.api_server_port = None
        self.api_server = None
        self._prepared = False
        self.async_lock = asyncio.Lock()
        self._action_first_streams: Dict[str, Dict[str, Any]] = {}

    async def _initialize_tokenizer(self):
        if self.tokenizer is None:
            tokenizer = self.async_llm.get_tokenizer()
            if inspect.isawaitable(tokenizer):
                tokenizer = await tokenizer
            self.tokenizer = tokenizer
        self.tokenizer.truncation_side = "left"

    def _initialize_processor(self):
        self.processor = AutoProcessor.from_pretrained(
            self.config.model_path, trust_remote_code=True
        )
        self.tokenizer = self.processor.tokenizer

    async def prepare(
        self,
    ) -> None:
        """Prepare the model for inference."""
        async with self.async_lock:
            if self._prepared:
                return
            await self._collective_rpc("apply_patches")
            await self.run_api_server()
            self._prepared = True

    async def chat(self, messages: List[Dict], lora_request=None, **kwargs) -> Sequence[Experience]:
        """Chat with the model with a list of messages in async.

        Args:
            messages (List[dict]): The input history messages.
            kwargs (dict): A dictionary of sampling parameters.

        Returns:
            A list of experiences.
        """
        if self.tokenizer is None:
            await self._initialize_tokenizer()

        max_prompt_tokens = kwargs.get("max_prompt_tokens")
        prompt, prompt_window_info = self.apply_chat_template_with_dynamic_window(
            self.tokenizer,
            messages,
            max_prompt_tokens=max_prompt_tokens,
        )
        experiences = await self.generate(prompt=prompt, lora_request=lora_request, **kwargs)
        for experience in experiences:
            experience.info.update(prompt_window_info)
        return experiences

    async def start_action_first_chat(
        self,
        messages: List[Dict],
        assistant_prefix: str = "<action>",
        action_end: str = "</action>",
        lora_request=None,
        **kwargs,
    ) -> ActionFirstCommit:
        """Start a streaming chat request and return as soon as an action commits."""
        if self.tokenizer is None:
            await self._initialize_tokenizer()

        max_prompt_tokens = kwargs.get("max_prompt_tokens")
        prompt, prompt_window_info = self.apply_action_first_chat_template_with_dynamic_window(
            self.tokenizer,
            messages,
            assistant_prefix=assistant_prefix,
            max_prompt_tokens=max_prompt_tokens,
        )
        commit = await self.start_action_first_generate(
            prompt=prompt,
            assistant_prefix=assistant_prefix,
            action_end=action_end,
            lora_request=lora_request,
            **kwargs,
        )
        stream_state = self._action_first_streams.get(commit.stream_id)
        if stream_state is not None:
            stream_state["prompt_window_info"] = prompt_window_info
        return commit

    async def start_action_first_generate(
        self,
        prompt: str,
        assistant_prefix: str = "<action>",
        action_end: str = "</action>",
        lora_request=None,
        stream_id: Optional[str] = None,
        **kwargs,
    ) -> ActionFirstCommit:
        """Start generation and return after ``action_end`` is observed.

        The request continues running in a background task. Call
        ``finish_action_first_chat`` with the returned stream id to retrieve
        the final Experience.
        """
        if self.tokenizer is None:
            await self._initialize_tokenizer()

        max_prompt_tokens = kwargs.pop("max_prompt_tokens", None)
        max_response_tokens = kwargs.pop("max_response_tokens", None)
        if max_response_tokens is not None and kwargs.get("max_tokens") is None:
            kwargs["max_tokens"] = max_response_tokens
        if kwargs.get("logprobs") is None:
            kwargs["logprobs"] = 0

        token_ids, is_valid = self._handle_prompt_truncation(
            prompt,
            max_prompt_tokens=max_prompt_tokens,
        )
        if not is_valid:
            raise RuntimeError("Action-first generation received an invalid prompt.")

        from vllm.sampling_params import RequestOutputKind

        kwargs["output_kind"] = RequestOutputKind.CUMULATIVE
        self.request_id += 1
        stream_id = stream_id or f"action-first-{self.request_id}"
        stream = self.async_llm.generate(
            request_id=stream_id,
            prompt={"prompt_token_ids": token_ids},
            sampling_params=self._create_sampling_params(**kwargs),
            lora_request=lora_request,
        )

        loop = asyncio.get_running_loop()
        commit_future = loop.create_future()
        final_future = loop.create_future()
        state = {
            "commit_future": commit_future,
            "final_future": final_future,
            "start_time": time.time(),
            "prompt_text": self.tokenizer.decode(token_ids),
            "prompt_token_ids": list(token_ids),
            "assistant_prefix": assistant_prefix,
            "action_end": action_end,
            "forced_prefix_token_count": len(
                self.tokenizer(assistant_prefix, add_special_tokens=False)["input_ids"]
            ),
        }
        self._action_first_streams[stream_id] = state
        state["task"] = asyncio.create_task(
            self._consume_action_first_stream(
                stream_id=stream_id,
                stream=stream,
                prompt_token_ids=token_ids,
            )
        )
        try:
            return await asyncio.shield(commit_future)
        except BaseException as exc:
            await wait_for_generation_cleanup(
                self.abort_action_first_chat(stream_id), original_error=exc
            )
            raise

    async def finish_action_first_chat(self, stream_id: str) -> Experience:
        """Return the final Experience for an action-first stream."""
        state = self._action_first_streams.get(stream_id)
        if state is None:
            raise KeyError(f"Unknown action-first stream id: {stream_id}")
        try:
            result = await asyncio.shield(state["final_future"])
            await asyncio.shield(state["task"])
            return result
        finally:
            await wait_for_generation_cleanup(
                self.abort_action_first_chat(stream_id), original_error=sys.exc_info()[1]
            )

    async def abort_action_first_chat(self, stream_id: str) -> None:
        """Cancel the producer, release engine work, and forget the stream."""
        state = self._action_first_streams.pop(stream_id, None)
        if state is None:
            return
        task = state["task"]
        unfinished = not task.done()
        if unfinished:
            task.cancel()
        for name in ("commit_future", "final_future"):
            if not state[name].done():
                state[name].cancel()
        try:
            if unfinished:
                await self._abort_generation(stream_id)
        finally:
            await asyncio.gather(task, return_exceptions=True)

    async def _abort_generation(self, request_id: str) -> None:
        result = self.async_llm.abort(request_id)
        if inspect.isawaitable(result):
            await result

    async def _close_generation_stream(self, stream, request_id: str, finished: bool) -> None:
        try:
            if not finished:
                await self._abort_generation(request_id)
        finally:
            await stream.aclose()

    async def encode_text(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """Tokenize text with the rollout model tokenizer."""
        if self.tokenizer is None:
            await self._initialize_tokenizer()
        return self.tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]

    async def generate(self, prompt: str, lora_request=None, **kwargs) -> Sequence[Experience]:
        """Generate a response from the provided prompt in async.

        Args:
            prompt (str): The input prompt.
            kwargs (dict): A dictionary of sampling parameters.

        Returns:
            A list of experiences.
        """
        if self.tokenizer is None:
            await self._initialize_tokenizer()

        max_prompt_tokens = kwargs.pop("max_prompt_tokens", None)
        max_response_tokens = kwargs.pop("max_response_tokens", None)
        thinking_budget_tokens = kwargs.pop("thinking_budget_tokens", None)
        thinking_budget_action_reserve_tokens = kwargs.pop(
            "thinking_budget_action_reserve_tokens", None
        )
        thinking_budget_early_stop_text = kwargs.pop(
            "thinking_budget_early_stop_text", None
        )
        if thinking_budget_tokens is None:
            thinking_budget_tokens = self.config.thinking_budget_tokens
        if thinking_budget_action_reserve_tokens is None:
            thinking_budget_action_reserve_tokens = (
                self.config.thinking_budget_action_reserve_tokens
            )
        if thinking_budget_early_stop_text is None:
            thinking_budget_early_stop_text = self.config.thinking_budget_early_stop_text
        if max_response_tokens is not None and kwargs.get("max_tokens") is None:
            kwargs["max_tokens"] = max_response_tokens

        token_ids, is_valid = self._handle_prompt_truncation(
            prompt,
            max_prompt_tokens=max_prompt_tokens,
        )
        if not is_valid:
            return token_ids

        if thinking_budget_tokens is not None and thinking_budget_tokens > 0:
            return await self._generate_with_thinking_budget(
                prompt_token_ids=token_ids,
                lora_request=lora_request,
                thinking_budget_tokens=thinking_budget_tokens,
                thinking_budget_action_reserve_tokens=thinking_budget_action_reserve_tokens,
                thinking_budget_early_stop_text=(
                    thinking_budget_early_stop_text
                    or DEFAULT_THINKING_BUDGET_EARLY_STOP_TEXT
                ),
                **kwargs,
            )

        output = await self._generate_internal(
            prompt={"prompt_token_ids": token_ids}, lora_request=lora_request, **kwargs
        )
        experiences = [
            Experience(
                tokens=torch.cat(
                    (
                        torch.tensor(output.prompt_token_ids, dtype=torch.int32),
                        torch.tensor(output.outputs[i].token_ids, dtype=torch.int32),
                    )
                ),
                logprobs=_extract_output_logprobs(getattr(output.outputs[i], "logprobs", None)),
                prompt_length=len(output.prompt_token_ids),
                prompt_text=self.tokenizer.decode(output.prompt_token_ids),
                response_text=output.outputs[i].text,
                truncate_status=(
                    "response_truncated"
                    if getattr(output.outputs[i], "finish_reason", None) == "length"
                    else None
                ),
                info={
                    "finish_reason": getattr(output.outputs[i], "finish_reason", None),
                },
            )
            for i in range(len(output.outputs))
        ]
        return experiences

    async def _generate_with_thinking_budget(
        self,
        *,
        prompt_token_ids: Sequence[int],
        lora_request=None,
        thinking_budget_tokens: int,
        thinking_budget_action_reserve_tokens: Optional[int],
        thinking_budget_early_stop_text: str,
        **kwargs,
    ) -> Sequence[Experience]:
        """Generate with a Qwen3-style thinking budget using two vLLM requests.

        When the first request reaches the thinking budget before producing
        ``</think>``, we append a deterministic early-stop bridge and continue
        generation for the final answer/action. The inserted bridge is masked
        out of OPD loss and teacher-logprob supervision.
        """
        if kwargs.get("n", 1) != 1:
            raise RuntimeError("thinking_budget_tokens currently supports n=1 only.")

        max_response_tokens = kwargs.get("max_tokens") or self.config.max_response_tokens
        if max_response_tokens is None:
            max_response_tokens = thinking_budget_tokens + (
                thinking_budget_action_reserve_tokens or 128
            )
        first_max_tokens = max(1, min(thinking_budget_tokens, max_response_tokens))

        first_kwargs = dict(kwargs)
        first_kwargs["max_tokens"] = first_max_tokens
        first_output = await self._generate_internal(
            prompt={"prompt_token_ids": prompt_token_ids},
            lora_request=lora_request,
            **first_kwargs,
        )
        first_seq = first_output.outputs[0]
        first_ids = list(first_seq.token_ids)
        first_logprobs = _extract_output_logprobs(getattr(first_seq, "logprobs", None))
        first_text = getattr(first_seq, "text", "") or ""
        first_finish_reason = getattr(first_seq, "finish_reason", None)

        think_end_id = self._token_id_if_known(QWEN3_THINK_END_TOKEN)
        im_end_id = self._token_id_if_known(QWEN3_IM_END_TOKEN)
        first_finished_response = (
            first_finish_reason == "stop"
            or (im_end_id is not None and im_end_id in first_ids)
        )
        thinking_budget_reached = first_finish_reason == "length"
        think_already_closed = (
            QWEN3_THINK_END_TOKEN in first_text
            or (think_end_id is not None and think_end_id in first_ids)
        )

        if first_finished_response:
            experience = self._build_budget_experience(
                prompt_token_ids=prompt_token_ids,
                response_ids=first_ids,
                response_logprobs=first_logprobs,
                response_text=first_text,
                forced_token_start=None,
                forced_token_count=0,
                finish_reason=first_finish_reason,
                first_finish_reason=first_finish_reason,
                second_finish_reason=None,
                thinking_budget_tokens=thinking_budget_tokens,
                thinking_budget_reached=False,
                thinking_budget_forced_close=False,
                thinking_budget_forced_action_prefix=False,
                thinking_budget_early_stop_type="none",
                thinking_budget_remaining_tokens=0,
            )
            return [experience]

        forced_ids: List[int] = []
        forced_text = ""
        thinking_budget_forced_close = False
        thinking_budget_forced_action_prefix = False
        thinking_budget_early_stop_type = "none"
        after_think = (
            first_text.rsplit(QWEN3_THINK_END_TOKEN, 1)[-1]
            if think_already_closed
            else first_text
        )
        action_already_started = "<action>" in after_think or "</action>" in after_think
        if thinking_budget_reached and not action_already_started:
            if think_already_closed:
                forced_text = _early_stop_text_open_action_only(
                    thinking_budget_early_stop_text
                )
                thinking_budget_early_stop_type = "open_action_only"
            else:
                forced_text = thinking_budget_early_stop_text
                thinking_budget_forced_close = True
                thinking_budget_early_stop_type = "close_think_and_open_action"
            forced_ids = self.tokenizer(  # type: ignore[operator]
                forced_text, add_special_tokens=False
            )["input_ids"]
            thinking_budget_forced_action_prefix = "<action>" in forced_text

        remaining = max_response_tokens - len(first_ids) - len(forced_ids)
        if thinking_budget_action_reserve_tokens is not None:
            remaining = min(remaining, thinking_budget_action_reserve_tokens)
        remaining = max(0, remaining)

        second_ids: List[int] = []
        second_text = ""
        second_logprobs = None
        second_finish_reason = None
        if remaining > 0:
            second_prompt_token_ids = list(prompt_token_ids) + first_ids + forced_ids
            second_kwargs = dict(kwargs)
            second_kwargs["max_tokens"] = remaining
            second_output = await self._generate_internal(
                prompt={"prompt_token_ids": second_prompt_token_ids},
                lora_request=lora_request,
                **second_kwargs,
            )
            second_seq = second_output.outputs[0]
            second_ids = list(second_seq.token_ids)
            second_text = getattr(second_seq, "text", "") or ""
            second_logprobs = _extract_output_logprobs(getattr(second_seq, "logprobs", None))
            second_finish_reason = getattr(second_seq, "finish_reason", None)

        response_ids = first_ids + forced_ids + second_ids
        response_text = f"{first_text}{forced_text}{second_text}"
        response_logprobs = self._concat_budget_logprobs(
            first_logprobs=first_logprobs,
            forced_token_count=len(forced_ids),
            second_logprobs=second_logprobs,
            response_token_count=len(response_ids),
        )
        has_closed_action = "</action>" in response_text
        finish_reason = second_finish_reason or first_finish_reason
        if second_finish_reason == "length" and has_closed_action:
            finish_reason = "length_after_action"

        experience = self._build_budget_experience(
            prompt_token_ids=prompt_token_ids,
            response_ids=response_ids,
            response_logprobs=response_logprobs,
            response_text=response_text,
            forced_token_start=len(first_ids) if forced_ids else None,
            forced_token_count=len(forced_ids),
            finish_reason=finish_reason,
            first_finish_reason=first_finish_reason,
            second_finish_reason=second_finish_reason,
            thinking_budget_tokens=thinking_budget_tokens,
            thinking_budget_reached=thinking_budget_reached,
            thinking_budget_forced_close=thinking_budget_forced_close,
            thinking_budget_forced_action_prefix=thinking_budget_forced_action_prefix,
            thinking_budget_early_stop_type=thinking_budget_early_stop_type,
            thinking_budget_remaining_tokens=remaining,
        )
        return [experience]

    def _build_budget_experience(
        self,
        *,
        prompt_token_ids: Sequence[int],
        response_ids: Sequence[int],
        response_logprobs: Optional[torch.Tensor],
        response_text: str,
        forced_token_start: Optional[int],
        forced_token_count: int,
        finish_reason: Optional[str],
        first_finish_reason: Optional[str],
        second_finish_reason: Optional[str],
        thinking_budget_tokens: int,
        thinking_budget_reached: bool,
        thinking_budget_forced_close: bool,
        thinking_budget_forced_action_prefix: bool,
        thinking_budget_early_stop_type: str,
        thinking_budget_remaining_tokens: int,
    ) -> Experience:
        if response_logprobs is not None and len(response_logprobs) != len(response_ids):
            response_logprobs = torch.zeros(len(response_ids), dtype=torch.float32)

        action_mask = torch.ones(len(response_ids), dtype=torch.bool)
        if forced_token_start is not None and forced_token_count > 0:
            action_mask[
                forced_token_start : forced_token_start + forced_token_count
            ] = False

        was_hard_truncated = (
            finish_reason == "length"
            and "</action>" not in response_text
        )
        experience = Experience(
            tokens=torch.cat(
                (
                    torch.tensor(prompt_token_ids, dtype=torch.int32),
                    torch.tensor(response_ids, dtype=torch.int32),
                )
            ),
            logprobs=response_logprobs,
            action_mask=action_mask,
            prompt_length=len(prompt_token_ids),
            prompt_text=self.tokenizer.decode(prompt_token_ids),  # type: ignore[union-attr]
            response_text=response_text,
            truncate_status=("response_truncated" if was_hard_truncated else None),
            info={
                "finish_reason": finish_reason,
                "first_finish_reason": first_finish_reason,
                "second_finish_reason": second_finish_reason,
                "thinking_budget_tokens": thinking_budget_tokens,
                "thinking_budget_reached": thinking_budget_reached,
                "thinking_budget_forced_close": thinking_budget_forced_close,
                "thinking_budget_forced_action_prefix": thinking_budget_forced_action_prefix,
                "thinking_budget_early_stop_type": thinking_budget_early_stop_type,
                "thinking_budget_forced_token_count": forced_token_count,
                "thinking_budget_remaining_tokens": thinking_budget_remaining_tokens,
                "thinking_budget_action_closed": "</action>" in response_text,
            },
        )
        experience.teacher_logprobs_valid_mask = action_mask.clone()
        return experience

    def _concat_budget_logprobs(
        self,
        *,
        first_logprobs: Optional[torch.Tensor],
        forced_token_count: int,
        second_logprobs: Optional[torch.Tensor],
        response_token_count: int,
    ) -> Optional[torch.Tensor]:
        if first_logprobs is None and second_logprobs is None:
            return None
        parts: List[torch.Tensor] = []
        if first_logprobs is not None:
            parts.append(first_logprobs)
        if forced_token_count > 0:
            parts.append(torch.zeros(forced_token_count, dtype=torch.float32))
        if second_logprobs is not None:
            parts.append(second_logprobs)
        if not parts:
            return torch.zeros(response_token_count, dtype=torch.float32)
        logprobs = torch.cat(parts)
        if len(logprobs) != response_token_count:
            return torch.zeros(response_token_count, dtype=torch.float32)
        return logprobs

    def _token_id_if_known(self, token: str) -> Optional[int]:
        token_id = self.tokenizer.convert_tokens_to_ids(token)  # type: ignore[union-attr]
        if token_id is None:
            return None
        unk_token_id = getattr(self.tokenizer, "unk_token_id", None)
        if token_id == unk_token_id:
            return None
        return int(token_id)

    async def _consume_action_first_stream(
        self,
        *,
        stream_id: str,
        stream,
        prompt_token_ids: Sequence[int],
    ) -> None:
        state = self._action_first_streams[stream_id]
        assistant_prefix = state["assistant_prefix"]
        action_end = state["action_end"]
        commit_future = state["commit_future"]
        final_future = state["final_future"]
        last_output = None
        action = ""
        control_response_text = f"{assistant_prefix}{action_end}"
        parse_failed = True

        try:
            async for request_output in stream:
                last_output = request_output
                seq_output = request_output.outputs[0]
                generated_text = getattr(seq_output, "text", "") or ""
                logical_text = f"{assistant_prefix}{generated_text}"
                parsed_action, parsed_control = parse_committed_action(
                    logical_text,
                    assistant_prefix=assistant_prefix,
                    action_end=action_end,
                )
                if parsed_action is not None and not commit_future.done():
                    action = parsed_action
                    control_response_text = parsed_control or control_response_text
                    parse_failed = action == ""
                    commit_future.set_result(
                        ActionFirstCommit(
                            stream_id=stream_id,
                            action=action,
                            control_response_text=control_response_text,
                            action_commit_latency=time.time() - state["start_time"],
                            action_first_parse_failed=parse_failed,
                            generated_text_at_commit=generated_text,
                            prompt_token_ids=state.get("prompt_token_ids"),
                            prompt_text=state.get("prompt_text"),
                            forced_prefix_token_count=state.get(
                                "forced_prefix_token_count", 0
                            ),
                        )
                    )
                if request_output.finished:
                    break

            if last_output is None:
                raise RuntimeError("[vLLM] Action-first stream produced no outputs.")

            seq_output = last_output.outputs[0]
            generated_text = getattr(seq_output, "text", "") or ""
            if not commit_future.done():
                commit_future.set_result(
                    ActionFirstCommit(
                        stream_id=stream_id,
                        action="",
                        control_response_text=control_response_text,
                        action_commit_latency=time.time() - state["start_time"],
                        action_first_parse_failed=True,
                        generated_text_at_commit=generated_text,
                        prompt_token_ids=state.get("prompt_token_ids"),
                        prompt_text=state.get("prompt_text"),
                        forced_prefix_token_count=state.get("forced_prefix_token_count", 0),
                    )
                )

            if action_end not in f"{assistant_prefix}{generated_text}":
                generated_text = f"{action_end}<think></think>"
                token_ids = self.tokenizer(generated_text, add_special_tokens=False)["input_ids"]
                logprobs = torch.zeros(len(token_ids), dtype=torch.float32)
                action_mask = torch.zeros(len(token_ids), dtype=torch.bool)
                finish_reason = "action_first_parse_failed"
            else:
                token_ids = list(seq_output.token_ids)
                logprobs = _extract_output_logprobs(getattr(seq_output, "logprobs", None))
                action_mask = None
                finish_reason = getattr(seq_output, "finish_reason", None)

            if logprobs is None:
                logprobs = torch.zeros(len(token_ids), dtype=torch.float32)

            experience = Experience(
                tokens=torch.cat(
                    (
                        torch.tensor(prompt_token_ids, dtype=torch.int32),
                        torch.tensor(token_ids, dtype=torch.int32),
                    )
                ),
                logprobs=logprobs,
                action_mask=action_mask,
                prompt_length=len(prompt_token_ids),
                prompt_text=state["prompt_text"],
                response_text=f"{assistant_prefix}{generated_text}",
                truncate_status=("response_truncated" if finish_reason == "length" else None),
                info={
                    "finish_reason": finish_reason,
                    "action_first_stream_id": stream_id,
                    "action_commit_latency": (
                        commit_future.result().action_commit_latency
                        if commit_future.done()
                        else None
                    ),
                    "full_response_latency": time.time() - state["start_time"],
                    "control_response_text": (
                        commit_future.result().control_response_text
                        if commit_future.done()
                        else control_response_text
                    ),
                    "action_first_parse_failed": (
                        commit_future.result().action_first_parse_failed
                        if commit_future.done()
                        else True
                    ),
                    "forced_prefix_token_count": len(
                        self.tokenizer(assistant_prefix, add_special_tokens=False)["input_ids"]
                    ),
                    "generated_suffix_tokens": len(token_ids),
                    **state.get("prompt_window_info", {}),
                },
            )
            final_future.set_result(experience)
        except asyncio.CancelledError:
            for future in (commit_future, final_future):
                if not future.done():
                    future.cancel()
            raise
        except Exception as exc:
            if not commit_future.done():
                commit_future.set_result(
                    ActionFirstCommit(
                        stream_id=stream_id,
                        action="",
                        control_response_text=control_response_text,
                        action_commit_latency=time.time() - state["start_time"],
                        action_first_parse_failed=True,
                        prompt_token_ids=state.get("prompt_token_ids"),
                        prompt_text=state.get("prompt_text"),
                        forced_prefix_token_count=state.get("forced_prefix_token_count", 0),
                    )
                )
            if not final_future.done():
                committed = commit_future.result()
                suffix_text = (
                    committed.control_response_text[len(assistant_prefix) :]
                    if committed.control_response_text.startswith(assistant_prefix)
                    else f"{committed.action}{action_end}"
                )
                suffix_text = f"{suffix_text}<think></think>"
                token_ids = self.tokenizer(suffix_text, add_special_tokens=False)["input_ids"]
                logprobs = torch.zeros(len(token_ids), dtype=torch.float32)
                experience = Experience(
                    tokens=torch.cat(
                        (
                            torch.tensor(prompt_token_ids, dtype=torch.int32),
                            torch.tensor(token_ids, dtype=torch.int32),
                        )
                    ),
                    logprobs=logprobs,
                    action_mask=torch.zeros(len(token_ids), dtype=torch.bool),
                    prompt_length=len(prompt_token_ids),
                    prompt_text=state["prompt_text"],
                    response_text=f"{assistant_prefix}{suffix_text}",
                    truncate_status="response_truncated",
                    info={
                        "finish_reason": "action_first_reasoning_failed",
                        "action_first_error": repr(exc),
                        "action_first_stream_id": stream_id,
                        "action_commit_latency": committed.action_commit_latency,
                        "full_response_latency": time.time() - state["start_time"],
                        "control_response_text": committed.control_response_text,
                        "action_first_parse_failed": committed.action_first_parse_failed,
                        "forced_prefix_token_count": len(
                            self.tokenizer(assistant_prefix, add_special_tokens=False)[
                                "input_ids"
                            ]
                        ),
                        "generated_suffix_tokens": len(token_ids),
                        **state.get("prompt_window_info", {}),
                    },
                )
                final_future.set_result(experience)
        finally:
            await wait_for_generation_cleanup(
                self._close_generation_stream(
                    stream, stream_id, last_output is not None and last_output.finished
                ),
                original_error=sys.exc_info()[1],
            )

    async def chat_mm(
        self, messages: List[Dict], images: List[Image.Image], videos: List[np.ndarray], **kwargs
    ) -> Sequence[Experience]:
        """Chat with the model with a list of messages in async.

        Args:
            messages (List[dict]): The input history messages.
            raw_mm_data (dict): The raw multi-modal data.
            kwargs (dict): A dictionary of sampling parameters.

        Returns:
            A list of experiences.
        """
        if self.processor is None:
            self._initialize_processor()
        messages = convert_messages_to_mm_format(messages)
        prompt = self.apply_chat_template(self.processor, messages)
        return await self.generate_mm(prompt=prompt, images=images, videos=videos, **kwargs)

    async def generate_mm(
        self,
        prompt: str = None,
        images: List[Image.Image] = None,
        videos: List[np.ndarray] = None,
        **kwargs,
    ) -> Sequence[Experience]:
        """Generate a response from the provided prompt in async.

        Args:
            prompt (str): The input prompt.
            images (List): The list of image inputs.
            videos (List): The list of video inputs.

        Returns:
            A list of experiences.
        """
        mm_inputs = build_multi_modal_inputs(
            prompt=prompt,
            images=images,
            videos=videos,
            processor=self.processor,
        )

        vllm_inputs = {
            "prompt": mm_inputs["prompt"],
            "multi_modal_data": mm_inputs["multi_modal_data"],
        }

        output = await self._generate_internal(prompt=vllm_inputs, **kwargs)
        experiences = [
            Experience(
                tokens=torch.cat(
                    (
                        torch.tensor(output.prompt_token_ids, dtype=torch.int32),
                        torch.tensor(output.outputs[i].token_ids, dtype=torch.int32),
                    )
                ),
                logprobs=_extract_output_logprobs(getattr(output.outputs[i], "logprobs", None)),
                prompt_length=len(output.prompt_token_ids),
                prompt_text=mm_inputs["prompt"],
                response_text=output.outputs[i].text,
                multi_modal_inputs=mm_inputs["multi_modal_inputs"],
            )
            for i in range(len(output.outputs))
        ]
        return experiences

    async def logprobs(  # type: ignore [override]
        self,
        token_ids: List[int],
        lora_request=None,
        temperature: Optional[float] = None,
    ) -> torch.Tensor:
        """Calculate the logprobs of the given tokens in async. Please slice the result carefully
        to align with the actual response length.

        Args:
            token_ids (List[int]): The input token ids (seq_length). Please make sure the length of
                it does not exceed `max_model_len - 1`.
            lora_request (LoRARequest, optional): The LoRA request. Defaults to None.
            temperature (float): The temperature for scaling logits.

        Returns:
            A tensor of logprobs (seq_length - 1).
        """
        temperature = temperature if temperature is not None else self.config.temperature
        if temperature is None:
            temperature = 1.0
        kwargs = {
            "n": 1,
            "max_tokens": 1,
            "prompt_logprobs": 0,  # vLLM return `prompt_logprobs + 1` logrpobs for each token
            "temperature": temperature,
        }
        # avoid using prefix cache when calculating logprobs, only for vLLM >= 0.12.0
        if self.logprobs_no_prefix_cache:
            kwargs["skip_reading_prefix_cache"] = True
        output = await self._generate_internal(
            prompt={"prompt_token_ids": token_ids},
            lora_request=lora_request,
            **kwargs,
        )
        return torch.tensor(
            [list(logprob_dict.values())[0].logprob for logprob_dict in output.prompt_logprobs[1:]],
            dtype=torch.float32,
        )

    async def add_lora_adapter(self, lora_request: Any) -> int:
        """Add a LoRA adapter to the vLLM engine.

        Args:
            lora_request (LoRARequest): The LoRA request.

        Returns:
            lora_id (int): The LoRA adapter ID.
        """
        lora_id = await self.async_llm.add_lora(lora_request)
        return lora_id

    async def remove_lora_adapter(self, lora_id: int) -> None:
        """Remove a LoRA adapter from the vLLM engine.

        Args:
            lora_id (int): The LoRA adapter ID.
        """
        await self.async_llm.remove_lora(lora_id)

    async def list_lora_adapters(self) -> Sequence[int]:
        """List all LoRA adapter IDs in the vLLM engine.

        Returns:
            lora_ids (List[int]): The list of LoRA adapter IDs.
        """
        lora_ids = await self.async_llm.list_loras()
        return list(lora_ids)

    async def sample(
        self,
        prompt: Any,
        num_samples: int,
        sampling_params: Any,
        include_prompt_logprobs: bool = False,
        topk_prompt_logprobs: int = 0,
        lora_request: Optional[Any] = None,
    ) -> Any:
        """Tinker compatible sampling interface.

        Args:
            prompt (ModelInput): The input prompt.
            num_samples (int): The number of samples to generate.
            sampling_params (SamplingParams): The sampling parameters.
            include_prompt_logprobs (bool): Whether to include prompt logprobs.
            topk_prompt_logprobs (int): The top-k prompt logprobs to include.
            lora_request (LoRARequest, optional): The LoRA request. Defaults to None.
        Returns:
            SampleResponse: The sample response.
        """
        from tinker.types import SampledSequence, SampleResponse

        params = {
            "max_tokens": sampling_params.max_tokens
            if sampling_params.max_tokens is not None
            else self.config.max_response_tokens,
            "seed": sampling_params.seed if sampling_params.seed is not None else self.config.seed,
            "top_k": sampling_params.top_k,
            "top_p": sampling_params.top_p,
            "temperature": sampling_params.temperature,
            "n": num_samples,
            "prompt_logprobs": (topk_prompt_logprobs if include_prompt_logprobs else None),
            # in vLLM, 0 means only return the chosen token's logprob
            "logprobs": 0,
        }
        if include_prompt_logprobs and self.logprobs_no_prefix_cache:
            params["skip_reading_prefix_cache"] = True
        if sampling_params.stop is not None:
            params["stop"] = sampling_params.stop
        req_output = await self._generate_internal(
            prompt={"prompt_token_ids": prompt.to_ints()},
            lora_request=lora_request,
            **params,
        )
        sequences = []
        # vLLM's prompt_logprobs output does not include a value for the first token.
        # Initialize with [None] to align with the prompt tokens.
        topk_prompt_logprobs_list: List[Optional[List[Tuple[int, float]]]] = [None]
        prompt_logprobs: List[Optional[float]] = [None]

        # collect prompt logprobs
        if include_prompt_logprobs:
            for logprob_dict in req_output.prompt_logprobs[1:]:
                prompt_logprobs.append(next(iter(logprob_dict.values())).logprob)
                if topk_prompt_logprobs > 0:
                    # collect top-k prompt logprobs
                    # logprob_dict: {token_id: Logprob(logprob, rank, ...), ...}
                    logprob_items = list(logprob_dict.items())
                    # sort by Logprob.rank
                    logprob_items_sorted = sorted(logprob_items, key=lambda x: x[1].rank)
                    # pick topk
                    topk = logprob_items_sorted[:topk_prompt_logprobs]
                    # record as (token_id, logprob)
                    topk_prompt_logprobs_list.append(
                        [(token_id, logprob.logprob) for token_id, logprob in topk]
                    )
        # collect response sequences
        for seq_output in req_output.outputs:
            seq = SampledSequence(
                stop_reason="length" if seq_output.finish_reason == "length" else "stop",
                tokens=seq_output.token_ids,
                logprobs=[
                    next(iter(logprob_dict.values())).logprob
                    for logprob_dict in seq_output.logprobs
                ],
            )
            sequences.append(seq)
        return SampleResponse(
            sequences=sequences,
            prompt_logprobs=prompt_logprobs if include_prompt_logprobs else None,
            topk_prompt_logprobs=(
                topk_prompt_logprobs_list
                if include_prompt_logprobs and topk_prompt_logprobs > 0
                else None
            ),
        )

    async def _generate_internal(self, prompt: Any, lora_request=None, **kwargs) -> Any:
        # Send the request to the LLM engine.
        self.request_id += 1
        request_id = str(self.request_id)
        stream = self.async_llm.generate(
            request_id=request_id,
            prompt=prompt,
            sampling_params=self._create_sampling_params(**kwargs),
            lora_request=lora_request,
        )

        finished = False
        try:
            async for request_output in stream:
                if request_output.finished:
                    finished = True
                    return request_output
            raise RuntimeError("[vLLM] The request is not finished. This should not happen.")
        finally:
            await wait_for_generation_cleanup(
                self._close_generation_stream(stream, request_id, finished),
                original_error=sys.exc_info()[1],
            )

    async def shutdown(self):
        """Shutdown the vLLM v1 engine. This kills child processes forked
        by the vLLM engine. If not called, the child processes will be
        orphaned and will not be killed when the parent process exits,
        and they won't be able to be tracked by Ray anymore.
        """
        if self.api_server is not None:
            self.api_server.cancel()
            try:
                await self.api_server
            except asyncio.CancelledError:
                pass
            self.api_server = None
        if hasattr(self.async_llm, "shutdown"):
            self.logger.info("Shutting down vLLM engine")
            self.async_llm.shutdown()

    def _create_sampling_params(self, **kwargs):
        """Create sampling params."""
        if len(kwargs) == 0:
            return self.default_sampling_params
        params = self.default_sampling_params.clone()
        for k, v in kwargs.items():
            if hasattr(params, k):
                setattr(params, k, v)
        return params

    async def _collective_rpc(
        self,
        method: str,
        timeout: Optional[float] = None,
        args: tuple = (),
        kwargs: Optional[dict] = None,
    ):
        if self.use_v1:
            return await self.async_llm.collective_rpc(method, timeout, args, kwargs)
        else:
            return self.async_llm.engine.model_executor.collective_rpc(
                method, timeout, args, kwargs
            )

    async def sync_model(self, model_version: int, weight_source: str = "student") -> int:
        """Sync model weights to vLLM."""
        if self.enable_lora:
            # Revise the lora path; no need to sync weights manually.
            self.default_lora_path = self.default_lora_path.replace(
                f"global_step_{self.model_version}", f"global_step_{model_version}"
            )
            self.logger.info(
                f"Redirect `lora_path` from old_model_version={self.model_version} to {model_version=} successfully."
            )
            lora_int_ids = await self.async_llm.list_loras()
            for lora_id in lora_int_ids:
                await self.async_llm.remove_lora(lora_id)
            await self.async_llm.add_lora(self.get_lora_request(self.default_lora_path))
            self.model_version = model_version
            return model_version
        await self.async_llm.reset_prefix_cache()
        await self._collective_rpc("update_weight", kwargs={"source": weight_source})
        self.logger.info("Sync model weights to vLLM successfully.")
        self.model_version = model_version
        return model_version

    async def init_process_group(
        self,
        master_address: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        group_name: str,
        explorer_name: str,
        backend: str = "nccl",
        timeout: int = 1200,
        state_dict_meta: dict = None,
    ):
        ray_address = os.environ.get("RAY_ADDRESS")
        try:
            import ray

            if ray.is_initialized():
                ray_address = ray.get_runtime_context().gcs_address
        except Exception as exc:
            self.logger.warning(f"Unable to read Ray runtime GCS address: {exc}")
        return await self._collective_rpc(
            "init_process_group",
            args=(
                master_address,
                master_port,
                rank_offset,
                world_size,
                group_name,
                backend,
                timeout,
                state_dict_meta,
                explorer_name,
                self.ray_namespace,
                ray_address,
            ),
        )

    async def run_api_server(self) -> bool:
        """Run the OpenAI API server in a Ray actor.

        Returns:
            success (bool): Whether the API server is started successfully.
        """
        if not self.config.enable_openai_api:
            self.logger.info("OpenAI API server is not enabled. Skipping...")
            return False  # Not enabled

        if self.api_server_host is not None and self.api_server_port is not None:
            self.logger.info("OpenAI API server is already running. Skipping...")
            return True  # already running

        api_server_host, api_server_port = self.get_available_address()
        from trinity.common.models.vllm_patch import get_api_server

        self.api_server = get_api_server(
            self.async_llm,
            host=api_server_host,
            port=api_server_port,
            config=self.config,
            logger=self.logger,
        )
        self.api_server_host = api_server_host
        self.api_server_port = api_server_port
        return True

    def get_api_server_url(self) -> Optional[str]:
        """Get the URL of the OpenAI API server.

        Returns:
            api_url (str): The URL of the OpenAI API server.
        """
        if not self._prepared:
            raise RuntimeError("Model is not prepared. Please call `prepare()` first.")
        if self.api_server_host is None or self.api_server_port is None:
            # openai api is not enabled
            return None
        return f"http://{self.api_server_host}:{self.api_server_port}"

    async def reset_prefix_cache(self) -> None:
        await self.async_llm.reset_prefix_cache()

    def get_model_version(self) -> int:
        return self.model_version

    def get_lora_request(self, lora_path: Optional[str] = None) -> Any:
        from vllm.lora.request import LoRARequest

        assert self.config.lora_modules is not None
        lora_request = LoRARequest(**self.config.lora_modules[0])
        if lora_path is not None:
            self.config.lora_modules[0]["lora_path"] = lora_path  # for consistency
            lora_request.lora_path = lora_path
        return lora_request

    async def get_message_token_len(self, messages) -> int:
        if self.tokenizer is None:
            await self._initialize_tokenizer()
        if self.chat_template is None:
            self.chat_template = self.tokenizer.get_chat_template()
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            chat_template=self.chat_template,
            enable_thinking=self.enable_thinking,
        )
        prompt_token = self.tokenizer(  # type: ignore
            prompt, truncation=False, return_tensors="pt"
        )["input_ids"][0].tolist()
        return len(prompt_token)

    async def sleep(self, level: int = 1) -> None:
        await self.async_llm.sleep(level=level)

    async def wake_up(self) -> None:
        await self.async_llm.wake_up()
