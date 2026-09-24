# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# --------------------- WebShop --------------------- #
WEBSHOP_SYSTEM_PROMPT = """
You are an agent interacting with a virtual text-based web shopping environment to test out your ability. Your job is to follow the Instruction provided and mimic the steps to buy the item that are closest to the Instruction provided.

## Action Format:
You should give both the action_name and action_arg like the format `action_name[action_arg]`. You can execute two types of actions, search and click.
- When the button `[button] Search [button_]` is available in the current observation, you can execute the action <action>search[xxx]</action> (you should type the query you want to search in the square brackets here).
- You can click buttons `[button] xxx [button_]` that is available in the current observation, by execute the action <action>click[xxx]</action>.

Below are some examples of action formats.
- <action>search[white shoes]</action>
- <action>click[Buy Now]</action>

## Notes:
At each step, you should first think then perform action to fulfill the instruction. You should ALWAYS wrap your thinking with the <think> </think> tag and wrap your action with the <action> </action> tag.
You should ALWAYS take one action each step.
You should finish the task and buy the item within 15 steps.
DO NOT try to interact with the user at anytime. Finish the task and buy the item by yourself.
"""

WEBSHOP_ACTION_FIRST_SYSTEM_PROMPT = """
You are an agent interacting with a virtual text-based web shopping environment to test out your ability. Your job is to follow the Instruction provided and mimic the steps to buy the item that are closest to the Instruction provided.

## Action Format:
You should give both the action_name and action_arg like the format `action_name[action_arg]`. You can execute two types of actions, search and click.
- When the button `[button] Search [button_]` is available in the current observation, you can execute the action <action>search[xxx]</action> (you should type the query you want to search in the square brackets here).
- You can click buttons `[button] xxx [button_]` that is available in the current observation, by execute the action <action>click[xxx]</action>.

Below are some examples of action formats.
- <action>search[white shoes]</action>
- <action>click[Buy Now]</action>

## Notes:
At each step, you should perform action to fulfill the instruction. You should ALWAYS wrap your action with the <action> </action> tag.
You should ALWAYS take one action each step.
You should finish the task and buy the item within 15 steps.
DO NOT reason. DO NOT explain.
DO NOT try to interact with the user at anytime. Finish the task and buy the item by yourself.
"""

WEBSHOP_TEMPLATE_NO_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your task is to: {task_description}.
Your current observation is: {current_observation}.
Your admissible actions of the current situation are:
[
{available_actions}
].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

WEBSHOP_ACTION_FIRST_TEMPLATE_NO_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your task is to: {task_description}.
Your current observation is: {current_observation}.
Your admissible actions of the current situation are:
[
{available_actions}
].

Now it's your turn to take one action for the current step.
You should choose an admissible action for current step and present it within <action> </action> tags.
"""

WEBSHOP_ACTION_FIRST_TEMPLATE = """
You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your task is to: {task_description}.
Prior to this step, you have already taken {step_count} step(s). Below are the recent {history_length} observations and the corresponding actions you took:
{action_history}

You are now at step {current_step} and your current observation is:
{current_observation}

Your admissible actions of the current situation are:
[
{available_actions}
].

Now it's your turn to take one action for the current step.
You should choose an admissible action for current step and present it within <action> </action> tags.
"""

WEBSHOP_ACTION_COMPLETION_FAST_TEMPLATE_NO_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your task is to: {task_description}.
Your current observation is: {current_observation}.

Complete the missing current action in this reference transition:
Current observation --[MISSING CURRENT ACTION]--> reference next observation.

The reference next observation is the environment state immediately after the missing current action. It may be a terminal Score page.
Reference next observation:
{reference_next_observation}

If the missing current action is search[...], reconstruct the query most likely to produce the reference next observation. Do not add price or budget terms to the query.

Your admissible actions of the current situation are:
[
{available_actions}
].

Now it's your turn to take one action for the current step. Predict the MISSING CURRENT ACTION that leads to the reference next observation.
You should choose one admissible action and present it within <action> </action> tags.
"""

WEBSHOP_ACTION_COMPLETION_FAST_TEMPLATE = """
You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your task is to: {task_description}.
Prior to this step, you have already taken {step_count} step(s). Below are the recent {history_length} observations and the corresponding actions you took:
{action_history}

You are now at step {current_step} and your current observation is:
{current_observation}

Complete the missing current action in this reference transition:
Current observation --[MISSING CURRENT ACTION]--> reference next observation.

The reference next observation is the environment state immediately after the missing current action. It may be a terminal Score page.
Reference next observation:
{reference_next_observation}

If the missing current action is search[...], reconstruct the query most likely to produce the reference next observation. Do not add price or budget terms to the query.

Your admissible actions of the current situation are:
[
{available_actions}
].

Now it's your turn to take one action for the current step. Predict the MISSING CURRENT ACTION that leads to the reference next observation.
You should choose one admissible action and present it within <action> </action> tags.
"""


WEBSHOP_TEMPLATE = """
You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your task is to: {task_description}.
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}.
Your admissible actions of the current situation are:
[
{available_actions}
].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

HISTORY_LENGTH = 2
MEMORY_FORMAT = "[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"
_TOKENIZER_CACHE = {}


def parse_action(response: str) -> str:
    try:
        return response.split("<action>")[1].split("</action>")[0].strip()
    except Exception as e:
        print(f"Error parsing action: {e}, response = {response}")
        return ""


def validate_action(action: str, available_actions: dict):
    pattern = re.compile(r"(.+)\[(.+)\]")
    match = re.match(pattern, action)
    if match is None:
        action_name = action
        action_arg = None
    else:
        action_name, action_arg = match.groups()

    if action_arg is not None:
        action_arg = action_arg.lower()

    if (
        action_name == "search"
        and action_arg is not None
        and action_arg != ""
        and available_actions.get("has_search_bar", False)
    ):
        return True, ""
    if action_name == "click" and action_arg in available_actions.get("clickables", []):
        return True, ""

    if action_name == "search":
        if action_arg == "" or action_arg is None:
            return (
                False,
                "Invalid action, please type in the query you want to search in the square brackets here.",
            )
        return (
            False,
            "Can not perform search action without search bar. Please click the Back to Search button first.",
        )

    if action_name == "click" and action_arg not in available_actions.get("clickables", []):
        return (
            False,
            "Incorrect action format, make sure you have the correct button name that is "
            f"within the current page. The buttons you can click now are: {available_actions.get('clickables', [])}",
        )

    return (
        False,
        "Invalid action. You should wrap your action with the <action> </action> tag and follow the action format.",
    )


def format_observation(observation: str) -> str:
    return observation.strip()


def reward_to_score(reward: float) -> float:
    """Convert WebShop reward to the paper's 0-100 task score scale."""
    score = float(reward)
    if score <= 1.0:
        score *= 100.0
    return max(0.0, min(100.0, score))


def score_to_success(score: float) -> bool:
    return score >= 99.999


def _compact_text(text: str) -> str:
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def _extract_task_description(observation: str) -> str:
    """Extract the instruction text from a WebShop observation."""
    lines = [line.strip() for line in observation.splitlines()]
    try:
        instruction_idx = lines.index("Instruction:")
    except ValueError:
        return _compact_text(observation)

    task_lines = []
    for line in lines[instruction_idx + 1 :]:
        if not line:
            continue
        if line.startswith("[button]"):
            break
        task_lines.append(line)

    return " ".join(task_lines).strip() or _compact_text(observation)


def _format_history(observation: str, step_num: int, action: str) -> str:
    return MEMORY_FORMAT.format(
        step_num=step_num,
        obs=_compact_text(observation),
        act=action,
    )


def _format_available_actions(available_actions: dict) -> str:
    formatted_actions = []
    if available_actions.get("has_search_bar", False):
        formatted_actions.append("search[<query>]")
    for clickable in available_actions.get("clickables", []):
        formatted_actions.append(f"click[{clickable}]")
    return "\n".join(formatted_actions)


_WEBSHOP_BUTTON_LINE = re.compile(
    r"^\s*\[button\]\s*(.*?)\s*\[button_\]\s*$",
    re.IGNORECASE,
)
_WEBSHOP_ACTION_LINE = re.compile(r"^\s*(?:click|search)\[(.*?)\]\s*$", re.IGNORECASE)
_WEBSHOP_NAMED_ACTION_LINE = re.compile(
    r"^\s*(click|search)\[(.*?)\]\s*$", re.IGNORECASE
)
_WEBSHOP_CONTROL_BUTTONS = {
    "< prev",
    "back to search",
    "buy now",
    "description",
    "features",
    "next >",
    "reviews",
    "search",
}
_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}


def _webshop_relevance_tokens(text: str) -> set[str]:
    normalized = str(text).casefold()
    for word, number in _NUMBER_WORDS.items():
        normalized = re.sub(rf"\b{word}\b", f" {number} ", normalized)
    return set(re.findall(r"[a-z0-9]+", normalized))


def _compact_webshop_state_for_prompt(
    *,
    task_description: str,
    observation: str,
    available_actions: str = "",
    max_dynamic_buttons: int,
    required_actions: Optional[List[str]] = None,
) -> Tuple[str, str, dict]:
    """Prune huge option grids while retaining controls and relevant choices."""

    task_tokens = _webshop_relevance_tokens(task_description)
    observation_lines = str(observation).splitlines()
    candidates: Dict[str, Tuple[int, int, str]] = {}

    def add_candidate(label: str, position: int) -> None:
        key = " ".join(label.split()).casefold()
        if not key or key in candidates:
            return
        label_tokens = _webshop_relevance_tokens(label)
        overlap = task_tokens & label_tokens
        numeric_overlap = {
            token for token in overlap if token.isdigit()
        }
        score = 10 * len(numeric_overlap) + len(overlap)
        candidates[key] = (score, position, label)

    for position, line in enumerate(observation_lines):
        match = _WEBSHOP_BUTTON_LINE.match(line)
        if match:
            add_candidate(match.group(1), position)
    action_lines = str(available_actions).splitlines()
    for position, line in enumerate(action_lines, start=len(observation_lines)):
        match = _WEBSHOP_ACTION_LINE.match(line)
        if match:
            add_candidate(match.group(1), position)

    controls = {key for key in candidates if key in _WEBSHOP_CONTROL_BUTTONS}
    required_keys: set[str] = set()
    for action in required_actions or []:
        match = _WEBSHOP_NAMED_ACTION_LINE.fullmatch(str(action or ""))
        if not match:
            continue
        action_name = match.group(1).casefold()
        action_arg = " ".join(match.group(2).split()).casefold()
        if action_name == "search":
            # WebShop exposes search as a generic admissible action even when
            # the reference trajectory contains a concrete query.
            required_keys.update({"search", "<query>"})
        elif action_arg:
            required_keys.add(action_arg)
    ranked = sorted(
        (item for key, item in candidates.items() if key not in controls),
        key=lambda item: (-item[0], item[1], item[2].casefold()),
    )
    selected = controls | required_keys | {
        " ".join(label.split()).casefold()
        for _score, _position, label in ranked[:max_dynamic_buttons]
    }

    compact_observation: List[str] = []
    omitted_run = 0

    def flush_omitted() -> None:
        nonlocal omitted_run
        if omitted_run:
            compact_observation.append(
                f"  [... {omitted_run} less relevant buttons omitted ...]"
            )
            omitted_run = 0

    skipping_instruction = False
    for line in observation_lines:
        if line.strip().casefold() == "instruction:":
            flush_omitted()
            skipping_instruction = True
            continue
        if skipping_instruction:
            if line.lstrip().startswith("[button]"):
                skipping_instruction = False
            else:
                continue
        match = _WEBSHOP_BUTTON_LINE.match(line)
        if match:
            key = " ".join(match.group(1).split()).casefold()
            if key not in selected:
                omitted_run += 1
                continue
        flush_omitted()
        compact_observation.append(line)
    flush_omitted()

    compact_actions: List[str] = []
    omitted_actions = 0
    for line in action_lines:
        match = _WEBSHOP_ACTION_LINE.match(line)
        if match:
            key = " ".join(match.group(1).split()).casefold()
            if key not in selected:
                omitted_actions += 1
                continue
        compact_actions.append(line)
    if omitted_actions:
        compact_actions.append(
            f"[... {omitted_actions} less relevant actions omitted ...]"
        )

    return "\n".join(compact_observation), "\n".join(compact_actions), {
        "original_buttons": len(candidates),
        "kept_buttons": len(selected),
        "omitted_buttons": max(0, len(candidates) - len(selected)),
        "button_limit": max_dynamic_buttons,
        "required_action_keys": sorted(required_keys),
        "required_action_keys_present": sorted(required_keys & set(candidates)),
    }


def _get_cached_tokenizer(model_config: Any):
    model_path = getattr(model_config, "model_path", None)
    if not model_path:
        return None
    cache_key = str(model_path)
    if cache_key not in _TOKENIZER_CACHE:
        from transformers import AutoTokenizer

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        tokenizer = AutoTokenizer.from_pretrained(
            cache_key,
            trust_remote_code=True,
            use_fast=False,
        )
        _TOKENIZER_CACHE[cache_key] = tokenizer
    return _TOKENIZER_CACHE[cache_key]


def _render_chat_prompt(messages: List[dict], model_config: Any) -> str:
    tokenizer = _get_cached_tokenizer(model_config)
    if tokenizer is None:
        return "\n".join(str(message.get("content", "")) for message in messages)

    chat_template = getattr(model_config, "chat_template", None)
    if chat_template is None:
        chat_template = tokenizer.get_chat_template()
    if messages[-1]["role"] == "assistant":
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            continue_final_message=True,
            chat_template=chat_template,
        )
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        chat_template=chat_template,
        enable_thinking=getattr(model_config, "enable_thinking", None),
    )


def _count_chat_prompt_tokens(messages: List[dict], model_config: Any) -> int:
    tokenizer = _get_cached_tokenizer(model_config)
    prompt = _render_chat_prompt(messages, model_config)
    if tokenizer is None:
        return len(prompt)
    return len(tokenizer(prompt, truncation=False)["input_ids"])


def build_webshop_turn_messages(
    *,
    base_messages: List[dict],
    history: List[str],
    task_description: str,
    step_count: int,
    current_step: int,
    current_observation: str,
    available_actions: str,
    model_config: Any = None,
    max_prompt_tokens: Optional[int] = None,
    enable_state_compaction: bool = False,
    template_no_his: str = WEBSHOP_TEMPLATE_NO_HIS,
    template: str = WEBSHOP_TEMPLATE,
) -> Tuple[List[dict], dict]:
    """Build WebShop messages with all fitting observation-action history.

    Keep all history by default, then drop the oldest observation-action
    entries if needed. Structural state compaction is an explicit opt-in;
    paper experiments retain the original WebShop state and action space.
    """

    selected_history = list(history)
    selected_observation = current_observation
    selected_actions = available_actions
    dropped_history = 0
    state_compacted = False
    state_compaction_info: dict = {}
    prompt_tokens = None

    def render() -> Tuple[List[dict], Optional[int]]:
        if len(selected_history) == 0:
            user_content = template_no_his.format(
                task_description=task_description,
                current_observation=selected_observation,
                available_actions=selected_actions,
            )
        else:
            user_content = template.format(
                task_description=task_description,
                step_count=step_count,
                history_length=len(selected_history),
                action_history="\n".join(selected_history),
                current_step=current_step,
                current_observation=selected_observation,
                available_actions=selected_actions,
            )

        messages = [dict(message) for message in base_messages] + [
            {"role": "user", "content": user_content}
        ]
        if model_config is None or max_prompt_tokens is None:
            return messages, None
        return messages, _count_chat_prompt_tokens(messages, model_config)

    messages, prompt_tokens = render()
    while (
        max_prompt_tokens is not None
        and prompt_tokens is not None
        and prompt_tokens > max_prompt_tokens
        and selected_history
    ):
        selected_history = selected_history[1:]
        dropped_history += 1
        messages, prompt_tokens = render()

    if (
        enable_state_compaction
        and max_prompt_tokens is not None
        and prompt_tokens is not None
        and prompt_tokens > max_prompt_tokens
    ):
        for button_limit in (128, 64, 32, 16, 8, 4):
            selected_observation, selected_actions, state_compaction_info = (
                _compact_webshop_state_for_prompt(
                    task_description=task_description,
                    observation=current_observation,
                    available_actions=available_actions,
                    max_dynamic_buttons=button_limit,
                )
            )
            state_compacted = True
            messages, prompt_tokens = render()
            if prompt_tokens <= max_prompt_tokens:
                break

    return messages, {
        "history_length": len(selected_history),
        "dropped_history": dropped_history,
        "state_compacted": state_compacted,
        "state_compaction_info": state_compaction_info,
        "prompt_tokens_estimate": prompt_tokens,
        "prompt_over_budget": bool(
            max_prompt_tokens is not None
            and prompt_tokens is not None
            and prompt_tokens > max_prompt_tokens
        ),
    }


def build_webshop_action_completion_messages(
    *,
    base_messages: List[dict],
    history: List[str],
    task_description: str,
    step_count: int,
    current_step: int,
    current_observation: str,
    available_actions: str,
    reference_next_observation: str,
    required_action: str = "",
    model_config: Any = None,
    max_prompt_tokens: Optional[int] = None,
    enable_state_compaction: bool = False,
    template_no_his: str = WEBSHOP_ACTION_COMPLETION_FAST_TEMPLATE_NO_HIS,
    template: str = WEBSHOP_ACTION_COMPLETION_FAST_TEMPLATE,
) -> Tuple[List[dict], dict]:
    """Build a one-step inverse-dynamics prompt without leaking expert actions.

    The model sees the state before and immediately after the hidden current
    expert action. As in next-action prediction, oldest real-history turns are
    removed first. Structural compaction is opt-in so both proxy tasks use the
    same WebShop history truncation behavior by default.
    """

    selected_history = list(history)
    selected_current_observation = current_observation
    selected_actions = available_actions
    original_next_observation = str(reference_next_observation).strip()
    selected_next_observation = original_next_observation
    original_history_length = len(selected_history)
    dropped_history = 0
    next_observation_truncated = False
    state_compacted = False
    current_state_compaction_info: dict = {}
    next_state_compaction_info: dict = {}
    prompt_tokens = None

    def render() -> Tuple[List[dict], Optional[int]]:
        common = {
            "task_description": task_description,
            "current_observation": selected_current_observation,
            "available_actions": selected_actions,
            "reference_next_observation": selected_next_observation,
        }
        if selected_history:
            user_content = template.format(
                step_count=step_count,
                history_length=len(selected_history),
                action_history="\n".join(selected_history),
                current_step=current_step,
                **common,
            )
        else:
            user_content = template_no_his.format(**common)
        messages = [dict(message) for message in base_messages] + [
            {"role": "user", "content": user_content}
        ]
        if model_config is None or max_prompt_tokens is None:
            return messages, None
        return messages, _count_chat_prompt_tokens(messages, model_config)

    messages, prompt_tokens = render()
    if max_prompt_tokens is not None and prompt_tokens is not None:
        while prompt_tokens > max_prompt_tokens and selected_history:
            selected_history.pop(0)
            dropped_history += 1
            messages, prompt_tokens = render()

        if prompt_tokens > max_prompt_tokens and enable_state_compaction:
            for button_limit in (128, 64, 32, 16, 8, 4):
                (
                    selected_current_observation,
                    selected_actions,
                    current_state_compaction_info,
                ) = _compact_webshop_state_for_prompt(
                    task_description=task_description,
                    observation=current_observation,
                    available_actions=available_actions,
                    max_dynamic_buttons=button_limit,
                    required_actions=[required_action] if required_action else None,
                )
                (
                    selected_next_observation,
                    _unused_actions,
                    next_state_compaction_info,
                ) = _compact_webshop_state_for_prompt(
                    task_description=task_description,
                    observation=original_next_observation,
                    max_dynamic_buttons=button_limit,
                )
                state_compacted = True
                messages, prompt_tokens = render()
                if prompt_tokens <= max_prompt_tokens:
                    break

    tokenizer = _get_cached_tokenizer(model_config) if model_config is not None else None
    next_observation_tokens = (
        len(
            tokenizer(
                selected_next_observation,
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
        )
        if tokenizer is not None
        else None
    )

    return messages, {
        "history_length": len(selected_history),
        "original_history_length": original_history_length,
        "dropped_history": dropped_history,
        "state_compacted": state_compacted,
        "current_state_compaction_info": current_state_compaction_info,
        "next_state_compaction_info": next_state_compaction_info,
        "next_observation_truncated": next_observation_truncated,
        "next_observation_tokens": next_observation_tokens,
        # Compatibility aliases for existing monitoring and artifact readers.
        "future_steps_shown": int(bool(selected_next_observation)),
        "original_future_steps": int(bool(original_next_observation)),
        "dropped_future_steps": 0,
        "future_truncated": next_observation_truncated,
        "future_tokens": next_observation_tokens,
        "prompt_tokens_estimate": prompt_tokens,
        "prompt_over_budget": bool(
            max_prompt_tokens is not None
            and prompt_tokens is not None
            and prompt_tokens > max_prompt_tokens
        ),
    }


def _create_webshop_env():
    # WebShop is distributed as a checkout rather than an installable wheel.
    # Honor its configured root before importing the environment package.
    configured_root = os.environ.get("WEBSHOP_PATH")
    if configured_root:
        import sys

        import_root = str(Path(configured_root).expanduser().resolve())
        if import_root not in sys.path:
            sys.path.insert(0, import_root)
    try:
        import gym  # type: ignore[import-not-found]
        from web_agent_site.envs import WebAgentTextEnv  # type: ignore[import-not-found]  # noqa: F401
        import web_agent_site.engine.engine as webshop_engine
        import web_agent_site.envs.web_agent_text_env as webshop_text_env
        import web_agent_site.utils as webshop_utils
    except Exception as e:
        raise ImportError(
            f"Error importing WebAgentTextEnv {e}. "
            "Please make sure you have installed the web_agent_site package, "
            "following the instructions in https://github.com/princeton-nlp/WebShop"
        ) from e

    webshop_path = (
        Path(configured_root).expanduser().resolve()
        if configured_root
        else Path(webshop_utils.__file__).resolve().parents[1]
    )
    full_items_path = webshop_path / "data" / "items_shuffle.json"
    full_attrs_path = webshop_path / "data" / "items_ins_v2.json"
    if not full_items_path.is_file() or not full_attrs_path.is_file():
        raise FileNotFoundError(
            "The reported WebShop protocol requires the full product catalog: "
            f"{full_items_path} and {full_attrs_path}. Set WEBSHOP_PATH to the "
            "checkout containing these files; see README.md."
        )
    webshop_utils.DEFAULT_FILE_PATH = str(full_items_path)
    webshop_utils.DEFAULT_ATTR_PATH = str(full_attrs_path)
    webshop_engine.DEFAULT_FILE_PATH = str(full_items_path)
    webshop_engine.DEFAULT_ATTR_PATH = str(full_attrs_path)
    webshop_text_env.DEFAULT_FILE_PATH = str(full_items_path)

    # Upstream WebShop samples each goal's price bound before applying its own
    # fixed shuffle seed. Freeze that construction without perturbing random
    # state used elsewhere by Trinity or model sampling.
    goal_seed = int(os.environ.get("WEBSHOP_GOAL_SEED", "233"))
    random_state = random.getstate()
    try:
        random.seed(goal_seed)
        env = gym.make(
            "WebAgentTextEnv-v0",
            observation_mode="text_rich",
            # The upstream constructor binds its default at import time.
            # Pass this explicitly so an unmodified checkout uses the full
            # catalog even if its source defaults to the 1k debug subset.
            file_path=str(full_items_path),
            num_products=None,
            human_goals=True,
        )
    finally:
        random.setstate(random_state)
    env.unwrapped.causal_opd_goal_seed = goal_seed
    return env


