import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# --------------------- ScienceWorld --------------------- #
SCIWORLD_SYSTEM_PROMPT = """
You are an agent, your job is to do some scientific experiment in a virtual text-based environment.

## Notes:
At each step, you should first think then perform action to fulfill the instruction. You should ALWAYS wrap your thinking with the <think> </think> tag and wrap your action with the <action> </action> tag.
You should ALWAYS take one action each step.
DO NOT try to interact with the user at anytime. Finish the task by yourself.

## Action Format:
Below are the available commands you can use:
    open OBJ: open a container
    close OBJ: close a container
    activate OBJ: activate a device
    deactivate OBJ: deactivate a device
    connect OBJ to OBJ: connect electrical components
    disconnect OBJ: disconnect electrical components
    use OBJ [on OBJ]: use a device/item
    look around: describe the current room
    examine OBJ: describe an object in detail
    look at OBJ: describe a container's contents
    read OBJ: read a note or book
    move OBJ to OBJ: move an object to a container
    pick up OBJ: move an object to the inventory
    pour OBJ into OBJ: pour a liquid into a container
    mix OBJ: chemically mix a container
    teleport to LOC: teleport to a specific room
    focus on OBJ: signal intent on a task object
    wait: task no action for 10 steps
    wait1: task no action for a step

For example your output should be like this:
<think> Now I will check the bedroom ... </think><action>teleport to bedroom</action>
"""

SCIWORLD_ACTION_FIRST_SYSTEM_PROMPT = """
You are an agent, your job is to do some scientific experiment in a virtual text-based environment.

## Notes:
At each step, you should perform action to fulfill the instruction. You should ALWAYS wrap your action with the <action> </action> tag.
You should ALWAYS take one action each step.
DO NOT reason. DO NOT explain. DO NOT try to interact with the user at anytime. Finish the task by yourself.

## Action Format:
Below are the available commands you can use:
    open OBJ: open a container
    close OBJ: close a container
    activate OBJ: activate a device
    deactivate OBJ: deactivate a device
    connect OBJ to OBJ: connect electrical components
    disconnect OBJ: disconnect electrical components
    use OBJ [on OBJ]: use a device/item
    look around: describe the current room
    examine OBJ: describe an object in detail
    look at OBJ: describe a container's contents
    read OBJ: read a note or book
    move OBJ to OBJ: move an object to a container
    pick up OBJ: move an object to the inventory
    pour OBJ into OBJ: pour a liquid into a container
    mix OBJ: chemically mix a container
    teleport to LOC: teleport to a specific room
    focus on OBJ: signal intent on a task object
    wait: task no action for 10 steps
    wait1: task no action for a step

For example your output should be like this:
<action>teleport to bedroom</action>
"""

SCIWORLD_TEMPLATE_NO_HIS = """
Your ScienceWorld task is: {task_description}
Your current observation is: {current_observation}
Available action commands: [{action_templates}]
Available objects you can interact with: [{objects}]

Now it's your turn to take an action. Combine an action command with appropriate object(s) to form a valid action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose a valid action for the current step and present it within <action> </action> tags.
"""

SCIWORLD_TEMPLATE = """
Your ScienceWorld task is: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Available action commands: [{action_templates}]
Available objects you can interact with: [{objects}]

Now it's your turn to take an action. Combine an action command with appropriate object(s) to form a valid action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose a valid action for the current step and present it within <action> </action> tags.
"""

SCIWORLD_ACTION_FIRST_TEMPLATE_NO_HIS = """
Your ScienceWorld task is: {task_description}
Your current observation is: {current_observation}
Available action commands: [{action_templates}]
Available objects you can interact with: [{objects}]

Now it's your turn to take an action. Combine an action command with appropriate object(s) to form a valid action.
You should choose a valid action for the current step and present it within <action> </action> tags.
"""

SCIWORLD_ACTION_FIRST_TEMPLATE = """
Your ScienceWorld task is: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Available action commands: [{action_templates}]
Available objects you can interact with: [{objects}]

Now it's your turn to take an action. Combine an action command with appropriate object(s) to form a valid action.
You should choose a valid action for the current step and present it within <action> </action> tags.
"""

SCIWORLD_ACTION_COMPLETION_FAST_TEMPLATE_NO_HIS = """
Your ScienceWorld task is: {task_description}
Your current observation is: {current_observation}

Complete the missing current action in this reference transition:
Current observation --[MISSING CURRENT ACTION]--> reference next observation.

The reference next observation is the environment state immediately after the missing current action. It may be a terminal state.
Reference next observation:
{reference_next_observation}

Available action commands: [{action_templates}]
Available objects you can interact with: [{objects}]

Now it's your turn to take one action for the current step. Predict the MISSING CURRENT ACTION that leads to the reference next observation.
Combine an action command with appropriate object(s), then present exactly one action within <action> </action> tags.
"""

SCIWORLD_ACTION_COMPLETION_FAST_TEMPLATE = """
Your ScienceWorld task is: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}

Complete the missing current action in this reference transition:
Current observation --[MISSING CURRENT ACTION]--> reference next observation.

The reference next observation is the environment state immediately after the missing current action. It may be a terminal state.
Reference next observation:
{reference_next_observation}

Available action commands: [{action_templates}]
Available objects you can interact with: [{objects}]

Now it's your turn to take one action for the current step. Predict the MISSING CURRENT ACTION that leads to the reference next observation.
Combine an action command with appropriate object(s), then present exactly one action within <action> </action> tags.
"""


def parse_action(response: str) -> str:
    try:
        return response.split("<action>")[1].split("</action>")[0].strip()
    except Exception as e:
        print(f"Error parsing action: {e}, response = {response}")
        return ""


def format_observation(observation: str) -> str:
    return observation.strip()


def normalize_score(score: float) -> float:
    return max(0.0, min(100.0, float(score)))


def score_to_success(score: float) -> bool:
    return normalize_score(score) >= 99.999


HISTORY_LENGTH = 2
MEMORY_FORMAT = "[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"
_TOKENIZER_CACHE = {}


def _extract_task(task_description: str) -> str:
    return task_description.strip()


def _format_history(observation: str, step_num: int, act: str) -> str:
    return MEMORY_FORMAT.format(step_num=step_num, obs=observation.strip(), act=act)


def _get_cached_tokenizer(model_config: Any):
    model_path = getattr(model_config, "model_path", None)
    if not model_path:
        return None
    cache_key = str(model_path)
    if cache_key not in _TOKENIZER_CACHE:
        from transformers import AutoTokenizer

        import os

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


def build_scienceworld_turn_messages(
    *,
    base_messages: List[dict],
    history: List[str],
    task_description: str,
    step_count: int,
    current_step: int,
    current_observation: str,
    admissible_actions: str = "",
    action_templates: str = "",
    objects: str = "",
    model_config: Any = None,
    max_prompt_tokens: Optional[int] = None,
    template_no_his: str = SCIWORLD_TEMPLATE_NO_HIS,
    template: str = SCIWORLD_TEMPLATE,
) -> Tuple[List[dict], dict]:
    """Build ScienceWorld messages with all fitting observation-action history."""

    selected_history = list(history)
    dropped_history = 0
    prompt_tokens = None

    while True:
        format_kwargs = {
            "task_description": task_description,
            "step_count": step_count,
            "history_length": len(selected_history),
            "action_history": "\n".join(selected_history),
            "current_step": current_step,
            "current_observation": current_observation,
            "admissible_actions": admissible_actions,
            "action_templates": action_templates,
            "objects": objects,
        }
        if len(selected_history) == 0:
            user_content = template_no_his.format(**format_kwargs)
        else:
            user_content = template.format(**format_kwargs)

        messages = [dict(message) for message in base_messages] + [
            {"role": "user", "content": user_content}
        ]

        if model_config is None or max_prompt_tokens is None:
            prompt_tokens = None
            break

        prompt_tokens = _count_chat_prompt_tokens(messages, model_config)
        if prompt_tokens <= max_prompt_tokens or not selected_history:
            break

        selected_history = selected_history[1:]
        dropped_history += 1

    return messages, {
        "prompt_tokens_estimate": prompt_tokens,
        "history_total": len(history),
        "history_kept": len(selected_history),
        "history_dropped": dropped_history,
        "history_window": "all_fit",
        "max_prompt_tokens": max_prompt_tokens,
    }


def build_scienceworld_action_completion_messages(
    *,
    base_messages: List[dict],
    history: List[str],
    task_description: str,
    step_count: int,
    current_step: int,
    current_observation: str,
    action_templates: str,
    objects: str,
    reference_next_observation: str,
    model_config: Any = None,
    max_prompt_tokens: Optional[int] = None,
    template_no_his: str = SCIWORLD_ACTION_COMPLETION_FAST_TEMPLATE_NO_HIS,
    template: str = SCIWORLD_ACTION_COMPLETION_FAST_TEMPLATE,
) -> Tuple[List[dict], dict]:
    """Build a one-step inverse-dynamics prompt without exposing the action.

    This follows the same overflow policy as ScienceWorld next-action prompts:
    repeatedly discard the oldest real history turn while preserving the
    current state, compact action space, and reference next observation.
    """

    selected_history = list(history)
    original_history_length = len(selected_history)
    dropped_history = 0
    prompt_tokens = None

    def render() -> Tuple[List[dict], Optional[int]]:
        values = {
            "task_description": task_description,
            "step_count": step_count,
            "history_length": len(selected_history),
            "action_history": "\n".join(selected_history),
            "current_step": current_step,
            "current_observation": current_observation,
            "action_templates": action_templates,
            "objects": objects,
            "reference_next_observation": reference_next_observation,
        }
        selected_template = template if selected_history else template_no_his
        messages = [dict(message) for message in base_messages] + [
            {"role": "user", "content": selected_template.format(**values)}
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
        selected_history.pop(0)
        dropped_history += 1
        messages, prompt_tokens = render()

    return messages, {
        "history_length": len(selected_history),
        "original_history_length": original_history_length,
        "dropped_history": dropped_history,
        "prompt_tokens_estimate": prompt_tokens,
        "prompt_over_budget": bool(
            max_prompt_tokens is not None
            and prompt_tokens is not None
            and prompt_tokens > max_prompt_tokens
        ),
        "max_prompt_tokens": max_prompt_tokens,
    }


def _parse_task_config(task_desc: Any) -> Dict[str, Any]:
    if isinstance(task_desc, dict):
        return task_desc
    if isinstance(task_desc, str):
        return json.loads(task_desc)
    raise TypeError(f"Unsupported ScienceWorld task description type: {type(task_desc)}")


def _get_admissible_commands(info: Dict[str, Any]) -> List[str]:
    commands = info.get("valid", [])
    if isinstance(commands, str):
        return [commands] if commands else []
    if commands and isinstance(commands[0], list):
        commands = commands[0]
    return [cmd for cmd in commands if cmd]


def _format_admissible_actions(info: Dict[str, Any]) -> str:
    return ", ".join(f"'{cmd}'" for cmd in _get_admissible_commands(info))


def _format_compact_action_items(items: List[str]) -> str:
    return ", ".join(f"'{item}'" for item in items if item and item != "help")


def _get_compact_action_info(env) -> Tuple[List[str], List[str]]:
    """Get compact action representation: templates + objects separately.

    ScienceWorld's get_valid_action_object_combinations() returns ~1162 full
    combinations per step, which easily exceeds token limits. Instead, we use
    get_possible_actions() (~23 templates) and get_possible_objects() (~20 objects)
    which together are ~50 items — about 25x smaller.
    """
    try:
        actions = env.get_possible_actions()
    except AttributeError:
        actions = env.getPossibleActions()

    try:
        objects = env.get_possible_objects()
    except AttributeError:
        objects = env.getPossibleObjects()

    if isinstance(actions, str):
        actions = [actions] if actions else []
    if isinstance(objects, str):
        objects = [objects] if objects else []

    return actions, objects


def _create_scienceworld_env(
    task_desc: Any,
    *,
    max_env_steps: int = 30,
    generate_gold_path: bool = False,
):
    spec = _scienceworld_env_spec(task_desc, max_env_steps=max_env_steps)
    env = _new_scienceworld_env(spec)
    _load_scienceworld_task(
        env,
        task_desc,
        max_env_steps=max_env_steps,
        generate_gold_path=generate_gold_path,
    )
    return env


def _scienceworld_env_spec(task_desc: Any, *, max_env_steps: int = 30) -> Dict[str, Any]:
    task_config = _parse_task_config(task_desc)
    jar_path = task_config.get("jar_path", "")
    if not jar_path or not Path(jar_path).exists():
        import scienceworld

        jar_path = str(Path(scienceworld.__file__).with_name("scienceworld.jar"))
    env_step_limit = max(task_config.get("env_step_limit", 100), max_env_steps + 5)
    return {
        "jar_path": jar_path,
        "env_step_limit": env_step_limit,
    }


def _scienceworld_env_cache_key(
    task_desc: Any, *, max_env_steps: int = 30
) -> Tuple[str, int]:
    spec = _scienceworld_env_spec(task_desc, max_env_steps=max_env_steps)
    return (spec["jar_path"], int(spec["env_step_limit"]))


def _new_scienceworld_env(spec: Dict[str, Any]):
    import os

    java_opts = os.environ.get("JAVA_TOOL_OPTIONS", "")
    if "-XX:+PerfDisableSharedMem" not in java_opts:
        os.environ["JAVA_TOOL_OPTIONS"] = (
            f"-XX:+PerfDisableSharedMem {java_opts}".strip()
        )

    try:
        from scienceworld import ScienceWorldEnv
    except Exception as e:
        raise ImportError(
            f"Error importing ScienceWorldEnv: {e}. "
            "Please make sure the scienceworld package is installed successfully: "
            "https://github.com/allenai/ScienceWorld"
        ) from e

    return ScienceWorldEnv(
        "",
        spec["jar_path"],
        envStepLimit=int(spec["env_step_limit"]),
    )


def _load_scienceworld_task(
    env,
    task_desc: Any,
    *,
    max_env_steps: int = 30,
    generate_gold_path: bool = False,
) -> None:
    task_config = _parse_task_config(task_desc)
    task_name = task_config["task_name"]
    var_num = task_config["var_num"]
    simplification_str = task_config.get("simplification_str", "easy")
    env.load(task_name, var_num, simplification_str, generateGoldPath=generate_gold_path)


def _reset_scienceworld_env(env) -> Tuple[str, Dict[str, Any], str]:
    observation, info = env.reset()
    task_description = _extract_task(env.get_task_description())
    return observation, info, task_description


async def scienceworld_reset_async(
    env,
    *,
    timeout_seconds: float,
) -> Tuple[str, Dict[str, Any], str]:
    if timeout_seconds <= 0:
        return await asyncio.to_thread(_reset_scienceworld_env, env)
    return await asyncio.wait_for(
        asyncio.to_thread(_reset_scienceworld_env, env),
        timeout=timeout_seconds,
    )


async def scienceworld_step_async(
    env,
    action: str,
    *,
    timeout_seconds: float,
):
    if timeout_seconds <= 0:
        return await asyncio.to_thread(env.step, action)
    return await asyncio.wait_for(
        asyncio.to_thread(env.step, action),
        timeout=timeout_seconds,
    )


