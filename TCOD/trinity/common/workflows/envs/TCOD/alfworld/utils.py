import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

# --------------------- ALFWorld --------------------- #
ALFWORLD_SYSTEM_PROMPT = """
You are an agent interacting with a virtual text-based environment.

## Notes:
At each step, you should first think then perform action to fulfill the instruction. You should ALWAYS wrap your thinking with the <think> </think> tag and wrap your action with the <action> </action> tag.
You should ALWAYS take one action each step.
DO NOT try to interact with the user at anytime. Finish the task by yourself.

## Action Format:
Below are the available commands you can use:
  look:                             look around your current location
  inventory:                        check your current inventory(you can only have 1 item in your inventory)
  go to (receptacle):               move to a receptacle
  open (receptacle):                open a receptacle
  close (receptacle):               close a receptacle
  take (object) from (receptacle):  take an object from a receptacle
  move (object) to (receptacle):  place an object in or on a receptacle
  examine (something):              examine a receptacle or an object
  use (object):                     use an object
  heat (object) with (receptacle):  heat an object using a receptacle
  clean (object) with (receptacle): clean an object using a receptacle
  cool (object) with (receptacle):  cool an object using a receptacle
  slice (object) with (object):     slice an object using a sharp object

For example your output should be like this:
<think> To solve the task, I need first to ... </think><action>go to cabinet 1</action>
"""

ALFWORLD_ACTION_FIRST_SYSTEM_PROMPT = """
You are an agent interacting with a virtual text-based environment.

## Notes:
At each step, you should perform action to fulfill the instruction. You should ALWAYS wrap your action with the <action> </action> tag.
You should ALWAYS take one action each step.
DO NOT reason. DO NOT explain. DO NOT try to interact with the user at anytime. Finish the task by yourself.

## Action Format:
Below are the available commands you can use:
  look:                             look around your current location
  inventory:                        check your current inventory(you can only have 1 item in your inventory)
  go to (receptacle):               move to a receptacle
  open (receptacle):                open a receptacle
  close (receptacle):               close a receptacle
  take (object) from (receptacle):  take an object from a receptacle
  move (object) to (receptacle):  place an object in or on a receptacle
  examine (something):              examine a receptacle or an object
  use (object):                     use an object
  heat (object) with (receptacle):  heat an object using a receptacle
  clean (object) with (receptacle): clean an object using a receptacle
  cool (object) with (receptacle):  cool an object using a receptacle
  slice (object) with (object):     slice an object using a sharp object

For example your output should be like this:
<action>go to cabinet 1</action>
"""

ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_ACTION_FIRST_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_ACTION_FIRST_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_ACTION_COMPLETION_FAST_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment.
Your task is to: {task_description}
Your current observation is: {current_observation}

Complete the missing current action in this reference transition:
Current observation --[MISSING CURRENT ACTION]--> reference next observation.

The reference next observation is the environment state immediately after the missing current action. It may be a terminal state.
Reference next observation:
{reference_next_observation}

The reference next observation is the direct result of exactly one action. Do not insert an intermediate or preparatory action.

Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take one action for the current step. Predict the MISSING CURRENT ACTION that leads to the reference next observation.
You should choose one admissible action and present it within <action> </action> tags.
"""

ALFWORLD_ACTION_COMPLETION_FAST_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}

Complete the missing current action in this reference transition:
Current observation --[MISSING CURRENT ACTION]--> reference next observation.

The reference next observation is the environment state immediately after the missing current action. It may be a terminal state.
Reference next observation:
{reference_next_observation}

The reference next observation is the direct result of exactly one action. Do not insert an intermediate or preparatory action.

Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take one action for the current step. Predict the MISSING CURRENT ACTION that leads to the reference next observation.
You should choose one admissible action and present it within <action> </action> tags.
"""

def parse_action(response):
    try:
        # parse the action within the <action> </action> tag
        action = response.split("<action>")[1].split("</action>")[0].strip()
        return action
    except Exception as e:
        print(f"Error parsing action: {e}, response = {response}")
        return ""

def format_observation(observation: str):
    return observation.strip()


HISTORY_LENGTH = 2
MEMORY_FORMAT = "[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"
_TOKENIZER_CACHE = {}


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


def build_alfworld_turn_messages(
    *,
    base_messages: List[dict],
    history: List[str],
    task_description: str,
    step_count: int,
    current_step: int,
    current_observation: str,
    admissible_actions: str,
    model_config: Any = None,
    max_prompt_tokens: Optional[int] = None,
    template_no_his: str = ALFWORLD_TEMPLATE_NO_HIS,
    template: str = ALFWORLD_TEMPLATE,
) -> Tuple[List[dict], dict]:
    """Build ALFWorld messages with all fitting observation-action history.

    The current prompt is a single user message, so the model-level sliding
    window cannot drop individual history entries.  This helper keeps all
    history by default and drops the oldest observation-action entries only
    when the rendered prompt would exceed max_prompt_tokens.
    """

    selected_history = list(history)
    dropped_history = 0
    prompt_tokens = None

    while True:
        if len(selected_history) == 0:
            user_content = template_no_his.format(
                task_description=task_description,
                current_observation=current_observation,
                admissible_actions=admissible_actions,
            )
        else:
            user_content = template.format(
                task_description=task_description,
                step_count=step_count,
                history_length=len(selected_history),
                action_history="\n".join(selected_history),
                current_step=current_step,
                current_observation=current_observation,
                admissible_actions=admissible_actions,
            )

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


def build_alfworld_action_completion_messages(
    *,
    base_messages: List[dict],
    history: List[str],
    task_description: str,
    step_count: int,
    current_step: int,
    current_observation: str,
    admissible_actions: str,
    reference_next_observation: str,
    model_config: Any = None,
    max_prompt_tokens: Optional[int] = None,
    template_no_his: str = ALFWORLD_ACTION_COMPLETION_FAST_TEMPLATE_NO_HIS,
    template: str = ALFWORLD_ACTION_COMPLETION_FAST_TEMPLATE,
) -> Tuple[List[dict], dict]:
    """Build an inverse-dynamics prompt while hiding the expert action.

    Prompt overflow follows the ordinary ALFWorld training policy: repeatedly
    remove the oldest real history turn while preserving the current state,
    admissible actions, and reference next observation.
    """

    selected_history = list(history)
    original_history_length = len(selected_history)
    dropped_history = 0

    def render() -> Tuple[List[dict], Optional[int]]:
        values = {
            "task_description": task_description,
            "step_count": step_count,
            "history_length": len(selected_history),
            "action_history": "\n".join(selected_history),
            "current_step": current_step,
            "current_observation": current_observation,
            "admissible_actions": admissible_actions,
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


def _patch_fast_downward_temp_cleanup() -> None:
    """Ignore benign temp-dir cleanup races when ALFWorld loads in parallel."""
    try:
        import tempfile
        import fast_downward
        import fast_downward.interface as fd
    except Exception:
        return

    if getattr(fast_downward.load_lib, "_causal_opd_patched", False):
        return

    def load_lib():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            downward_lib_path = fd.os.path.join(tmpdir, "libdownward.so")
            if not fd.os.path.isfile(fd.DOWNWARD_LIB_PATH):
                raise RuntimeError("Can't find: {}".format(fd.DOWNWARD_LIB_PATH))

            fd.shutil.copyfile(fd.DOWNWARD_LIB_PATH, downward_lib_path)
            downward_lib = fd.cdll.LoadLibrary(downward_lib_path)

            downward_lib.load_sas.argtypes = [fd.c_char_p]
            downward_lib.load_sas.restype = None
            downward_lib.load_sas_replan.argtypes = [fd.c_char_p]
            downward_lib.load_sas_replan.restype = None
            downward_lib.cleanup.argtypes = []
            downward_lib.cleanup.restype = None

            downward_lib.get_applicable_operators_count.argtypes = []
            downward_lib.get_applicable_operators_count.restype = int
            downward_lib.get_applicable_operators.argtypes = [fd.POINTER(fd.Operator)]
            downward_lib.get_applicable_operators.restype = None

            downward_lib.get_state_size.argtypes = []
            downward_lib.get_state_size.restype = int
            downward_lib.get_state.argtypes = [fd.POINTER(fd.Atom)]
            downward_lib.get_state.restype = None

            downward_lib.apply_operator.argtypes = [fd.c_int, fd.POINTER(fd.Atom)]
            downward_lib.apply_operator.restype = int
            downward_lib.check_goal.argtypes = []
            downward_lib.check_goal.restype = bool

            downward_lib.solve.argtypes = [fd.c_bool]
            downward_lib.solve.restype = bool
            downward_lib.solve_sas.argtypes = [fd.c_char_p, fd.c_bool]
            downward_lib.solve_sas.restype = bool
            downward_lib.replan.argtypes = [fd.c_bool]
            downward_lib.replan.restype = bool

            downward_lib.get_last_plan_length.argtypes = []
            downward_lib.get_last_plan_length.restype = int
            downward_lib.get_last_plan.argtypes = [fd.POINTER(fd.Operator)]
            downward_lib.get_last_plan.restype = None
            downward_lib.check_solution.argtypes = [fd.c_int, fd.POINTER(fd.Operator)]
            downward_lib.check_solution.restype = bool

        return downward_lib

    load_lib._causal_opd_patched = True
    fd.load_lib = load_lib
    fast_downward.load_lib = load_lib


def _resolve_game_file_path(game_file_path: str) -> str:
    """Resolve release task paths relative to the installed ALFWorld data root.

    Portable task files use ``json_2.1.1/<split>/.../game.tw-pddl``. Existing
    absolute paths remain valid; older paths can also be relocated using the
    public dataset-directory marker without embedding a machine-specific root.
    """
    game_path = Path(game_file_path).expanduser()
    if game_path.is_file():
        return str(game_path)

    candidate_roots = [os.environ.get("ALFWORLD_DATA")]
    try:
        from alfworld.info import ALFWORLD_DATA

        candidate_roots.append(ALFWORLD_DATA)
    except Exception:
        pass

    if "json_2.1.1" in game_path.parts:
        relative_path = Path(*game_path.parts[game_path.parts.index("json_2.1.1") :])
    elif not game_path.is_absolute():
        relative_path = game_path
    else:
        return str(game_path)

    for root in candidate_roots:
        if not root:
            continue
        candidate = Path(root).expanduser() / relative_path
        if candidate.is_file():
            return str(candidate)

    return str(game_path)


def _extract_task(text_obs: str) -> str:
    """Extract the task description from the text observation."""
    task_start = text_obs.find("Your task is to: ")
    if task_start != -1:
        return text_obs[task_start + len("Your task is to: ") :].strip()
    raise ValueError("Task description not found in text observation.")


def _format_history(observation: str, step_num: int, act: str) -> str:
    """Format observation and action for action_history."""
    return MEMORY_FORMAT.format(step_num=step_num, obs=observation.strip(), act=act)


def _create_alfworld_env(game_file_path: str):
    """Create AlfWorld textworld environment."""
    try:
        _patch_fast_downward_temp_cleanup()
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler,
            AlfredExpert,
            AlfredExpertType,
        )

        expert = AlfredExpert(expert_type=AlfredExpertType.HANDCODED)
        request_infos = textworld.EnvInfos(
            description=True, inventory=True, admissible_commands=True
        )
        resolved_game_file_path = _resolve_game_file_path(game_file_path)
        env_id = textworld.gym.register_game(
            resolved_game_file_path, request_infos, wrappers=[AlfredDemangler(), expert]
        )
        return textworld.gym.make(env_id)
    except Exception as e:
        raise ImportError(
            f"Error creating AlfWorld env: {e}. "
            "Ensure alfworld is installed: https://github.com/alfworld/alfworld"
        ) from e

