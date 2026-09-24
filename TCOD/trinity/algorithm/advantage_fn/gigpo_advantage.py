# -*- coding: utf-8 -*-
"""GiGPO-style advantage computation for multi-turn agent rollouts.

This implements the two-level credit assignment from GiGPO in Trinity's
turn-level ``Experience`` representation:

1. episode-level relative advantage over repeated trajectories of the same task;
2. step-level relative advantage over matching anchor states within that task.

The implementation intentionally keeps normalization configurable because the
GiGPO paper reports WebShop benefits from the fixed-normalizer variant.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import torch

from trinity.algorithm.advantage_fn.advantage_fn import AdvantageFn
from trinity.buffer.operators import ExperienceOperator
from trinity.common.experience import Experience, group_by
from trinity.utils.monitor import gather_metrics


def _normed(value: float, values: Iterable[float], mode: str, epsilon: float) -> float:
    vals = torch.tensor(list(values), dtype=torch.float32)
    if vals.numel() <= 1:
        return 0.0
    mean = vals.mean()
    if mode == "std":
        denom = vals.std(unbiased=True)
        if denom <= epsilon:
            return 0.0
        return ((torch.tensor(value, dtype=torch.float32) - mean) / (denom + epsilon)).item()
    if mode == "one":
        return (float(value) - mean.item())
    raise ValueError(f"Unknown GiGPO normalization mode: {mode}")


class GiGPOAdvantageFn(AdvantageFn, ExperienceOperator):
    """Group-in-group advantage for repeated multi-turn agent trajectories."""

    def __init__(
        self,
        *,
        epsilon: float = 1e-6,
        gamma: float = 0.95,
        omega: float = 1.0,
        episode_norm: str = "one",
        step_norm: str = "one",
        min_step_group_size: int = 2,
        skip_zero_episode_std: bool = False,
    ) -> None:
        self.epsilon = epsilon
        self.gamma = gamma
        self.omega = omega
        self.episode_norm = episode_norm
        self.step_norm = step_norm
        self.min_step_group_size = min_step_group_size
        self.skip_zero_episode_std = skip_zero_episode_std

    @staticmethod
    def _step_reward(exp: Experience) -> float:
        if exp.info and "gigpo_step_reward" in exp.info:
            return float(exp.info["gigpo_step_reward"])
        return float(exp.reward or 0.0)

    @staticmethod
    def _trajectory_return(exps: List[Experience]) -> float:
        if exps and exps[-1].info and "gigpo_trajectory_return" in exps[-1].info:
            return float(exps[-1].info["gigpo_trajectory_return"])
        return sum(GiGPOAdvantageFn._step_reward(exp) for exp in exps)

    def _discounted_returns(self, exps: List[Experience]) -> List[float]:
        running = 0.0
        returns = [0.0 for _ in exps]
        for idx in range(len(exps) - 1, -1, -1):
            running = self._step_reward(exps[idx]) + self.gamma * running
            returns[idx] = running
        return returns

    def process(self, exps: List[Experience]) -> Tuple[List[Experience], Dict]:
        if len(exps) == 0:
            return [], {}

        result: List[Experience] = []
        metric_list: List[Dict[str, float]] = []
        task_groups = group_by(exps, "task")

        for task_exps in task_groups.values():
            run_groups = group_by(task_exps, "run")
            run_returns: Dict[str, float] = {}
            step_entries: Dict[str, List[Tuple[Experience, float]]] = defaultdict(list)

            for run_id, run_exps in run_groups.items():
                run_exps = sorted(run_exps, key=lambda exp: int(exp.eid.step))
                run_return = self._trajectory_return(run_exps)
                run_returns[run_id] = run_return
                for exp, step_return in zip(run_exps, self._discounted_returns(run_exps)):
                    anchor = str((exp.info or {}).get("gigpo_anchor_state", exp.eid.sid))
                    step_entries[anchor].append((exp, step_return))

            returns = list(run_returns.values())
            if self.skip_zero_episode_std and len(returns) > 1:
                if torch.tensor(returns, dtype=torch.float32).std(unbiased=True) <= self.epsilon:
                    metric_list.append(
                        {
                            "episode_return_mean": float(torch.tensor(returns).mean().item()),
                            "episode_return_std": 0.0,
                            "step_anchor_groups": float(len(step_entries)),
                            "step_anchor_groups_used": 0.0,
                            "experience_count": 0.0,
                            "skipped_zero_episode_std": 1.0,
                        }
                    )
                    continue

            episode_adv_by_run = {
                run_id: _normed(ret, returns, self.episode_norm, self.epsilon)
                for run_id, ret in run_returns.items()
            }

            step_adv_by_uid: Dict[str, float] = {}
            used_step_groups = 0
            for entries in step_entries.values():
                if len(entries) < self.min_step_group_size:
                    for exp, _ in entries:
                        step_adv_by_uid[exp.eid.uid] = 0.0
                    continue
                used_step_groups += 1
                step_returns = [ret for _, ret in entries]
                for exp, step_return in entries:
                    step_adv_by_uid[exp.eid.uid] = _normed(
                        step_return,
                        step_returns,
                        self.step_norm,
                        self.epsilon,
                    )

            for run_id, run_exps in run_groups.items():
                for exp in run_exps:
                    episode_adv = episode_adv_by_run.get(run_id, 0.0)
                    step_adv = step_adv_by_uid.get(exp.eid.uid, 0.0)
                    advantage = episode_adv + self.omega * step_adv
                    exp.advantages = exp.action_mask.float() * advantage  # type: ignore[union-attr]
                    exp.returns = exp.advantages.clone()
                    if exp.info is None:
                        exp.info = {}
                    exp.info["gigpo_episode_advantage"] = float(episode_adv)
                    exp.info["gigpo_step_advantage"] = float(step_adv)
                    exp.info["gigpo_advantage"] = float(advantage)
                    result.append(exp)

            returns_tensor = torch.tensor(returns, dtype=torch.float32)
            metric_list.append(
                {
                    "episode_return_mean": returns_tensor.mean().item(),
                    "episode_return_std": returns_tensor.std(unbiased=True).item()
                    if len(returns) > 1
                    else 0.0,
                    "episode_adv_mean_abs": sum(abs(v) for v in episode_adv_by_run.values())
                    / max(len(episode_adv_by_run), 1),
                    "step_anchor_groups": float(len(step_entries)),
                    "step_anchor_groups_used": float(used_step_groups),
                    "step_anchor_group_used_ratio": used_step_groups / max(len(step_entries), 1),
                    "experience_count": float(sum(len(v) for v in run_groups.values())),
                    "skipped_zero_episode_std": 0.0,
                }
            )

        metrics = gather_metrics(metric_list, "gigpo_advantages")
        metrics["experience_count"] = len(result)
        return result, metrics

    def __call__(self, exps, **kwargs):
        return self.process(exps)

    @classmethod
    def compute_in_trainer(cls) -> bool:
        return False

    @classmethod
    def default_args(cls) -> Dict:
        return {
            "epsilon": 1e-6,
            "gamma": 0.95,
            "omega": 1.0,
            "episode_norm": "one",
            "step_norm": "one",
            "min_step_group_size": 2,
            "skip_zero_episode_std": False,
        }
