# -*- coding: utf-8 -*-
"""Turn-balanced PPO policy loss for TurnOPD."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from trinity.algorithm.policy_loss_fn.policy_loss_fn import PolicyLossFn
from trinity.algorithm.utils import masked_mean


class TurnOPDPPOPolicyLossFn(PolicyLossFn):
    """PPO-style OPD loss with a turn-depth balanced aggregation.

    The token-level surrogate is unchanged from the existing PPO policy loss.
    Only the scalar aggregation changes:

    - early updates mostly use the current per-turn sequence mean;
    - later updates blend toward equal weighting over observed turn depths.
    """

    def __init__(
        self,
        backend: str = "verl",
        clip_range: Optional[float] = None,
        clip_range_low: Optional[float] = None,
        clip_range_high: Optional[float] = None,
        clip_ratio_c: float = 3.0,
        blend_start: float = 0.0,
        blend_end: float = 1.0,
        min_floor: int = 8,
        min_frac: float = 0.15,
        fallback_to_policy_gradient: bool = False,
    ) -> None:
        super().__init__(backend=backend)
        if clip_range_low is None:
            self.clip_range_low = clip_range
        else:
            self.clip_range_low = clip_range_low
        if clip_range_high is None:
            self.clip_range_high = clip_range
        else:
            self.clip_range_high = clip_range_high
        self.clip_ratio_c = clip_ratio_c
        assert clip_ratio_c > 1.0, "clip_ratio_c must be greater than 1.0."
        assert self.clip_range_low is not None, "clip_range_low must be specified."
        assert self.clip_range_high is not None, "clip_range_high must be specified."
        self.blend_start = float(blend_start)
        self.blend_end = float(blend_end)
        self.min_floor = int(min_floor)
        self.min_frac = float(min_frac)
        self.fallback_to_policy_gradient = fallback_to_policy_gradient

    def __call__(  # type: ignore
        self,
        logprob: torch.Tensor,
        old_logprob: torch.Tensor,
        action_mask: torch.Tensor,
        advantages: torch.Tensor,
        turnopd_turn_index: torch.Tensor,
        global_steps: int = 0,
        total_steps: int = 1,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict]:
        negative_approx_kl = logprob - old_logprob
        if self.fallback_to_policy_gradient:
            negative_approx_kl = logprob - logprob.detach()
        negative_approx_kl = torch.clamp(negative_approx_kl, min=-20.0, max=20.0)
        ratio = torch.exp(negative_approx_kl)
        ppo_kl = masked_mean(-negative_approx_kl, action_mask)

        pg_losses1 = -advantages * ratio
        pg_losses2 = -advantages * torch.clamp(
            ratio,
            1.0 - self.clip_range_low,  # type: ignore[arg-type]
            1.0 + self.clip_range_high,  # type: ignore[arg-type]
        )
        clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
        pg_clip_frac = masked_mean(torch.gt(pg_losses2, pg_losses1).float(), action_mask)

        pg_losses3 = -advantages * self.clip_ratio_c
        clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
        pg_clipfrac_lower = masked_mean(
            torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(),
            action_mask,
        )
        pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)

        seq_losses = masked_mean(pg_losses, action_mask, axis=-1)
        vanilla_loss = seq_losses.mean()
        turn_loss, used_turns, skipped_turns, min_turn_samples = self._turn_balanced_loss(
            seq_losses,
            turnopd_turn_index,
        )
        blend = self._blend_weight(global_steps, total_steps)
        pg_loss = (1.0 - blend) * vanilla_loss + blend * turn_loss

        metrics = {
            "pg_clipfrac": pg_clip_frac.detach().item(),
            "pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
            "ppo_kl": ppo_kl.detach().item(),
            "pg_loss": pg_loss.detach().item(),
            "turnopd/vanilla_loss": vanilla_loss.detach().item(),
            "turnopd/turn_balanced_loss": turn_loss.detach().item(),
            "turnopd/blend_weight": blend,
            "turnopd/used_turn_depths": used_turns,
            "turnopd/skipped_turn_depths": skipped_turns,
            "turnopd/min_turn_samples": min_turn_samples,
        }
        return pg_loss, metrics

    def _blend_weight(self, global_steps: int, total_steps: int) -> float:
        if total_steps <= 0:
            return 1.0
        progress = max(0.0, min(1.0, float(global_steps) / float(total_steps)))
        if self.blend_end <= self.blend_start:
            return 1.0 if progress >= self.blend_end else 0.0
        return max(0.0, min(1.0, (progress - self.blend_start) / (self.blend_end - self.blend_start)))

    def _turn_balanced_loss(
        self,
        seq_losses: torch.Tensor,
        turnopd_turn_index: torch.Tensor,
    ) -> tuple[torch.Tensor, int, int, int]:
        turn_ids = turnopd_turn_index.to(device=seq_losses.device).long().view(-1)
        if turn_ids.numel() != seq_losses.numel():
            return seq_losses.mean(), 0, 0, 0

        unique_turns = torch.unique(turn_ids)
        rough_traj_count = int((turn_ids == 0).sum().detach().item())
        if rough_traj_count <= 0:
            rough_traj_count = int(unique_turns.numel())
        min_turn_samples = max(1, min(self.min_floor, int(torch.numel(turn_ids))))
        frac_floor = int(torch.ceil(torch.tensor(self.min_frac * rough_traj_count)).item())
        min_turn_samples = max(min_turn_samples, frac_floor)

        turn_means = []
        skipped = 0
        for turn in unique_turns:
            mask = turn_ids == turn
            count = int(mask.sum().detach().item())
            if count < min_turn_samples:
                skipped += 1
                continue
            turn_means.append(seq_losses[mask].mean())
        if not turn_means:
            turn_means = [seq_losses[turn_ids == turn].mean() for turn in unique_turns]
            skipped = 0
        return torch.stack(turn_means).mean(), len(turn_means), skipped, min_turn_samples

    @classmethod
    def default_args(cls) -> Dict:
        return {
            "clip_range": 0.2,
            "clip_ratio_c": 3.0,
            "blend_start": 0.0,
            "blend_end": 1.0,
            "min_floor": 8,
            "min_frac": 0.15,
            "fallback_to_policy_gradient": False,
        }
