"""File-backed adaptive rollout depth controller for ALFWorld TurnOPD.

This module is intentionally independent from the base OPD workflow.  It keeps
the prototype opt-in and lets multiple Ray workflow workers share a lightweight
curriculum state through a JSON file protected by a POSIX file lock.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fcntl


@dataclass(frozen=True)
class TurnOPDDecision:
    batch_id: int
    horizon: int
    is_probe: bool
    hbar: float
    hhat: int


class TurnOPDController:
    """Adaptive horizon controller inspired by TurnOPD.

    Probe batches run with ``hmax`` and update a shared estimate once the full
    probe batch is observed.  Non-probe batches use the current clipped horizon
    estimate.  The estimate combines a survivor-weighted per-token KL depth
    proxy and a completion-depth coverage floor.
    """

    def __init__(
        self,
        *,
        state_path: str,
        progress_log: str | None = None,
        hmin: int = 2,
        hmax: int = 30,
        warmup_steps: int = 3,
        probe_interval: int = 8,
        ema_alpha: float = 0.30,
        coverage_quantile: float = 0.80,
        coverage_use_success: bool = True,
        min_cov_traj: int = 8,
        expected_batch_size: int = 16,
    ) -> None:
        self.state_path = Path(state_path)
        self.lock_path = self.state_path.with_suffix(self.state_path.suffix + ".lock")
        self.progress_log = progress_log
        self.hmin = int(hmin)
        self.hmax = int(hmax)
        self.warmup_steps = int(warmup_steps)
        self.probe_interval = int(probe_interval)
        self.ema_alpha = float(ema_alpha)
        self.coverage_quantile = float(coverage_quantile)
        self.coverage_use_success = bool(coverage_use_success)
        self.min_cov_traj = int(min_cov_traj)
        self.expected_batch_size = int(expected_batch_size)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)

    def decide(self, batch_id: int) -> TurnOPDDecision:
        with self._locked_state() as state:
            hbar = float(state.get("hbar", self.hmax))
            hhat = int(state.get("hhat", self.hmax))
            is_probe = self._is_probe_batch(batch_id)
            horizon = self.hmax if is_probe else max(self.hmin, min(self.hmax, hhat))
        self._log(
            "TURNOPD_DECIDE",
            batch=batch_id,
            horizon=horizon,
            is_probe=is_probe,
            hbar=f"{hbar:.3f}",
            hhat=hhat,
        )
        return TurnOPDDecision(batch_id, horizon, is_probe, hbar, hhat)

    def update_after_episode(
        self,
        *,
        batch_id: int,
        is_probe: bool,
        turns: int,
        success: bool,
        per_turn_kl_sums: list[float],
        per_turn_token_counts: list[int] | None = None,
    ) -> None:
        if not is_probe:
            return

        per_turn_token_counts = per_turn_token_counts or []
        with self._locked_state() as state:
            probe_batches = state.setdefault("probe_batches", {})
            batch_state = probe_batches.setdefault(
                str(batch_id),
                {
                    "episodes": 0,
                    "completed": False,
                    "success_lengths": [],
                    "all_lengths": [],
                    "turn_kl_token_sums": {},
                    "turn_survivor_counts": {},
                },
            )
            if batch_state.get("completed"):
                self._log(
                    "TURNOPD_PROBE_ALREADY_COMPLETED",
                    batch=batch_id,
                    episodes_in_batch=batch_state.get("episodes", 0),
                )
                return

            batch_state["episodes"] = int(batch_state.get("episodes", 0)) + 1
            batch_state.setdefault("all_lengths", []).append(int(turns))
            state.setdefault("all_lengths", []).append(int(turns))
            if success:
                batch_state.setdefault("success_lengths", []).append(int(turns))
                state.setdefault("success_lengths_all", []).append(int(turns))

            turn_kl_token_sums = batch_state.setdefault("turn_kl_token_sums", {})
            turn_survivor_counts = batch_state.setdefault("turn_survivor_counts", {})
            for idx, kl_sum in enumerate(per_turn_kl_sums, start=1):
                key = str(idx)
                token_count = 1
                if idx - 1 < len(per_turn_token_counts):
                    token_count = max(1, int(per_turn_token_counts[idx - 1]))
                per_token_kl = max(0.0, float(kl_sum)) / float(token_count)
                turn_kl_token_sums[key] = float(turn_kl_token_sums.get(key, 0.0)) + per_token_kl
                turn_survivor_counts[key] = int(turn_survivor_counts.get(key, 0)) + 1

            if int(batch_state["episodes"]) < self.expected_batch_size:
                self._log(
                    "TURNOPD_PROBE_COLLECT",
                    batch=batch_id,
                    episodes_in_batch=batch_state["episodes"],
                    expected_batch_size=self.expected_batch_size,
                    turns=turns,
                    success=success,
                )
                return

            h_eff = self._effective_kl_depth(
                turn_kl_token_sums,
                turn_survivor_counts,
                int(batch_state["episodes"]),
            )
            coverage_lengths = (
                state.get("success_lengths_all", [])
                if self.coverage_use_success
                else state.get("all_lengths", [])
            )
            h_cov = self._coverage_depth(coverage_lengths)
            h_ctrl = max(h_eff, h_cov)
            old_hbar = float(state.get("hbar", self.hmax))
            new_hbar = (1.0 - self.ema_alpha) * old_hbar + self.ema_alpha * float(h_ctrl)
            new_hhat = max(self.hmin, min(self.hmax, int(round(new_hbar)) + 1))
            state["hbar"] = new_hbar
            state["hhat"] = new_hhat
            batch_state["completed"] = True
            state["last_update"] = {
                "batch_id": int(batch_id),
                "episodes_in_batch": int(batch_state["episodes"]),
                "turns": int(turns),
                "success": bool(success),
                "h_eff": int(h_eff),
                "h_cov": int(h_cov),
                "h_ctrl": int(h_ctrl),
                "old_hbar": old_hbar,
                "new_hbar": new_hbar,
                "new_hhat": int(new_hhat),
                "coverage_use_success": bool(self.coverage_use_success),
            }

        self._log(
            "TURNOPD_UPDATE",
            batch=batch_id,
            episodes_in_batch=batch_state["episodes"],
            turns=turns,
            success=success,
            h_eff=h_eff,
            h_cov=h_cov,
            h_ctrl=h_ctrl,
            hbar=f"{new_hbar:.3f}",
            hhat=new_hhat,
            coverage_use_success=self.coverage_use_success,
        )

    def _is_probe_batch(self, batch_id: int) -> bool:
        if batch_id <= self.warmup_steps:
            return True
        return self.probe_interval > 0 and (batch_id % self.probe_interval == 0)

    def _effective_kl_depth(
        self,
        turn_kl_token_sums: dict[str, float],
        turn_survivor_counts: dict[str, int],
        episodes_in_batch: int,
    ) -> int:
        weighted_depth = 0.0
        total_mass = 0.0
        batch_denominator = max(1, min(self.expected_batch_size, int(episodes_in_batch)))
        for key, total_per_token_kl in turn_kl_token_sums.items():
            survivors = max(1, int(turn_survivor_counts.get(key, 1)))
            mean_per_token_kl = max(0.0, float(total_per_token_kl) / survivors)
            survivor_weight = min(1.0, survivors / float(batch_denominator))
            kl_mass = mean_per_token_kl * survivor_weight
            if kl_mass <= 0:
                continue
            depth = int(key)
            weighted_depth += depth * kl_mass
            total_mass += kl_mass
        if total_mass <= 0:
            return self.hmax
        return max(self.hmin, min(self.hmax, int(math.ceil(weighted_depth / total_mass))))

    def _coverage_depth(self, success_lengths: list[int]) -> int:
        if len(success_lengths) < self.min_cov_traj:
            return self.hmin
        values = sorted(max(1, int(x)) for x in success_lengths)
        idx = min(len(values) - 1, int(math.ceil(self.coverage_quantile * len(values))) - 1)
        return max(self.hmin, min(self.hmax, values[idx]))

    def _default_state(self) -> dict[str, Any]:
        return {
            "hbar": float(self.hmax),
            "hhat": int(self.hmax),
            "probe_batches": {},
            "success_lengths_all": [],
            "all_lengths": [],
        }

    def _locked_state(self):
        controller = self

        class _StateContext:
            def __enter__(self):
                controller.lock_path.parent.mkdir(parents=True, exist_ok=True)
                self.lock_file = controller.lock_path.open("a+", encoding="utf-8")
                fcntl.flock(self.lock_file.fileno(), fcntl.LOCK_EX)
                if controller.state_path.exists():
                    try:
                        self.state = json.loads(controller.state_path.read_text(encoding="utf-8"))
                    except Exception:
                        self.state = controller._default_state()
                else:
                    self.state = controller._default_state()
                return self.state

            def __exit__(self, exc_type, exc, tb):
                if exc_type is None:
                    tmp_path = controller.state_path.with_suffix(controller.state_path.suffix + ".tmp")
                    tmp_path.write_text(
                        json.dumps(self.state, indent=2, sort_keys=True),
                        encoding="utf-8",
                    )
                    os.replace(tmp_path, controller.state_path)
                fcntl.flock(self.lock_file.fileno(), fcntl.LOCK_UN)
                self.lock_file.close()

        return _StateContext()

    def _log(self, stage: str, **fields) -> None:
        if not self.progress_log:
            return
        text_fields = []
        for key, value in fields.items():
            text = str(value).replace("\n", "\\n")
            text_fields.append(f"{key}={text}")
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        try:
            Path(self.progress_log).parent.mkdir(parents=True, exist_ok=True)
            with open(self.progress_log, "a", encoding="utf-8") as f:
                f.write(f"{timestamp} {stage} {' '.join(text_fields)}\n")
        except Exception:
            pass
