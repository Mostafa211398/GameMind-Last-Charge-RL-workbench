"""Deterministic ring-buffer experience replay memory for DQN."""

from __future__ import annotations

from typing import Any

import numpy as np


class ReplayBuffer:
    """Fixed-capacity uniform experience replay buffer with serializable RNG state."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        *,
        seed: int = 11,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"Replay capacity must be positive, got {capacity}")
        if obs_dim <= 0:
            raise ValueError(f"obs_dim must be positive, got {obs_dim}")
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.seed = int(seed)

        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)

        self.size = 0
        self.cursor = 0
        self._rng = np.random.Generator(np.random.PCG64(self.seed))

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        idx = self.cursor
        self.obs[idx] = obs
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_obs[idx] = next_obs
        self.dones[idx] = 1.0 if done else 0.0

        self.cursor = (self.cursor + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if batch_size > self.size:
            raise ValueError(
                f"Cannot sample batch_size={batch_size} from buffer of size={self.size}"
            )
        indices = self._rng.integers(0, self.size, size=batch_size, endpoint=False)
        return (
            self.obs[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_obs[indices],
            self.dones[indices],
        )

    def get_rng_state(self) -> dict[str, Any]:
        return dict(self._rng.bit_generator.state)

    def set_rng_state(self, state: dict[str, Any]) -> None:
        bg = np.random.PCG64()
        bg.state = state
        self._rng = np.random.Generator(bg)

    def export_arrays(self) -> dict[str, np.ndarray]:
        n = self.size
        return {
            "replay_obs": self.obs[:n].copy(),
            "replay_actions": self.actions[:n].copy(),
            "replay_rewards": self.rewards[:n].copy(),
            "replay_next_obs": self.next_obs[:n].copy(),
            "replay_dones": self.dones[:n].copy(),
        }

    def export_meta(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "obs_dim": self.obs_dim,
            "seed": self.seed,
            "size": self.size,
            "cursor": self.cursor,
            "rng_state": self.get_rng_state(),
        }

    def load_state(
        self,
        arrays: dict[str, np.ndarray],
        meta: dict[str, Any],
    ) -> None:
        cap = int(meta["capacity"])
        obs_dim = int(meta["obs_dim"])
        if cap != self.capacity or obs_dim != self.obs_dim:
            self.capacity = cap
            self.obs_dim = obs_dim
            self.obs = np.zeros((cap, obs_dim), dtype=np.float32)
            self.actions = np.zeros((cap,), dtype=np.int64)
            self.rewards = np.zeros((cap,), dtype=np.float32)
            self.next_obs = np.zeros((cap, obs_dim), dtype=np.float32)
            self.dones = np.zeros((cap,), dtype=np.float32)

        size = int(meta["size"])
        cursor = int(meta["cursor"])
        if size > self.capacity or size < 0:
            raise ValueError(f"Invalid replay buffer size {size} for capacity {self.capacity}")

        if size > 0:
            self.obs[:size] = arrays["replay_obs"]
            self.actions[:size] = arrays["replay_actions"]
            self.rewards[:size] = arrays["replay_rewards"]
            self.next_obs[:size] = arrays["replay_next_obs"]
            self.dones[:size] = arrays["replay_dones"]

        self.size = size
        self.cursor = cursor % self.capacity
        self.seed = int(meta.get("seed", self.seed))
        if "rng_state" in meta:
            self.set_rng_state(meta["rng_state"])
