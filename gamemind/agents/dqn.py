"""Deep Q-Network (DQN) agent with experience replay, target network, and Huber loss."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gamemind.agents.base import Agent, LearnDiagnostics, TransitionSample
from gamemind.agents.encoders import (
    DQN_OBS_DIM,
    ENCODER_VERSION_DQN,
    LayoutDQNEncoder,
    encode_dqn_observation,
)
from gamemind.agents.replay_buffer import ReplayBuffer
from gamemind.domain.state import Action, Layout, State


class NonFiniteLossError(RuntimeError):
    """Raised when DQN optimization produces NaN or Inf values."""


class DQNNetwork(nn.Module):
    """Two-hidden-layer ReLU MLP mapping 348 observation floats to 5 linear Q-values."""

    def __init__(
        self,
        obs_dim: int = DQN_OBS_DIM,
        hidden_units: Sequence[int] = (128, 128),
        num_actions: int = 5,
    ) -> None:
        super().__init__()
        if len(hidden_units) < 1:
            raise ValueError("DQNNetwork requires at least one hidden layer")
        self.obs_dim = int(obs_dim)
        self.hidden_units = tuple(int(h) for h in hidden_units)
        self.num_actions = int(num_actions)

        layers: list[nn.Module] = []
        in_features = self.obs_dim
        for h in self.hidden_units:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.ReLU())
            in_features = h
        layers.append(nn.Linear(in_features, self.num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def resolve_device(requested: str = "cpu") -> tuple[torch.device, str | None]:
    """Resolve requested torch device with clean fallback to CPU on GPU setup failure."""
    req = requested.strip().lower()
    if req in ("cpu", ""):
        return torch.device("cpu"), None
    if req.startswith("cuda"):
        try:
            if torch.cuda.is_available():
                dev = torch.device(req)
                # Lightweight sanity allocation to verify driver/kernel compatibility.
                _ = torch.zeros(1, device=dev)
                return dev, None
            return torch.device("cpu"), "CUDA requested but not available; falling back to CPU."
        except Exception as exc:
            return torch.device("cpu"), f"CUDA initialization failed ({exc}); falling back to CPU."
    return torch.device("cpu"), f"Unsupported device {requested!r}; falling back to CPU."


class DQNAgent(Agent):
    """Deep Q-Network learner matching Section 7 specification."""

    algorithm_name = "dqn"
    encoder_version = ENCODER_VERSION_DQN
    is_tabular = False
    requires_next_action = False

    def __init__(
        self,
        *,
        obs_dim: int = DQN_OBS_DIM,
        hidden_units: Sequence[int] = (128, 128),
        gamma: float = 0.97,
        learning_rate: float = 0.0005,
        replay_capacity: int = 30000,
        warmup_steps: int = 1000,
        batch_size: int = 64,
        update_every_steps: int = 4,
        target_copy_every_steps: int = 1000,
        gradient_norm_limit: float = 10.0,
        device: str = "cpu",
        network_seed: int = 11,
        replay_seed: int = 11,
        layout_id: str | None = None,
        layout_scope: str = "single",
    ) -> None:
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        if batch_size > replay_capacity:
            raise ValueError(
                f"batch_size ({batch_size}) cannot exceed replay_capacity ({replay_capacity})"
            )
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if update_every_steps <= 0 or target_copy_every_steps <= 0:
            raise ValueError("update_every_steps and target_copy_every_steps must be positive")
        if gradient_norm_limit <= 0:
            raise ValueError("gradient_norm_limit must be positive")

        self.obs_dim = int(obs_dim)
        self.hidden_units = tuple(int(h) for h in hidden_units)
        self.gamma = float(gamma)
        self.learning_rate = float(learning_rate)
        self.replay_capacity = int(replay_capacity)
        self.warmup_steps = int(warmup_steps)
        self.batch_size = int(batch_size)
        self.update_every_steps = int(update_every_steps)
        self.target_copy_every_steps = int(target_copy_every_steps)
        self.gradient_norm_limit = float(gradient_norm_limit)
        self.network_seed = int(network_seed)
        self.replay_seed = int(replay_seed)
        self.layout_id = layout_id
        self.layout_scope = layout_scope

        self.device, self.device_warning = resolve_device(device)
        if self.device.type == "cpu":
            # Tiny 128-unit MLPs run ~2x faster on CPU without OpenMP thread sync overhead.
            torch.set_num_threads(1)

        # Deterministic weight initialization isolated from global torch RNG.
        init_gen = torch.Generator(device="cpu")
        init_gen.manual_seed(self.network_seed)
        prev_rng = torch.get_rng_state()
        try:
            torch.manual_seed(self.network_seed)
            self.online_net = DQNNetwork(
                obs_dim=self.obs_dim,
                hidden_units=self.hidden_units,
                num_actions=5,
            ).to(self.device)
            self.target_net = DQNNetwork(
                obs_dim=self.obs_dim,
                hidden_units=self.hidden_units,
                num_actions=5,
            ).to(self.device)
        finally:
            torch.set_rng_state(prev_rng)

        self.sync_target()
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(),
            lr=self.learning_rate,
        )
        self.replay_buffer = ReplayBuffer(
            capacity=self.replay_capacity,
            obs_dim=self.obs_dim,
            seed=self.replay_seed,
        )

        self.env_steps_seen = 0
        self.opt_steps = 0
        self.last_loss: float | None = None
        self._encoder_cache: tuple[str, LayoutDQNEncoder] | None = None

    def sync_target(self) -> None:
        """Copy online network weights into the target network."""
        self.target_net.load_state_dict(self.online_net.state_dict())

    def _encode_if_needed(
        self,
        state: State,
        obs: np.ndarray | None,
        layout: Layout | None,
    ) -> np.ndarray:
        if obs is not None:
            return np.asarray(obs, dtype=np.float32)
        if layout is None:
            raise ValueError("DQNAgent requires either `obs` or `layout` to compute values")
        if self._encoder_cache is None or self._encoder_cache[0] != layout.content_hash:
            self._encoder_cache = (layout.content_hash, LayoutDQNEncoder(layout))
        return self._encoder_cache[1].encode(state)

    def values(
        self,
        state: State,
        obs: np.ndarray | None = None,
        layout: Layout | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Pure inference lookup with gradient tracking disabled."""
        vec = self._encode_if_needed(state, obs, layout)
        self.online_net.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(vec).unsqueeze(0).to(self.device)
            out = self.online_net(tensor).squeeze(0).detach().cpu().numpy()
        return out.astype(np.float32, copy=False), False

    def values_batch(
        self,
        states: list[State],
        obs_batch: np.ndarray | None = None,
        layout: Layout | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched no-grad inference (used by heatmap generation)."""
        n = len(states)
        if n == 0:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0,), dtype=bool)
        if obs_batch is None:
            if layout is None:
                raise ValueError("DQNAgent.values_batch requires obs_batch or layout")
            if self._encoder_cache is None or self._encoder_cache[0] != layout.content_hash:
                self._encoder_cache = (layout.content_hash, LayoutDQNEncoder(layout))
            obs_batch = self._encoder_cache[1].encode_batch(states)

        self.online_net.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(np.asarray(obs_batch, dtype=np.float32)).to(self.device)
            out = self.online_net(tensor).detach().cpu().numpy().astype(np.float32, copy=False)
        return out, np.zeros((n,), dtype=bool)

    def choose_training_fast(
        self,
        state: State,
        epsilon: float,
        rng: Any,
        *,
        obs: np.ndarray | None = None,
        layout: Layout | None = None,
        need_q_values: bool = True,
    ) -> Any:
        """Exact epsilon-greedy choice avoiding unused forward pass on unlogged random steps."""
        from gamemind.agents.base import Decision, select_action_from_values

        if not need_q_values and epsilon > 0.0:
            if rng.random() < epsilon:
                chosen = Action(rng.randrange(5))
                return Decision(
                    action=chosen,
                    q_values=(0.0, 0.0, 0.0, 0.0, 0.0),
                    greedy_actions=(chosen,),
                    explored=True,
                    epsilon=epsilon,
                    is_unknown_state=False,
                )
            q_vals, is_unknown = self.values(state, obs=obs, layout=layout)
            vals = tuple(float(v) for v in q_vals)
            max_v = max(vals)
            greedy_ids = tuple(Action(i) for i, v in enumerate(vals) if v == max_v)
            chosen = rng.choice(greedy_ids) if len(greedy_ids) > 1 else greedy_ids[0]
            return Decision(
                action=chosen,
                q_values=vals,
                greedy_actions=greedy_ids,
                explored=False,
                epsilon=epsilon,
                is_unknown_state=is_unknown,
            )
        q_vals, is_unknown = self.values(state, obs=obs, layout=layout)
        return select_action_from_values(
            q_vals,
            epsilon=epsilon,
            rng=rng,
            is_unknown_state=is_unknown,
        )

    def compute_targets(
        self,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
    ) -> torch.Tensor:
        """Compute detached Bellman targets r + gamma * (1 - d) * max_b Q_target(s', b)."""
        with torch.no_grad():
            next_q = self.target_net(next_obs).max(dim=1).values
            return rewards + self.gamma * (1.0 - dones) * next_q

    def optimize_batch(
        self,
        obs_batch: np.ndarray,
        actions_batch: np.ndarray,
        rewards_batch: np.ndarray,
        next_obs_batch: np.ndarray,
        dones_batch: np.ndarray,
    ) -> tuple[float, torch.Tensor, torch.Tensor]:
        """Perform one mini-batch Huber-loss gradient step on the online network.

        Returns (loss_float, online_q_all_actions_tensor, td_targets_tensor).
        """
        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(actions_batch, dtype=torch.long, device=self.device)
        rew_t = torch.as_tensor(rewards_batch, dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(next_obs_batch, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(dones_batch, dtype=torch.float32, device=self.device)

        self.online_net.train()
        q_all = self.online_net(obs_t)
        q_selected = q_all.gather(1, act_t.unsqueeze(1)).squeeze(1)
        targets = self.compute_targets(rew_t, next_obs_t, done_t)

        loss = F.huber_loss(q_selected, targets)
        if not torch.isfinite(loss):
            raise NonFiniteLossError(f"Non-finite DQN loss encountered: {loss.item()}")

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.gradient_norm_limit)
        self.optimizer.step()

        for p in self.online_net.parameters():
            if not torch.isfinite(p).all():
                raise NonFiniteLossError("Non-finite DQN weights detected after optimizer step")

        self.opt_steps += 1
        loss_val = float(loss.detach().cpu().item())
        self.last_loss = loss_val
        return loss_val, q_all.detach().cpu(), targets.detach().cpu()

    def learn(
        self,
        sample: TransitionSample,
        next_action: Action | None = None,
    ) -> LearnDiagnostics:
        if sample.obs is None or sample.next_obs is None:
            raise ValueError("DQNAgent.learn requires sample.obs and sample.next_obs")

        self.replay_buffer.add(
            obs=sample.obs,
            action=int(sample.action),
            reward=sample.reward,
            next_obs=sample.next_obs,
            done=sample.terminated,
        )
        self.env_steps_seen += 1

        loss_val: float | None = None
        updated = False
        min_ready = max(self.warmup_steps, self.batch_size)
        if (
            len(self.replay_buffer) >= min_ready
            and (self.env_steps_seen % self.update_every_steps == 0)
        ):
            batch = self.replay_buffer.sample(self.batch_size)
            loss_val, _, _ = self.optimize_batch(*batch)
            updated = True

        if self.env_steps_seen % self.target_copy_every_steps == 0:
            self.sync_target()

        return LearnDiagnostics(
            updated=updated,
            loss=loss_val,
            replay_size=len(self.replay_buffer),
            opt_steps=self.opt_steps,
        )

    def frozen_copy(self) -> "DQNAgent":
        """Create a lightweight inference-only copy on CPU (no replay buffer copied)."""
        copy_agent = DQNAgent(
            obs_dim=self.obs_dim,
            hidden_units=self.hidden_units,
            gamma=self.gamma,
            learning_rate=self.learning_rate,
            replay_capacity=max(self.batch_size, 64),
            warmup_steps=0,
            batch_size=self.batch_size,
            update_every_steps=self.update_every_steps,
            target_copy_every_steps=self.target_copy_every_steps,
            gradient_norm_limit=self.gradient_norm_limit,
            device="cpu",
            network_seed=self.network_seed,
            replay_seed=self.replay_seed,
            layout_id=self.layout_id,
            layout_scope=self.layout_scope,
        )
        copy_agent.load_online_arrays(self.export_online_arrays())
        copy_agent.sync_target()
        copy_agent.online_net.eval()
        copy_agent.target_net.eval()
        return copy_agent

    def export_online_arrays(self) -> dict[str, np.ndarray]:
        """Export online network weights as named NumPy arrays (no pickle)."""
        return {
            f"online.{name}": tensor.detach().cpu().numpy().copy()
            for name, tensor in self.online_net.state_dict().items()
        }

    def export_target_arrays(self) -> dict[str, np.ndarray]:
        return {
            f"target.{name}": tensor.detach().cpu().numpy().copy()
            for name, tensor in self.target_net.state_dict().items()
        }

    def export_optimizer_state(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Serialize Adam optimizer state into safe NumPy arrays + JSON metadata."""
        opt_sd = self.optimizer.state_dict()
        arrays: dict[str, np.ndarray] = {}
        state_meta: dict[str, dict[str, Any]] = {}
        for param_idx, pstate in opt_sd["state"].items():
            key_str = str(param_idx)
            entry_meta: dict[str, Any] = {}
            for field_name, val in pstate.items():
                if isinstance(val, torch.Tensor):
                    arr_key = f"opt.{key_str}.{field_name}"
                    arrays[arr_key] = val.detach().cpu().numpy().copy()
                    entry_meta[field_name] = {"tensor_key": arr_key}
                else:
                    entry_meta[field_name] = {"scalar": float(val)}
            state_meta[key_str] = entry_meta
        meta = {
            "param_groups": opt_sd["param_groups"],
            "state": state_meta,
        }
        return arrays, meta

    def load_online_arrays(self, arrays: dict[str, np.ndarray]) -> None:
        expected = self.online_net.state_dict()
        loaded: dict[str, torch.Tensor] = {}
        for name, ref_tensor in expected.items():
            key = f"online.{name}"
            if key not in arrays:
                raise ValueError(f"Missing DQN online weight {key!r}")
            arr = np.asarray(arrays[key])
            if tuple(arr.shape) != tuple(ref_tensor.shape):
                raise ValueError(
                    f"Shape mismatch for {key}: got {arr.shape}, expected {tuple(ref_tensor.shape)}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in DQN weight {key!r}")
            loaded[name] = torch.from_numpy(arr.copy()).to(
                device=self.device, dtype=ref_tensor.dtype
            )
        self.online_net.load_state_dict(loaded)

    def load_target_arrays(self, arrays: dict[str, np.ndarray]) -> None:
        expected = self.target_net.state_dict()
        loaded: dict[str, torch.Tensor] = {}
        for name, ref_tensor in expected.items():
            key = f"target.{name}"
            if key not in arrays:
                raise ValueError(f"Missing DQN target weight {key!r}")
            arr = np.asarray(arrays[key])
            if tuple(arr.shape) != tuple(ref_tensor.shape):
                raise ValueError(
                    f"Shape mismatch for {key}: got {arr.shape}, expected {tuple(ref_tensor.shape)}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in DQN weight {key!r}")
            loaded[name] = torch.from_numpy(arr.copy()).to(
                device=self.device, dtype=ref_tensor.dtype
            )
        self.target_net.load_state_dict(loaded)

    def load_optimizer_state(
        self,
        arrays: dict[str, np.ndarray],
        meta: dict[str, Any],
    ) -> None:
        reconstructed_state: dict[int, dict[str, Any]] = {}
        for key_str, entry_meta in meta.get("state", {}).items():
            p_idx = int(key_str)
            p_dict: dict[str, Any] = {}
            for field_name, spec in entry_meta.items():
                if "tensor_key" in spec:
                    arr = np.asarray(arrays[spec["tensor_key"]])
                    # Adam's 'step' tensor stays on CPU or device matching PyTorch expectations.
                    if field_name == "step":
                        p_dict[field_name] = torch.from_numpy(arr.copy())
                    else:
                        p_dict[field_name] = torch.from_numpy(arr.copy()).to(self.device)
                else:
                    p_dict[field_name] = spec["scalar"]
            reconstructed_state[p_idx] = p_dict
        opt_sd = {
            "state": reconstructed_state,
            "param_groups": meta["param_groups"],
        }
        self.optimizer.load_state_dict(opt_sd)

    def architecture_manifest(self) -> dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "hidden_units": list(self.hidden_units),
            "num_actions": 5,
            "parameters": {
                f"online.{name}": {
                    "shape": list(t.shape),
                    "dtype": str(t.detach().cpu().numpy().dtype),
                }
                for name, t in self.online_net.state_dict().items()
            },
        }
