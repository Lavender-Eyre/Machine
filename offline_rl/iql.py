"""Small, self-contained PyTorch offline IQL and behavior-cloning learners.

Method: Kostrikov, Nair and Levine, *Offline Reinforcement Learning with
Implicit Q-Learning*, https://arxiv.org/abs/2110.06169 . The authors' reference
implementation is https://github.com/ikostrikov/implicit_q_learning . This is
an independent implementation, not a reproduction of their benchmark setup.

Defaults are initial, untuned project settings. In particular, this actor
uses a fixed-unit-variance Gaussian regression objective with its mean
constrained to the unit disk: 0.5 * ||mean(s) - a||^2 is its negative log
likelihood up to a constant. IQL weights that objective by exp(temperature
* advantage), capped at 100. Execution uses the deterministic mean, never
an unbounded Gaussian sample. This differs from learned-variance policies.

All updates use recorded actions only. The caller handles observation
normalization, reward scaling, dataset splits and random seeds. ``terminals``
must mean true MDP termination: time-limit truncation alone does NOT disable
bootstrapping. No environment interaction is performed in this module.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def expectile_loss(diff: torch.Tensor, expectile: float) -> torch.Tensor:
    """Upper expectile loss for diff = target_Q - V (positive gets tau)."""
    if not 0.0 < expectile < 1.0:
        raise ValueError("expectile must be strictly between 0 and 1")
    weight = torch.where(diff > 0, expectile, 1.0 - expectile)
    return (weight * diff.square()).mean()


def bellman_target(rewards, terminals, next_values, discount):
    """True terminal mask only; an episode timeout is not a terminal."""
    return rewards + discount * (1.0 - terminals) * next_values


def _mlp(input_dim: int, output_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class DiskActor(nn.Module):
    """Continuous displacement mean with Euclidean norm at most one."""

    def __init__(self, obs_dim, action_dim, hidden_dim):
        super().__init__()
        self.net = _mlp(obs_dim, action_dim, hidden_dim)

    def forward(self, observations):
        mean = torch.tanh(self.net(observations))
        return mean / torch.linalg.vector_norm(
            mean, dim=-1, keepdim=True
        ).clamp_min(1.0)


class TwinQ(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim):
        super().__init__()
        self.q1 = _mlp(obs_dim + action_dim, 1, hidden_dim)
        self.q2 = _mlp(obs_dim + action_dim, 1, hidden_dim)

    def forward(self, observations, actions):
        state_action = torch.cat((observations, actions), dim=-1)
        return self.q1(state_action).squeeze(-1), self.q2(state_action).squeeze(-1)


class _PolicyAPI:
    def _observations(self, observations, *, allow_single=False):
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        if allow_single and obs.ndim == 1:
            obs = obs.unsqueeze(0)
        if obs.ndim != 2 or obs.shape[1] != self.config["obs_dim"]:
            raise ValueError("observations must have shape (batch, obs_dim)")
        if obs.shape[0] == 0 or not torch.isfinite(obs).all():
            raise ValueError("observations must be nonempty and finite")
        return obs

    def _batch(self, batch: Mapping, *, critic=False):
        obs = self._observations(batch["observations"])
        actions = torch.as_tensor(batch["actions"], dtype=torch.float32, device=self.device)
        if actions.shape != (len(obs), self.config["action_dim"]):
            raise ValueError("actions must have shape (batch, action_dim)")
        if not torch.isfinite(actions).all():
            raise ValueError("actions must be finite")
        if (torch.linalg.vector_norm(actions, dim=-1) > 1.0001).any():
            raise ValueError("recorded actions must be displacements in the unit disk")
        result = {"observations": obs, "actions": actions}
        if critic:
            next_obs = self._observations(batch["next_observations"])
            if next_obs.shape != obs.shape:
                raise ValueError("next_observations must match observations shape")
            result["next_observations"] = next_obs
            for key in ("rewards", "terminals"):
                values = torch.as_tensor(batch[key], dtype=torch.float32, device=self.device)
                if values.shape not in ((len(obs),), (len(obs), 1)):
                    raise ValueError(f"{key} must have shape (batch,) or (batch, 1)")
                values = values.reshape(-1)
                if not torch.isfinite(values).all():
                    raise ValueError(f"{key} must be finite")
                result[key] = values
            terminals = result["terminals"]
            if ((terminals != 0) & (terminals != 1)).any():
                raise ValueError("terminals must contain only 0 and 1")
        return result

    @torch.no_grad()
    def act(self, observations):
        """Return deterministic displacement(s), shape (2,) or (batch, 2)."""
        single = np.ndim(observations) == 1 if not torch.is_tensor(observations) else observations.ndim == 1
        obs = self._observations(observations, allow_single=True)
        result = self.actor(obs).cpu().numpy()
        return result[0] if single else result

    @staticmethod
    def _step(optimizer, loss, network):
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), max_norm=10.0, error_if_nonfinite=True)
        optimizer.step()


def _validate_dimensions(obs_dim, action_dim, hidden_dim, lr):
    if obs_dim < 1 or hidden_dim < 1 or action_dim != 2 or lr <= 0:
        raise ValueError("positive obs_dim/hidden_dim/lr and action_dim=2 required")


class BC(_PolicyAPI):
    """Behavior cloning baseline using the same bounded actor as IQL."""

    def __init__(self, obs_dim, action_dim=2, hidden_dim=128, lr=3e-4, device="cpu"):
        _validate_dimensions(obs_dim, action_dim, hidden_dim, lr)
        self.device = torch.device(device)
        self.config = dict(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=hidden_dim, lr=lr)
        self.actor = DiskActor(obs_dim, action_dim, hidden_dim).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.updates = 0

    def update(self, batch):
        b = self._batch(batch)
        loss = 0.5 * (self.actor(b["observations"]) - b["actions"]).square().sum(-1).mean()
        self._step(self.actor_optimizer, loss, self.actor)
        self.updates += 1
        return {"actor_loss": float(loss.detach()), "action_mse": float(loss.detach())}

    @torch.no_grad()
    def evaluate_batch(self, batch):
        b = self._batch(batch)
        loss = 0.5 * (self.actor(b["observations"]) - b["actions"]).square().sum(-1).mean()
        return {"actor_loss": float(loss), "action_mse": float(loss)}

    def state_dict(self):
        # Deep copy permits an in-memory "best checkpoint" without later aliasing.
        return copy.deepcopy(dict(
            version=1, algorithm="bc", config=self.config, updates=self.updates,
            actor=self.actor.state_dict(), actor_optimizer=self.actor_optimizer.state_dict(),
        ))

    def load_state_dict(self, state: Mapping[str, Any]):
        if state.get("version") != 1 or state.get("algorithm") != "bc":
            raise ValueError("incompatible BC checkpoint")
        self.__init__(**state["config"], device=self.device)
        self.actor.load_state_dict(state["actor"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.updates = int(state["updates"])


class IQL(_PolicyAPI):
    """Twin-Q IQL with expectile V and advantage-weighted behavior cloning.

    ``temperature`` multiplies advantage (inverse-temperature convention).
    The value target is min(target_Q1(s,a), target_Q2(s,a)); Q is trained on
    r + gamma * (1-terminal) * V(s'). Only Q has a Polyak target network.
    """

    def __init__(self, obs_dim, action_dim=2, hidden_dim=128, lr=3e-4,
                 discount=.99, expectile=.7, temperature=3., tau=.005, device="cpu"):
        _validate_dimensions(obs_dim, action_dim, hidden_dim, lr)
        if not 0 <= discount <= 1 or not 0 < expectile < 1 or temperature <= 0 or not 0 < tau <= 1:
            raise ValueError("invalid discount, expectile, temperature or Polyak tau")
        self.device = torch.device(device)
        self.config = dict(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=hidden_dim,
                           lr=lr, discount=discount, expectile=expectile,
                           temperature=temperature, tau=tau)
        self.actor = DiskActor(obs_dim, action_dim, hidden_dim).to(self.device)
        self.q = TwinQ(obs_dim, action_dim, hidden_dim).to(self.device)
        self.q_target = copy.deepcopy(self.q).requires_grad_(False)
        self.value = _mlp(obs_dim, 1, hidden_dim).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q_optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=lr)
        self.updates = 0

    def _advantage_weights(self, advantage):
        log_weights = (self.config["temperature"] * advantage).clamp(max=math.log(100.0))
        return log_weights.exp()

    def _target_q(self, observations, actions):
        q1, q2 = self.q_target(observations, actions)
        return torch.minimum(q1, q2)

    def _bellman(self, b):
        return bellman_target(b["rewards"], b["terminals"],
                              self.value(b["next_observations"]).squeeze(-1),
                              self.config["discount"])

    def update(self, batch):
        b = self._batch(batch, critic=True)
        obs, actions = b["observations"], b["actions"]
        with torch.no_grad():
            target_q = self._target_q(obs, actions)
        values = self.value(obs).squeeze(-1)
        advantage = target_q - values
        weights = self._advantage_weights(advantage.detach())
        value_loss = expectile_loss(advantage, self.config["expectile"])
        self._step(self.value_optimizer, value_loss, self.value)

        with torch.no_grad():
            target = self._bellman(b)
        q1, q2 = self.q(obs, actions)
        q_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self._step(self.q_optimizer, q_loss, self.q)

        errors = (self.actor(obs) - actions).square().sum(-1)
        actor_loss = (weights * 0.5 * errors).mean()
        self._step(self.actor_optimizer, actor_loss, self.actor)
        with torch.no_grad():
            for target_parameter, parameter in zip(self.q_target.parameters(), self.q.parameters()):
                target_parameter.lerp_(parameter, self.config["tau"])
        self.updates += 1
        return dict(actor_loss=float(actor_loss.detach()), q_loss=float(q_loss.detach()),
                    value_loss=float(value_loss.detach()), action_mse=float((0.5 * errors).mean().detach()),
                    q_mean=float(target_q.mean()), value_mean=float(values.mean().detach()),
                    advantage_mean=float(advantage.mean().detach()), weight_mean=float(weights.mean()),
                    target_mean=float(target.mean()))

    @torch.no_grad()
    def evaluate_batch(self, batch):
        """Loss diagnostics without optimizer steps or target-network changes."""
        b = self._batch(batch, critic=True)
        obs, actions = b["observations"], b["actions"]
        target_q = self._target_q(obs, actions)
        values = self.value(obs).squeeze(-1)
        advantage = target_q - values
        weights = self._advantage_weights(advantage)
        target = self._bellman(b)
        q1, q2 = self.q(obs, actions)
        errors = (self.actor(obs) - actions).square().sum(-1)
        return dict(actor_loss=float((weights * 0.5 * errors).mean()),
                    q_loss=float(F.mse_loss(q1, target) + F.mse_loss(q2, target)),
                    value_loss=float(expectile_loss(advantage, self.config["expectile"])),
                    action_mse=float((0.5 * errors).mean()), q_mean=float(target_q.mean()),
                    value_mean=float(values.mean()), advantage_mean=float(advantage.mean()),
                    weight_mean=float(weights.mean()), target_mean=float(target.mean()))

    def state_dict(self):
        return copy.deepcopy(dict(
            version=1, algorithm="iql", config=self.config, updates=self.updates,
            actor=self.actor.state_dict(), q=self.q.state_dict(), q_target=self.q_target.state_dict(),
            value=self.value.state_dict(), actor_optimizer=self.actor_optimizer.state_dict(),
            q_optimizer=self.q_optimizer.state_dict(), value_optimizer=self.value_optimizer.state_dict(),
        ))

    def load_state_dict(self, state: Mapping[str, Any]):
        if state.get("version") != 1 or state.get("algorithm") != "iql":
            raise ValueError("incompatible IQL checkpoint")
        self.__init__(**state["config"], device=self.device)
        for name in ("actor", "q", "q_target", "value", "actor_optimizer", "q_optimizer", "value_optimizer"):
            getattr(self, name).load_state_dict(state[name])
        self.updates = int(state["updates"])
