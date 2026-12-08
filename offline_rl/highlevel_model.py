"""Masked, permutation-equivariant option policies for offline exploration.

Actions are indices into observed safe viewpoint candidates, not motor commands.
IQL follows Kostrikov et al. (https://arxiv.org/abs/2110.06169), independently
implemented for a variable discrete action set and semi-Markov options. Each
recorded reward is an already discounted option return; ``discounts`` contains
gamma ** option_duration. No interaction or geometric fallback occurs here.

Inputs are online belief-derived features only. Candidate ordering has no
semantic meaning. Padded candidates are excluded from pooling and selection.
Empty next candidate sets are allowed: V still evaluates their context for a
nonterminal truncation. Only a true terminal disables Bellman bootstrapping.
All initial hyperparameters are engineering presets, not benchmark claims.
"""
from __future__ import annotations

import copy
import math
from typing import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def expectile_loss(diff, expectile=.7):
    if not 0 < expectile < 1:
        raise ValueError("expectile must be strictly between 0 and 1")
    return (torch.where(diff > 0, expectile, 1 - expectile) * diff.square()).mean()


def bellman_target(rewards, terminals, next_values, discounts):
    return rewards + discounts * (1 - terminals) * next_values


def _mlp(input_dim, output_dim, hidden_dim):
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                         nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                         nn.Linear(hidden_dim, output_dim))


class SetEncoder(nn.Module):
    """Mask-aware mean/max summaries, invariant to candidate ordering."""
    def __init__(self, candidate_dim, hidden_dim):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(candidate_dim, hidden_dim), nn.ReLU())

    def forward(self, candidates, mask):
        # Zero padding before the MLP so arbitrary padded values have no effect.
        clean = torch.where(mask.unsqueeze(-1), candidates, torch.zeros_like(candidates))
        embedded = self.embed(clean)
        weights = mask.unsqueeze(-1).to(embedded.dtype)
        mean = (embedded * weights).sum(1) / weights.sum(1).clamp_min(1)
        maximum = embedded.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        maximum = torch.where(mask.any(1, keepdim=True), maximum, torch.zeros_like(maximum))
        return embedded, torch.cat((mean, maximum), dim=-1)


class CandidateScorer(nn.Module):
    def __init__(self, context_dim, candidate_dim, hidden_dim):
        super().__init__()
        self.encoder = SetEncoder(candidate_dim, hidden_dim)
        self.score = _mlp(context_dim + candidate_dim + 2 * hidden_dim, 1, hidden_dim)

    def forward(self, context, candidates, mask):
        _, pooled = self.encoder(candidates, mask)
        clean = torch.where(mask.unsqueeze(-1), candidates, torch.zeros_like(candidates))
        summary = torch.cat((context, pooled), -1).unsqueeze(1).expand(-1, candidates.shape[1], -1)
        return self.score(torch.cat((summary, clean), -1)).squeeze(-1)


class MaskedActor(CandidateScorer):
    def forward(self, context, candidates, mask):
        return super().forward(context, candidates, mask).masked_fill(~mask, -torch.inf)


class SetValue(nn.Module):
    def __init__(self, context_dim, candidate_dim, hidden_dim):
        super().__init__()
        self.encoder = SetEncoder(candidate_dim, hidden_dim)
        self.value = _mlp(context_dim + 2 * hidden_dim, 1, hidden_dim)

    def forward(self, context, candidates, mask):
        _, pooled = self.encoder(candidates, mask)
        return self.value(torch.cat((context, pooled), -1)).squeeze(-1)


class TwinQ(nn.Module):
    def __init__(self, context_dim, candidate_dim, hidden_dim):
        super().__init__()
        self.q1 = CandidateScorer(context_dim, candidate_dim, hidden_dim)
        self.q2 = CandidateScorer(context_dim, candidate_dim, hidden_dim)

    def forward(self, context, candidates, mask, actions):
        index = actions[:, None]
        return (self.q1(context, candidates, mask).gather(1, index).squeeze(1),
                self.q2(context, candidates, mask).gather(1, index).squeeze(1))


class _API:
    def _observation(self, observation, *, single=False, allow_empty=False):
        context = torch.as_tensor(observation["context"], dtype=torch.float32, device=self.device)
        candidates = torch.as_tensor(observation["candidates"], dtype=torch.float32, device=self.device)
        raw_mask = torch.as_tensor(observation["mask"], device=self.device)
        if raw_mask.dtype != torch.bool:
            if ((raw_mask != 0) & (raw_mask != 1)).any():
                raise ValueError("mask must be boolean or binary")
        mask = raw_mask.bool()
        if single and context.ndim == 1:
            context, candidates, mask = context[None], candidates[None], mask[None]
        if context.ndim != 2 or context.shape[0] < 1 or context.shape[1] != self.config["context_dim"]:
            raise ValueError("invalid context shape")
        if (candidates.ndim != 3 or candidates.shape[0] != context.shape[0]
                or candidates.shape[1] < 1 or candidates.shape[2] != self.config["candidate_dim"]):
            raise ValueError("invalid candidate shape (keep one padded slot for an empty set)")
        if mask.shape != candidates.shape[:2]:
            raise ValueError("mask must match batch and candidate dimensions")
        if not torch.isfinite(context).all() or not torch.isfinite(candidates[mask]).all():
            raise ValueError("context and valid candidates must be finite")
        if not allow_empty and not mask.any(1).all():
            raise ValueError("current states must have at least one valid candidate")
        return context, candidates, mask

    def _batch(self, batch, critic=False):
        obs = self._observation(batch)
        context, candidates, mask = obs
        raw_actions = torch.as_tensor(batch["actions"], device=self.device)
        if raw_actions.ndim == 2 and raw_actions.shape[1] == 1:
            raw_actions = raw_actions[:, 0]
        if raw_actions.shape != (context.shape[0],) or not torch.isfinite(raw_actions).all():
            raise ValueError("actions must be one finite candidate index per row")
        actions = raw_actions.long()
        if not torch.equal(raw_actions, actions.to(raw_actions.dtype)):
            raise ValueError("actions must be integer indices")
        if (actions < 0).any() or (actions >= mask.shape[1]).any():
            raise ValueError("action index outside candidate set")
        if not mask.gather(1, actions[:, None]).all():
            raise ValueError("recorded action selects a padded candidate")
        result = dict(obs=obs, actions=actions)
        if critic:
            next_obs = self._observation({key: batch["next_" + key] for key in ("context", "candidates", "mask")}, allow_empty=True)
            if next_obs[0].shape[0] != context.shape[0]:
                raise ValueError("current and next batch sizes differ")
            result["next_obs"] = next_obs
            for key in ("rewards", "discounts", "terminals"):
                values = torch.as_tensor(batch[key], dtype=torch.float32, device=self.device)
                if values.shape not in ((context.shape[0],), (context.shape[0], 1)):
                    raise ValueError(f"{key} must have one value per row")
                values = values.reshape(-1)
                if not torch.isfinite(values).all():
                    raise ValueError(f"nonfinite {key}")
                result[key] = values
            if ((result["terminals"] != 0) & (result["terminals"] != 1)).any():
                raise ValueError("terminals must be binary")
            if ((result["discounts"] < 0) | (result["discounts"] > 1)).any():
                raise ValueError("discounts must lie in [0, 1]")
        return result

    @torch.no_grad()
    def act(self, observation):
        single = np.ndim(observation["context"]) == 1
        obs = self._observation(observation, single=True)
        actions = self.actor(*obs).argmax(-1).cpu().numpy()
        return int(actions[0]) if single else actions

    @staticmethod
    def _step(optimizer, loss, network):
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 10., error_if_nonfinite=True)
        optimizer.step()

    def _classification(self, obs, actions):
        logits = self.actor(*obs)
        nll = F.cross_entropy(logits, actions, reduction="none")
        accuracy = (logits.argmax(-1) == actions).float().mean()
        return nll, accuracy


def _validate(context_dim, candidate_dim, hidden_dim, lr):
    if min(context_dim, candidate_dim, hidden_dim) < 1 or lr <= 0:
        raise ValueError("positive dimensions and learning rate required")


class BC(_API):
    def __init__(self, context_dim, candidate_dim, hidden_dim=128, lr=3e-4, device="cpu"):
        _validate(context_dim, candidate_dim, hidden_dim, lr)
        self.device = torch.device(device)
        self.config = dict(context_dim=context_dim, candidate_dim=candidate_dim, hidden_dim=hidden_dim, lr=lr)
        self.actor = MaskedActor(context_dim, candidate_dim, hidden_dim).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.updates = 0

    def update(self, batch):
        b = self._batch(batch)
        nll, accuracy = self._classification(b["obs"], b["actions"])
        loss = nll.mean()
        self._step(self.actor_optimizer, loss, self.actor)
        self.updates += 1
        return dict(actor_loss=float(loss.detach()), action_accuracy=float(accuracy))

    @torch.no_grad()
    def evaluate_batch(self, batch):
        b = self._batch(batch)
        nll, accuracy = self._classification(b["obs"], b["actions"])
        return dict(actor_loss=float(nll.mean()), action_accuracy=float(accuracy))

    def state_dict(self):
        return copy.deepcopy(dict(version=1, algorithm="highlevel_bc", config=self.config,
                                  actor=self.actor.state_dict(), actor_optimizer=self.actor_optimizer.state_dict(),
                                  updates=self.updates))

    def load_state_dict(self, state: Mapping):
        if state.get("version") != 1 or state.get("algorithm") != "highlevel_bc":
            raise ValueError("incompatible high-level BC checkpoint")
        self.__init__(**state["config"], device=self.device)
        self.actor.load_state_dict(state["actor"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.updates = int(state["updates"])


class IQL(_API):
    def __init__(self, context_dim, candidate_dim, hidden_dim=128, lr=3e-4,
                 expectile=.7, temperature=3., tau=.005, device="cpu"):
        _validate(context_dim, candidate_dim, hidden_dim, lr)
        if not 0 < expectile < 1 or temperature <= 0 or not 0 < tau <= 1:
            raise ValueError("invalid expectile, temperature or target rate")
        self.device = torch.device(device)
        self.config = dict(context_dim=context_dim, candidate_dim=candidate_dim, hidden_dim=hidden_dim,
                           lr=lr, expectile=expectile, temperature=temperature, tau=tau)
        self.actor = MaskedActor(context_dim, candidate_dim, hidden_dim).to(self.device)
        self.q = TwinQ(context_dim, candidate_dim, hidden_dim).to(self.device)
        self.q_target = copy.deepcopy(self.q).requires_grad_(False)
        self.value = SetValue(context_dim, candidate_dim, hidden_dim).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q_optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=lr)
        self.updates = 0

    def _target_q(self, obs, actions):
        q1, q2 = self.q_target(*obs, actions)
        return torch.minimum(q1, q2)

    def _bellman(self, b):
        return bellman_target(b["rewards"], b["terminals"], self.value(*b["next_obs"]), b["discounts"])

    def _weights(self, advantage):
        return (self.config["temperature"] * advantage).clamp(max=math.log(100.)).exp()

    def update(self, batch):
        b = self._batch(batch, critic=True)
        with torch.no_grad():
            target_q = self._target_q(b["obs"], b["actions"])
        values = self.value(*b["obs"])
        advantage = target_q - values
        weights = self._weights(advantage.detach())
        value_loss = expectile_loss(advantage, self.config["expectile"])
        self._step(self.value_optimizer, value_loss, self.value)
        with torch.no_grad():
            target = self._bellman(b)
        q1, q2 = self.q(*b["obs"], b["actions"])
        q_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self._step(self.q_optimizer, q_loss, self.q)
        nll, accuracy = self._classification(b["obs"], b["actions"])
        actor_loss = (weights * nll).mean()
        self._step(self.actor_optimizer, actor_loss, self.actor)
        with torch.no_grad():
            for target_parameter, parameter in zip(self.q_target.parameters(), self.q.parameters()):
                target_parameter.lerp_(parameter, self.config["tau"])
        self.updates += 1
        return dict(actor_loss=float(actor_loss.detach()), action_nll=float(nll.mean().detach()),
                    action_accuracy=float(accuracy), q_loss=float(q_loss.detach()),
                    value_loss=float(value_loss.detach()), q_mean=float(target_q.mean()),
                    value_mean=float(values.mean().detach()), advantage_mean=float(advantage.mean().detach()),
                    weight_mean=float(weights.mean()), target_mean=float(target.mean()))

    @torch.no_grad()
    def evaluate_batch(self, batch):
        b = self._batch(batch, critic=True)
        target_q = self._target_q(b["obs"], b["actions"])
        values = self.value(*b["obs"])
        advantage = target_q - values
        q1, q2 = self.q(*b["obs"], b["actions"])
        target = self._bellman(b)
        nll, accuracy = self._classification(b["obs"], b["actions"])
        return dict(actor_loss=float((self._weights(advantage) * nll).mean()),
                    action_nll=float(nll.mean()), action_accuracy=float(accuracy),
                    q_loss=float(F.mse_loss(q1, target) + F.mse_loss(q2, target)),
                    value_loss=float(expectile_loss(advantage, self.config["expectile"])),
                    q_mean=float(target_q.mean()), value_mean=float(values.mean()),
                    advantage_mean=float(advantage.mean()), target_mean=float(target.mean()))

    def state_dict(self):
        return copy.deepcopy(dict(version=1, algorithm="highlevel_iql", config=self.config, updates=self.updates,
                                  actor=self.actor.state_dict(), q=self.q.state_dict(),
                                  q_target=self.q_target.state_dict(), value=self.value.state_dict(),
                                  actor_optimizer=self.actor_optimizer.state_dict(),
                                  q_optimizer=self.q_optimizer.state_dict(), value_optimizer=self.value_optimizer.state_dict()))

    def load_state_dict(self, state: Mapping):
        if state.get("version") != 1 or state.get("algorithm") != "highlevel_iql":
            raise ValueError("incompatible high-level IQL checkpoint")
        self.__init__(**state["config"], device=self.device)
        for name in ("actor", "q", "q_target", "value", "actor_optimizer", "q_optimizer", "value_optimizer"):
            getattr(self, name).load_state_dict(state[name])
        self.updates = int(state["updates"])


HighLevelBC = BC
HighLevelIQL = IQL
