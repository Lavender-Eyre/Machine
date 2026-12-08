"""Semantic tests for masked categorical, duration-aware offline learning."""
import unittest

import numpy as np
import torch

from offline_rl.highlevel_model import BC, IQL, bellman_target, expectile_loss


def make_batch(n=12, k=4):
    rng = np.random.default_rng(21)
    candidates = rng.normal(size=(n, k, 3)).astype(np.float32)
    mask = np.ones((n, k), dtype=bool)
    mask[:, -1] = False
    actions = candidates[:, :-1, 0].argmax(-1)
    return dict(context=rng.normal(size=(n, 2)).astype(np.float32),
                candidates=candidates, mask=mask, actions=actions,
                next_context=rng.normal(size=(n, 2)).astype(np.float32),
                next_candidates=rng.normal(size=(n, k, 3)).astype(np.float32),
                next_mask=mask.copy(), rewards=np.ones(n, dtype=np.float32),
                discounts=np.full(n, .99 ** 4, dtype=np.float32),
                terminals=np.zeros(n, dtype=np.float32))


class HighLevelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)

    def test_padded_logits_are_never_selected(self):
        agent = BC(2, 3, hidden_dim=16)
        b = make_batch()
        b["mask"][:] = False
        b["mask"][:, 2] = True
        b["candidates"][:, [0, 1, 3]] = np.nan
        self.assertTrue(np.all(agent.act(b) == 2))
        single = {k: b[k][0] for k in ("context", "candidates", "mask")}
        self.assertIsInstance(agent.act(single), int)
        self.assertEqual(agent.act(single), 2)

    def test_padding_does_not_change_logits(self):
        agent = BC(2, 3, hidden_dim=16)
        b = make_batch()
        obs = agent._observation(b)
        logits = agent.actor(*obs).detach()
        padded = {k: b[k].copy() for k in ("context", "candidates", "mask")}
        padded["candidates"] = np.concatenate((b["candidates"], np.full((12, 7, 3), 1e9)), 1)
        padded["mask"] = np.concatenate((b["mask"], np.zeros((12, 7), bool)), 1)
        new_logits = agent.actor(*agent._observation(padded)).detach()[:, :4]
        torch.testing.assert_close(logits, new_logits)

    def test_permutation_equivariance_and_value_invariance(self):
        agent = IQL(2, 3, hidden_dim=16)
        b = make_batch()
        perm = np.array([2, 0, 3, 1])
        p = {"context": b["context"], "candidates": b["candidates"][:, perm], "mask": b["mask"][:, perm]}
        obs, perm_obs = agent._observation(b), agent._observation(p)
        torch.testing.assert_close(agent.actor(*obs)[:, perm], agent.actor(*perm_obs))
        torch.testing.assert_close(agent.value(*obs), agent.value(*perm_obs))
        np.testing.assert_array_equal(perm[agent.act(p)], agent.act(b))

    def test_duration_and_true_terminal_targets(self):
        rewards = torch.tensor([2., 2., 2.])
        target = bellman_target(rewards, torch.tensor([0., 0., 1.]),
                                torch.tensor([10., 10., 10.]), torch.tensor([.9, .9 ** 4, .9]))
        torch.testing.assert_close(target, torch.tensor([11., 8.561, 2.]))

    def test_empty_next_mask_does_not_disable_timeout_bootstrap(self):
        agent = IQL(2, 3, hidden_dim=8)
        with torch.no_grad():
            for parameter in agent.value.parameters():
                parameter.zero_()
            agent.value.value[-1].bias.fill_(3.)
        b = make_batch(n=2)
        b["next_mask"][:] = False
        b["next_candidates"][:] = np.nan
        b["terminals"][1] = 1
        batch = agent._batch(b, critic=True)
        target = agent._bellman(batch)
        self.assertAlmostEqual(float(target[0].detach()), 1 + (.99 ** 4) * 3, places=5)
        self.assertAlmostEqual(float(target[1].detach()), 1.)
        metrics = agent.update(b)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))

    def test_empty_current_candidates_raise(self):
        b = make_batch()
        b["mask"][0] = False
        with self.assertRaises(ValueError):
            BC(2, 3, hidden_dim=8).act(b)

    def test_invalid_recorded_action_raises(self):
        agent = BC(2, 3, hidden_dim=8)
        for action in (3, 4, -1, .5):
            b = make_batch()
            b["actions"] = b["actions"].astype(float)
            b["actions"][0] = action
            with self.assertRaises(ValueError):
                agent.update(b)

    def test_expectile_positive_residual_larger_penalty(self):
        self.assertAlmostEqual(float(expectile_loss(torch.tensor([2.]), .7)), 2.8, places=6)
        self.assertAlmostEqual(float(expectile_loss(torch.tensor([-2.]), .7)), 1.2, places=6)

    def test_bc_learns_candidate_preference(self):
        agent = BC(2, 3, hidden_dim=24, lr=.003)
        b = make_batch(n=64)
        initial = agent.evaluate_batch(b)["actor_loss"]
        for _ in range(180):
            agent.update(b)
        final = agent.evaluate_batch(b)
        self.assertLess(final["actor_loss"], initial * .15)
        self.assertGreater(final["action_accuracy"], .95)

    def test_iql_updates_all_networks_and_target(self):
        agent = IQL(2, 3, hidden_dim=16, tau=.1)
        before = {name: [p.detach().clone() for p in getattr(agent, name).parameters()]
                  for name in ("actor", "q", "value", "q_target")}
        metrics = agent.update(make_batch())
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        for name in before:
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before[name], getattr(agent, name).parameters())), name)
        for prior, online, target in zip(before["q_target"], agent.q.parameters(), agent.q_target.parameters()):
            torch.testing.assert_close(target, prior * .9 + online * .1)

    def test_twin_q_minimum(self):
        agent = IQL(2, 3, hidden_dim=8)
        with torch.no_grad():
            for parameter in agent.q_target.parameters():
                parameter.zero_()
            agent.q_target.q1.score[-1].bias.fill_(4.)
            agent.q_target.q2.score[-1].bias.fill_(-2.)
        b = agent._batch(make_batch())
        torch.testing.assert_close(agent._target_q(b["obs"], b["actions"]), torch.full((12,), -2.))

    def test_checkpoint_roundtrip_and_continued_update(self):
        b = make_batch()
        for learner in (BC, IQL):
            agent = learner(2, 3, hidden_dim=8)
            agent.update(b)
            checkpoint = agent.state_dict()
            restored = learner(2, 3, hidden_dim=8)
            restored.load_state_dict(checkpoint)
            np.testing.assert_array_equal(agent.act(b), restored.act(b))
            m1, m2 = agent.update(b), restored.update(b)
            self.assertEqual(agent.updates, restored.updates)
            for name in m1:
                self.assertAlmostEqual(m1[name], m2[name], places=6)
            for a, c in zip(agent.actor.parameters(), restored.actor.parameters()):
                torch.testing.assert_close(a, c)

    def test_one_valid_candidate_has_finite_loss(self):
        b = make_batch()
        b["mask"][:] = False
        b["mask"][:, 1] = True
        b["actions"][:] = 1
        for learner in (BC, IQL):
            agent = learner(2, 3, hidden_dim=8)
            self.assertTrue(all(np.isfinite(v) for v in agent.update(b).values()))


if __name__ == "__main__":
    unittest.main()
