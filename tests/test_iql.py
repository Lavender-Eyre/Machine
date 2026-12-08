"""CPU regression checks: python -m unittest tests.test_iql -v."""

import copy
import io
import unittest

import numpy as np
import torch

from offline_rl.iql import BC, IQL, bellman_target, expectile_loss


class IQLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(17)
        self.batch = {
            "observations": torch.randn(16, 5),
            "actions": torch.tensor([[.5, -.25]]).repeat(16, 1),
            "rewards": torch.linspace(-.2, 1., 16),
            "next_observations": torch.randn(16, 5),
            "terminals": torch.tensor([0.] * 15 + [1.]),
            # A truncation alone must leave the corresponding terminal zero.
            "timeouts": torch.tensor([1.] + [0.] * 15),
        }

    def make_iql(self, **kwargs):
        return IQL(5, hidden_dim=16, **kwargs)

    def test_expectile_positive_residual_has_larger_weight(self):
        self.assertAlmostEqual(float(expectile_loss(torch.tensor([2.]), .7)), 2.8, places=6)
        self.assertAlmostEqual(float(expectile_loss(torch.tensor([-2.]), .7)), 1.2, places=6)
        # At the mean of {0, 2}, upper-expectile gradient pushes V upward.
        value = torch.tensor(1., requires_grad=True)
        expectile_loss(torch.tensor([0., 2.]) - value, .7).backward()
        self.assertLess(value.grad.item(), 0)

    def test_terminal_stops_but_timeout_bootstraps(self):
        model = self.make_iql(discount=.9)
        with torch.no_grad():
            for p in model.value.parameters():
                p.zero_()
            model.value[-1].bias.fill_(5.)
        b = copy.deepcopy(self.batch)
        b["rewards"] = torch.ones(16)
        target = model._bellman(model._batch(b, critic=True))
        self.assertAlmostEqual(target[0].item(), 5.5)  # timeout, not terminal
        self.assertAlmostEqual(target[-1].item(), 1.)
        expected = bellman_target(torch.tensor([1., 1.]), torch.tensor([0., 1.]),
                                  torch.tensor([5., 5.]), .9)
        torch.testing.assert_close(expected, torch.tensor([5.5, 1.]))

    def test_target_uses_minimum_of_both_qs(self):
        model = self.make_iql()
        with torch.no_grad():
            for p in model.q_target.parameters():
                p.zero_()
            model.q_target.q1[-1].bias.fill_(7.)
            model.q_target.q2[-1].bias.fill_(2.)
        actual = model._target_q(self.batch["observations"], self.batch["actions"])
        torch.testing.assert_close(actual, torch.full((16,), 2.))

    def test_update_changes_all_trainable_networks_and_polyak_target(self):
        model = self.make_iql(tau=.2)
        before = copy.deepcopy(model.state_dict())
        metrics = model.update(self.batch)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertEqual(model.updates, 1)
        for name in ("actor", "q", "value"):
            self.assertTrue(any(not torch.equal(p, before[name][k])
                                for k, p in getattr(model, name).state_dict().items()))
        for key, after in model.q_target.state_dict().items():
            expected = .8 * before["q_target"][key] + .2 * model.q.state_dict()[key]
            torch.testing.assert_close(after, expected)
        self.assertTrue(all(p.grad is None for p in model.q_target.parameters()))

    def test_bc_learns_recorded_actions(self):
        model = BC(5, hidden_dim=16, lr=.01)
        initial = model.evaluate_batch(self.batch)["action_mse"]
        for _ in range(40):
            model.update(self.batch)
        self.assertLess(model.evaluate_batch(self.batch)["action_mse"], initial * .1)

    def test_actions_stay_in_unit_disk_even_for_large_logits(self):
        for model in (self.make_iql(), BC(5, hidden_dim=16)):
            with torch.no_grad():
                model.actor.net[-1].bias.fill_(100.)
            result = model.act(np.ones((10, 5), dtype=np.float32))
            self.assertEqual(result.shape, (10, 2))
            self.assertTrue(np.all(np.linalg.norm(result, axis=1) <= 1.000001))
            self.assertEqual(model.act(torch.ones(5)).shape, (2,))

    def test_checkpoint_restores_predictions_and_exact_training_continuation(self):
        for original in (self.make_iql(), BC(5, hidden_dim=16)):
            original.update(self.batch)
            saved = original.state_dict()
            buffer = io.BytesIO()
            torch.save(saved, buffer)
            buffer.seek(0)
            restored = type(original)(5, hidden_dim=8, lr=.01)
            restored.load_state_dict(torch.load(buffer, weights_only=True))
            np.testing.assert_array_equal(original.act(self.batch["observations"]),
                                          restored.act(self.batch["observations"]))
            self.assertEqual(original.config, restored.config)
            self.assertEqual(original.updates, restored.updates)
            m1, m2 = original.update(self.batch), restored.update(self.batch)
            self.assertEqual(m1, m2)
            np.testing.assert_array_equal(original.act(self.batch["observations"]),
                                          restored.act(self.batch["observations"]))
            # The in-memory checkpoint must not change when training resumes.
            for name, value in saved["actor"].items():
                self.assertTrue(torch.equal(value, torch.load(io.BytesIO(buffer.getvalue()), weights_only=True)["actor"][name]))

    def test_evaluation_does_not_modify_parameters_or_update_count(self):
        model = self.make_iql()
        before = model.state_dict()
        metrics = model.evaluate_batch(self.batch)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertEqual(model.updates, 0)
        for name in ("actor", "q", "q_target", "value"):
            for key, value in getattr(model, name).state_dict().items():
                torch.testing.assert_close(value, before[name][key], rtol=0, atol=0)

    def test_actor_weights_are_detached_and_bounded(self):
        model = self.make_iql()
        weights = model._advantage_weights(torch.tensor([-1000., 0., 1000.]))
        self.assertTrue(torch.isfinite(weights).all())
        torch.testing.assert_close(weights, torch.tensor([0., 1., 100.]))

    def test_column_rewards_cannot_accidentally_broadcast(self):
        model = self.make_iql()
        a = model.evaluate_batch(self.batch)
        b = copy.deepcopy(self.batch)
        b["rewards"] = b["rewards"].unsqueeze(-1)
        b["terminals"] = b["terminals"].unsqueeze(-1)
        self.assertEqual(a, model.evaluate_batch(b))

    def test_bad_shapes_nonfinite_and_out_of_range_actions_rejected(self):
        model = self.make_iql()
        for key, replacement in (("actions", torch.ones(16, 2)),
                                 ("terminals", torch.full((16,), .5)),
                                 ("rewards", torch.ones(16, 16)),
                                 ("observations", torch.full((16, 5), float("nan")))):
            b = dict(self.batch)
            b[key] = replacement
            with self.assertRaises(ValueError):
                model.update(b)


if __name__ == "__main__":
    unittest.main()
