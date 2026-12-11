"""Regression tests for bugs fixed during the repository cleanup audit."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import gymnasium as gym
import highway_env  # noqa: F401
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import baseline_classical
import env_config
import ppo
import ppo_lstm
from deepset_v2.env import make_deepset_env_v2
from scripts import evaluate_av_metrics, train_deepset_v2


class TestAuditFixes(unittest.TestCase):
    def test_deepset_benchmark_speed_ladder_and_val_seed_disjoint(self) -> None:
        """#1: DeepSet v2 baseline uses [20, 25, 30] under 'current' and val seeds avoid 4000-4099."""
        policies = evaluate_av_metrics.get_benchmark_policies()
        ds_specs = [p for p in policies if p["type"] == "deepset_v2"]
        self.assertEqual(len(ds_specs), 1)
        self.assertEqual(ds_specs[0]["profile"], "current")
        self.assertEqual(ds_specs[0]["target_speeds"], [20.0, 25.0, 30.0])

        orig_argv = sys.argv
        try:
            sys.argv = ["train_deepset_v2.py"]
            args = train_deepset_v2.parse_args()
        finally:
            sys.argv = orig_argv
        val_seeds = set(range(args.val_seed_start, args.val_seed_start + args.val_seeds))
        heldout_seeds = set(range(4000, 4100))
        self.assertTrue(val_seeds.isdisjoint(heldout_seeds))

    def test_ppo_eval_resolves_profile_from_obs_dim(self) -> None:
        """#2: Evaluating a 75-dim front_only PPO checkpoint resolves current_75 without crashing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "new_front_only_75.pt")
            agent = ppo.Agent(obs_dim=75, action_dim=5)
            torch.save(agent.state_dict(), ckpt_path)

            res = ppo.evaluate_ppo_policy(
                model_path=ckpt_path,
                scenario="highway",
                tier="front_only",
                episodes=1,
                seed_start=2000,
                device=torch.device("cpu"),
                profile=None,
            )
            self.assertEqual(res["profile"], "current_75")
            self.assertEqual(res["episodes"], 1)

    def test_ppo_lstm_eval_resolves_profile_from_obs_dim(self) -> None:
        """#2: Evaluating a 75-dim front_only PPO-LSTM checkpoint resolves current_75."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "new_lstm_front_only_75.pt")
            agent = ppo_lstm.RecurrentAgent(obs_dim=75, action_dim=5, hidden_dim=128)
            torch.save(agent.state_dict(), ckpt_path)

            res = ppo_lstm.evaluate_ppo_lstm_policy(
                model_path=ckpt_path,
                scenario="highway",
                tier="front_only",
                episodes=1,
                seed_start=2000,
                profile=None,
            )
            self.assertEqual(res["profile"], "current_75")
            self.assertEqual(res["episodes"], 1)

    def test_mobil_politeness_affects_lane_change(self) -> None:
        """#5: Non-zero politeness penalizes cutting in front of a faster follower."""
        neighbors = {
            "lead_current": {"dx": 55.0, "v": 19.0},
            "lead_left": None,
            # Faster trailing car in left lane: passes safety (-0.61 >= -2.0) but slows by 2.16 m/s^2
            "lag_left": {"dx": -80.0, "v": 25.0},
            "lead_right": {"dx": 20.0, "v": 18.0},
            "lag_right": None,
        }
        selfish_params = dict(baseline_classical.DEFAULT_IDM_PARAMS, politeness=0.0)
        polite_params = dict(baseline_classical.DEFAULT_IDM_PARAMS, politeness=1.0)

        act_selfish = baseline_classical.evaluate_mobil_lane_change(
            ego_speed=20.0, ego_lane=1, neighbors=neighbors, lanes_count=4, params=selfish_params
        )
        act_polite = baseline_classical.evaluate_mobil_lane_change(
            ego_speed=20.0, ego_lane=1, neighbors=neighbors, lanes_count=4, params=polite_params
        )
        self.assertEqual(act_selfish, 0)
        self.assertIsNone(act_polite)

    def test_lateral_debounce_records_filtered_action_for_jitter(self) -> None:
        """#6: Debounced opposing lateral action records filtered_action=1 (IDLE) in _prev_action."""
        env = env_config.make_optimal_env(
            lanes_count=4, vehicles_count=1, seed=42, frame_stack_k=0, lateral_debounce_steps=3
        )
        env.reset(seed=42)
        env.step(0)  # LANE_LEFT sets lock_dir=0, lock_timer=3
        self.assertEqual(env._prev_action, 0)
        env.step(2)  # Opposing LANE_RIGHT debounced to filtered_action=1 (IDLE)
        self.assertEqual(env._prev_action, 1)
        env.close()

    def test_tactical_wrapper_rejects_more_than_four_lanes(self) -> None:
        """#17: TacticalLaneObservationWrapper raises ValueError if lanes_count > 4 when compute_obs=True."""
        base = gym.make("highway-fast-v0", config={"lanes_count": 5, "vehicles_count": 5})
        try:
            with self.assertRaises(ValueError):
                env_config.TacticalLaneObservationWrapper(base, compute_obs=True)
            # Allowed when compute_obs=False (reward/mask only, e.g. permutation-invariant obs)
            wrapped = env_config.TacticalLaneObservationWrapper(base, compute_obs=False)
            obs, _ = wrapped.reset(seed=0)
            self.assertEqual(obs.shape, (0,))
        finally:
            base.close()

    def test_deepset_skips_unused_tactical_obs(self) -> None:
        """#18: make_deepset_env_v2 configures inner tactical wrapper with compute_obs=False."""
        env = make_deepset_env_v2(tier="full_adas", scenario="highway", seed=42)
        try:
            curr = env
            tactical = None
            while curr is not None:
                if isinstance(curr, env_config.TacticalLaneObservationWrapper):
                    tactical = curr
                    break
                curr = getattr(curr, "env", None)
            self.assertIsNotNone(tactical)
            self.assertFalse(tactical.compute_obs)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
