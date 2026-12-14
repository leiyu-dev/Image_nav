import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.dense import DenseRegistration, separated
from go2_gs_image_nav.gsnav.recovery import Relocalizer
from go2_gs_image_nav.gsnav.review import PoseReview
from go2_gs_image_nav.gsnav.safety import ActionShield
from go2_gs_image_nav.navigator import PoseTracker
from go2_gs_image_nav.scripts.benchmark import shortest
from go2_gs_image_nav.scripts.summarize_final import audit, metrics, SEEDS, VARIANTS


class EvaluationTests(unittest.TestCase):
    def test_external_goal_does_not_count_as_a_failure(self):
        row = dict(status='reached', success=None, false_arrival=None, actual_m=None, projection_m=.15,
                   contact=False, fallen=False, scale=1., rmse_m=.03, spl=None, wall_s=1., changes=[])
        stats = metrics([row])
        self.assertEqual(stats['reached'], 1)
        for key in ('success', 'false_arrival', 'contact_free_success', 'median_m', 'spl'):
            self.assertIsNone(stats[key])

    def test_all_pairs_and_profiles_are_required(self):
        rows = []
        def pair(profile, seed, case, photo=None):
            for variant in VARIANTS if profile == 'standard' else ('base','final'):
                rows.append(dict(profile=profile, seed=seed, case=case, photo=photo,
                                 task=f'{seed}-{case}', variant=variant))
        for seed in sum(SEEDS.values(), ()):
            for case in range(10):
                pair('standard', seed, case)
        for profile in ('slip','gain','extended'):
            for case in range(5):
                pair(profile, 41101, case)
        for photo in ('doorway','humanoid'):
            pair('external', 41101, 0, photo)
        audit(rows)
        for invalid in (rows[:-1], rows[:-2], rows + rows[:1], [dict(rows[0], task='other')] + rows[1:]):
            with self.assertRaises(ValueError):
                audit(invalid)


class FinalTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path(__file__).resolve().parents[1] / 'config/final.json')
        tracker = PoseTracker(np.eye(4), adaptive=True)
        tracker.predict(np.eye(4), 'a')
        tracker.correct(SimpleNamespace(T_navigation_camera=np.eye(4)), np.eye(4), 'a')
        self.nav = SimpleNamespace(config=self.config, tracker=tracker, review=PoseReview(self.config, Mock()))
        self.recovery = Relocalizer(self.nav)

    def test_preset_isolation(self):
        self.assertTrue(self.config['gsnav']['closed_loop'])
        self.assertFalse(load_config()['gsnav'].get('closed_loop', False))
        self.assertEqual(self.config['local_policy']['stopping_radius_m'], .22)

    def test_adaptation_and_epoch(self):
        tracker = self.nav.tracker
        odometry = pose(.6, 0., .02)
        estimate = SimpleNamespace(T_navigation_camera=pose(.72, 0., 0.))
        tracker.calibrate(estimate, odometry)
        self.assertGreater(tracker.scale, 1.)
        self.assertGreater(tracker.bias, 0.)
        tracker.calibrate(estimate, odometry)
        self.assertEqual(tracker.updates, 1)
        tracker.predict(odometry, 'b')
        self.assertEqual((tracker.scale, tracker.bias, tracker.anchor), (1., 0., None))
        self.assertFalse(tracker.correct(estimate, odometry, 'a'))

    def test_invalid_depth_has_fixed_penalty_and_dimension(self):
        registration = DenseRegistration.__new__(DenseRegistration)
        registration.fast, registration.height, registration.mount = True, .31, np.eye(4)
        rgb = np.full((72, 96, 3), 100, np.uint8)
        depth = np.ones((72, 96), np.float32)
        view = SimpleNamespace(rgb=rgb, depth_m=depth.copy(), alpha=depth.copy())
        registration.renderer = Mock()
        registration.renderer.render.return_value = view
        frame = SimpleNamespace(T_odometry_base=np.eye(4), depth_m=depth, valid=depth.astype(bool))
        residual, _ = registration.objective(rgb, np.eye(3), frame, (24, 18))
        clean = residual(np.zeros(3))
        self.assertEqual(registration.renderer.render.call_args.args[-2:], (48, 36))
        for invalid in (view.alpha, view.depth_m):
            invalid[:] = np.nan
            values = residual(np.zeros(3))
            self.assertTrue(np.isfinite(values).all())
            self.assertGreater(values.mean(), clean.mean())
            self.assertEqual(values.shape, clean.shape)
            invalid[:] = 1.
        frame.valid[:] = False
        residual, _ = registration.objective(rgb, np.eye(3), frame, (24, 18))
        self.assertGreater(residual(np.zeros(3)).mean(), .08)

    def test_separation_wraps_yaw(self):
        points = [np.array([x, 0., yaw]) for x, yaw in [(0., np.pi), (.1, -np.pi), (.4, 0.)]]
        self.assertEqual([v for v, _ in separated(list(enumerate(points)))], [0, 2])

    @patch('go2_gs_image_nav.gsnav.recovery.depth_comparison', return_value=None)
    def test_recovery_interval_and_budget(self, _):
        self.nav.renderer = Mock()
        rec = self.recovery
        frame = SimpleNamespace(timestamp=1., frame_id=1)
        rec.misses = 4
        self.assertTrue(rec.requested(frame))
        rec.request(frame)
        self.assertFalse(rec.requested(frame))
        rec.phase, rec.misses = None, 4
        self.assertFalse(rec.requested(frame))
        frame.timestamp += 6
        self.assertTrue(rec.requested(frame))
        rec.request(frame)
        rec.phase, rec.misses = None, 4
        with self.assertRaisesRegex(ValueError, 'budget'):
            rec.requested(frame)

    @patch('go2_gs_image_nav.gsnav.recovery.depth_comparison', return_value=[.2, .01])
    def test_recover_needs_two_fresh_wins(self, _):
        rec = self.recovery
        nav = self.nav
        nav.database = Mock()
        nav.renderer = Mock()
        nav.database.registration.objective.return_value = (lambda x: np.zeros(5), None)
        nav.plan = Mock()
        rec.phase, rec.wins = 'RECOVER_VERIFY', 0
        rec.source = SimpleNamespace(odometry_epoch='a', T_odometry_base=np.eye(4))
        rec.candidates = [SimpleNamespace(T_navigation_camera=pose(2., 0., 0.))]
        frame = SimpleNamespace(frame_id=1, odometry_epoch='a', rgb=None, K=None)
        rec.step(frame)
        rec.step(frame)
        nav.plan.assert_not_called()
        frame.frame_id += 1
        rec.step(frame)
        nav.plan.assert_called_once()
        self.assertAlmostEqual(nav.tracker.x[0], 2.)
        self.assertIsNone(rec.phase)

    def test_spin_forces_hold(self):
        nav = self.nav
        nav.goal = SimpleNamespace(image_position_xy=np.array([.28, 0.]), navigation_position_xy=np.array([.17, 0.]))
        nav.stopping_radius = .22
        for index in range(7):
            nav.frame = SimpleNamespace(frame_id=index)
            self.assertEqual(nav.review.should_wait(nav), index == 6)
        self.assertEqual(nav.review.events['stalled'], 1)

    def test_shadow_and_braking_window(self):
        shield = ActionShield(Mock(), self.config['robot'], self.config['gsnav']['safety'])
        actions = np.array([[.35, 0.], [0., .5], [0., -.5]])
        shield.feasible = Mock(side_effect=[np.ones(3, bool), np.array([True, False, True])])
        def rollout(state, commands, *args, **kwargs):
            ends = np.zeros((len(commands), 3))
            ends[:, 0] = commands[:, 0]
            return np.ones(len(commands), bool), ends
        shield.rollout = rollout
        chosen, info = shield.select(np.zeros(3), actions, np.array([.6, .3, .1]),
                                     shadow=np.ones(3), window=(np.zeros(2), .22, 2))
        np.testing.assert_equal(chosen, actions[2])
        self.assertTrue(info['intervened'])

    def test_grid_path_respects_obstacle_corners(self):
        grid = SimpleNamespace(free=np.ones((3, 3), bool), config=SimpleNamespace(resolution_m=1.),
                               nearest=np.asarray, cells=np.asarray, world=np.asarray)
        self.assertAlmostEqual(shortest(grid, (0, 0), np.array([2, 2]), .1), 2*np.sqrt(2))
        grid.free[0, 1] = grid.free[1, 0] = False
        self.assertIsNone(shortest(grid, (0, 0), np.array([2, 2]), .1))
