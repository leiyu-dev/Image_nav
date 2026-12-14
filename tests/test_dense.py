import unittest
from types import SimpleNamespace

import numpy as np

from go2_gs_image_nav.gsnav.dense import DenseRegistration, compensate, damped_fit, propose


class DenseTests(unittest.TestCase):
    def test_near_duplicates_do_not_fill_candidate_list(self):
        poses = np.array([[0., 0., np.pi], [.05, 0., -np.pi], [1., 0., 0.]])
        images = np.broadcast_to(np.arange(3, dtype=np.uint8)[:, None, None, None], (3, 18, 24, 3))
        selected = propose(poses, images, images[0], 2)
        np.testing.assert_allclose(selected, poses[[0, 2]])

    def test_compensation_reduces_affine_exposure_error(self):
        values = np.linspace(.15, .75, 72).reshape(4, 6, 3)
        query = values * .9 + .02
        adjusted = compensate(values, query)
        self.assertLess(np.mean(abs(adjusted - query)), .1 * np.mean(abs(values - query)))
        self.assertLessEqual(compensate(np.zeros_like(values), query).max(), .12)

    def test_optimizer_converges_and_flat_residual_does_not_move(self):
        initial = np.array([.12, -.08, .04])
        steps = np.full(3, .03)
        score, state = damped_fit(lambda point: point, initial, 6, steps)
        self.assertLess(score, 1e-4)
        np.testing.assert_allclose(state, np.zeros(3), atol=1e-4)
        _, flat = damped_fit(lambda point: np.ones(9), initial, 3, steps)
        np.testing.assert_allclose(flat, initial)

    def test_no_valid_depth_uses_only_color(self):
        registration = DenseRegistration.__new__(DenseRegistration)
        registration.mount = np.eye(4)
        registration.height = .31
        rgb = np.full((18, 24, 3), 110, np.uint8)
        view = SimpleNamespace(rgb=rgb, depth_m=np.ones(rgb.shape[:2], np.float32))
        registration.renderer = SimpleNamespace(render=lambda *args: view)
        frame = SimpleNamespace(T_odometry_base=np.eye(4), depth_m=view.depth_m,
                                valid=np.zeros_like(view.depth_m, bool))
        residual, _ = registration.objective(rgb, np.eye(3), frame, (24, 18))
        values = residual(np.zeros(3))
        self.assertEqual(len(values), rgb.size)
        np.testing.assert_allclose(values, 0., atol=1e-6)
