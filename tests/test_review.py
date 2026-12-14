import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.model import TemporalActor
from go2_gs_image_nav.gsnav.review import PoseReview, depth_comparison, stop_window
from go2_gs_image_nav.gsnav.train import transfer_loss
from go2_gs_image_nav.navigator import PoseTracker


class PairedTests(unittest.TestCase):
    def test_transfer_is_invariant_to_shared_action_costs(self):
        labels = torch.tensor([[[.1, .7, .2], [.4, .3, .3]]])
        shared = torch.tensor([1., -3., .5])
        scores = labels.log() + shared
        self.assertAlmostEqual(transfer_loss(scores, labels).item(), 0., places=6)
        self.assertGreater(transfer_loss(scores.flip(1), labels).item(), .1)

    def test_same_history_has_same_feasibility_and_checkpoint_roundtrip(self):
        actor = TemporalActor(dim=32, layers=1, feasibility=True).eval()
        inputs = torch.rand(1, 4, 4, 72, 96).expand(2, -1, -1, -1, -1)
        history = actor.encode_history(inputs)
        logits = actor.feasible_logits(history)
        torch.testing.assert_close(logits[0], logits[1])
        goals = torch.rand(2, 3, 72, 96)
        output = actor(inputs, goals)['action_logits']
        self.assertFalse(torch.allclose(output[0], output[1]))
        restored = TemporalActor(**actor.spec).eval()
        restored.load_state_dict(actor.state_dict())
        torch.testing.assert_close(output, restored(inputs, goals)['action_logits'])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tracker = PoseTracker(np.eye(4))
        tracker.predict(np.eye(4), 'run')
        tracker.correct(SimpleNamespace(T_navigation_camera=np.eye(4)), np.eye(4), 'run')
        self.review = PoseReview(load_config(), Mock())
        self.nav = SimpleNamespace(tracker=tracker, guide=Mock())
        self.candidate = SimpleNamespace(T_navigation_camera=pose(.25, 0., 0.))
        self.review.start(tracker, self.frame(0), self.candidate, False)

    def frame(self, index, epoch='run'):
        return SimpleNamespace(frame_id=str(index), timestamp=index*.2, odometry_epoch=epoch,
                               T_odometry_base=np.eye(4))

    @patch('go2_gs_image_nav.gsnav.review.depth_comparison', return_value=[.08, .01])
    def test_switch_requires_different_frames(self, compare):
        self.review.observe(self.nav, self.frame(1))
        self.review.observe(self.nav, self.frame(1))
        self.assertEqual(compare.call_count, 1)
        self.assertEqual(self.nav.tracker.x[0], 0.)
        self.review.observe(self.nav, self.frame(2))
        self.assertEqual(self.nav.tracker.x[0], .25)
        self.nav.guide.reset.assert_called_once()

    @patch('go2_gs_image_nav.gsnav.review.depth_comparison', side_effect=[[.08, .01], None])
    def test_insufficient_evidence_does_not_switch(self, compare):
        self.review.observe(self.nav, self.frame(1))
        self.review.observe(self.nav, self.frame(2))
        self.assertEqual(self.nav.tracker.x[0], 0.)
        self.assertIsNone(self.review.source)

    def test_epoch_change_discards_review(self):
        self.review.observe(self.nav, self.frame(1, 'other'))
        self.assertIsNone(self.review.source)
        self.assertIsNone(self.review.shadow)

    def test_low_common_coverage_is_not_a_vote(self):
        frame = self.frame(1)
        frame.valid = np.ones((10, 10), bool)
        frame.depth_m = np.ones((10, 10))
        frame.T_base_camera = np.eye(4)
        frame.K = np.eye(3)
        renderer = Mock()
        renderer.render.return_value = SimpleNamespace(alpha=np.zeros((10, 10)), depth_m=frame.depth_m)
        self.assertIsNone(depth_comparison(renderer, frame, [np.zeros(3)]))

    def test_stop_window_expires_before_second_frame(self):
        window = stop_window(np.array([.065, 0., 0.]), [.35, 0.], np.zeros(2), .22, .2, .35, .15)
        np.testing.assert_array_equal(window, [True, True, False, False, False])
