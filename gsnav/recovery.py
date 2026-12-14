"""Bounded visual disambiguation and global reacquisition, without simulator pose input."""
from dataclasses import replace
import time

import numpy as np

from .review import depth_comparison


class Relocalizer:
    def __init__(self, navigator):
        self.nav = navigator
        self.review = navigator.review
        self.options = navigator.config['gsnav']['recovery']
        self.phase = None
        self.last_attempt = -np.inf
        self.misses = 0
        self.frame_id = None
        self.command = np.zeros(2)

    def initial(self, frame, estimate):
        options = [estimate]
        for score, matrix in getattr(estimate, 'alternatives', ()):
            if (np.linalg.norm(matrix[:2, 3] - estimate.T_navigation_camera[:2, 3]) > .35 and
                    (score - estimate.photometric_mae < .008 or estimate.position_sigma_m > .4
                     or estimate.photometric_mae > .02)):
                options.append(replace(estimate, T_navigation_camera=matrix, photometric_mae=score))
        if len(options) < 2 and getattr(estimate, 'photometric_mae', 0.) < .02:
            return False
        self.source, self.candidates = frame, options
        self.phase = 'INIT_VERIFY'
        self.frame_id = frame.frame_id
        self.review.events['init_verify'] += 1
        return True

    def requested(self, frame):
        lost = self.misses >= self.options['misses'] or self.review.poor >= 2
        if self.phase or self.nav.tracker.x is None or not lost:
            return False
        if self.review.events['attempts'] >= self.options['budget']:
            scores = depth_comparison(self.nav.renderer, frame, (self.nav.tracker.x,))
            if scores and scores[0] <= .12:
                self.misses = self.review.poor = 0
                self.review.events['depth_kept'] += 1
                return False
            raise ValueError('lost_tracking: recovery budget exhausted')
        return frame.timestamp - self.last_attempt >= self.options['interval_s']

    def request(self, frame):
        self.last_attempt = frame.timestamp
        self.review.events['attempts'] += 1
        self.review.poor = self.misses = 0
        self.review.source = self.review.shadow = None
        self.review.holding = 0
        self.phase = 'RECOVER_HOLD'
        self.frame_id = frame.frame_id
        self.command = np.zeros(2)

    def states(self, frame):
        if self.source.odometry_epoch != frame.odometry_epoch:
            raise ValueError('stale verification')
        return [self.nav.tracker.measurement(item, self.source.T_odometry_base) for item in self.candidates]

    def select_turn(self, states):
        shield = self.nav.shield
        possible = [state for state in states if shield.pose_clear(state, shield.body_footprint)]
        if not possible:
            raise ValueError('ambiguous_start: no physical candidate')
        turns = np.array([[0., .75], [0., -.75]])
        if self.review.events['init_turns']:
            turns = np.array([[0., self.direction]])
        for periods in (3, 2, 1):
            mask = np.ones(len(turns), bool)
            for state in possible[:2]:
                mask &= shield.feasible(state, turns, self.review.velocity, footprint=shield.body_footprint,
                                        applied_command=self.nav.applied, hold_s=periods*self.review.period)
            if mask.any():
                break
        else:
            raise ValueError('ambiguous_start: no common turn')
        self.phase = 'INIT_TURN'
        self.turn_steps = periods
        self.review.events['init_turns'] += 1
        self.direction = turns[np.flatnonzero(mask)[0], 1]
        return turns[np.flatnonzero(mask)[0]]

    def verify_start(self, frame):
        states = self.states(frame)
        residual, _ = self.nav.database.registration.objective(frame.rgb, frame.K, frame, (96, 72), full=True)
        scores = [float(np.abs(residual(state)).mean()) for state in states]
        self.review.scores = scores[:2] if len(scores) >= 2 else None
        order = np.argsort(scores)
        best = order[0]
        if scores[best] < .016 and (len(scores) == 1 or scores[best] < .75 * scores[order[1]]):
            estimate = replace(self.candidates[best], position_sigma_m=.05, yaw_sigma_rad=.04)
            self.nav.apply_image_pose(self.source, estimate)
            self.phase = None
            return np.zeros(2)
        if self.phase == 'INIT_VERIFY':
            return self.select_turn([states[index] for index in order])
        try:
            estimate = self.nav.database.registration.register(frame.rgb, frame.K, frame, proposals_only=True)
        except ValueError:
            estimate = None
        if estimate is None or estimate.photometric_mae > .019 or estimate.score_margin < .001:
            if self.review.events['init_turns'] >= 3:
                raise ValueError('ambiguous_start')
            if estimate and estimate.alternatives and min(scores) > .08:
                self.source = frame
                self.candidates = [estimate] + [replace(estimate, T_navigation_camera=matrix)
                                                for _, matrix in estimate.alternatives]
                return self.select_turn(self.states(frame) + [states[index] for index in order])
            return self.select_turn([states[index] for index in order])
        self.nav.apply_image_pose(frame, estimate)
        self.phase = None
        return np.zeros(2)

    def recover(self, frame):
        registration = self.nav.database.registration
        if self.phase == 'RECOVER_HOLD':
            if abs(self.review.speed) > .05:
                return
            start = time.perf_counter()
            try:
                estimate = registration.register(frame.rgb, frame.K, frame)
            except ValueError:
                self.phase = None
                self.review.events['recover_failed'] += 1
                return
            finally:
                self.review.recover_ms.append((time.perf_counter() - start) * 1000)
            self.candidates, self.source = [estimate], frame
            self.phase = 'RECOVER_VERIFY'
            self.wins = 0
            return
        candidate = self.states(frame)[0]
        tracker = self.nav.tracker
        self.review.shadow = candidate
        scores = depth_comparison(self.nav.renderer, frame, (tracker.x, candidate))
        residual, _ = registration.objective(frame.rgb, frame.K, frame, (96, 72), full=True)
        self.review.scores = scores
        if scores and scores[1] < min(.08, .75 * scores[0]) and np.abs(residual(candidate)).mean() < .045:
            self.wins += 1
            if self.wins < 2:
                return
            self.review.changes.append(('recover', tracker.x.copy(), candidate.copy()))
            tracker.x = candidate
            tracker.P = tracker.measurement_covariance(self.candidates[0])
            tracker.anchor = None
            self.nav.plan()
            self.review.events['recover'] += 1
        else:
            self.review.events['recover_kept'] += 1
        self.phase = self.review.shadow = None

    def step(self, frame):
        if frame.frame_id == self.frame_id:
            return self.command.copy()
        self.frame_id = frame.frame_id
        if self.phase == 'INIT_TURN':
            self.turn_steps -= 1
            if self.turn_steps:
                return self.command.copy()
            self.phase = 'INIT_SETTLE'
            self.settling = 0
            self.command = np.zeros(2)
        elif self.phase.startswith('INIT'):
            if self.phase == 'INIT_SETTLE' and abs(self.review.velocity[-1]) > .1:
                self.settling += 1
                if self.settling >= 5:
                    raise ValueError('ambiguous_start: rotation did not settle')
                return self.command.copy()
            self.command = self.verify_start(frame)
        else:
            self.recover(frame)
        return self.command.copy()
