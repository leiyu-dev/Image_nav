"""Resolve odometry/vision conflicts using held-out RGB-D frames."""
from collections import Counter
import time
import numpy as np

from ..geometry import inverse, pose, wrap


def depth_comparison(renderer, frame, hypotheses):
    odometry = frame.T_odometry_base
    yaw = np.arctan2(odometry[1, 0], odometry[0, 0])
    tilt = inverse(pose(*odometry[:2, 3], yaw, z=0.)) @ odometry
    valid = frame.valid.copy()
    predictions = []
    for state in hypotheses:
        camera = pose(*state, z=0.) @ tilt @ frame.T_base_camera
        view = renderer.render(camera, frame.K, *frame.depth_m.shape[::-1])
        valid &= (view.alpha > .7) & np.isfinite(view.depth_m) & (view.depth_m > .2) & (view.depth_m < 8.)
        predictions.append(view.depth_m)
    if valid.mean() < .1:
        return None
    return [float(np.minimum(np.abs(np.log(depth[valid] / frame.depth_m[valid])), .5).mean())
            for depth in predictions]


def stop_window(state, velocity, goal, radius, period, speed, tau):
    forward, turn = velocity
    times = period * np.arange(5)
    heading = state[2] + turn * times / 2
    travel = forward * times * np.sinc(turn * times / (2 * np.pi))
    xy = state[:2] + travel[:, None] * np.column_stack((np.cos(heading), np.sin(heading)))
    xy += tau * speed * np.array([np.cos(state[2]), np.sin(state[2])])
    return np.linalg.norm(xy - goal, axis=1) <= radius


def refine_stop(renderer, frame, initial):
    state = initial.copy()
    for step in (.08, .04, .02):
        offsets = np.eye(3) * np.array([step, step, .45 * step])
        candidates = state + np.vstack((np.zeros(3), offsets, -offsets))
        scores = depth_comparison(renderer, frame, candidates)
        if scores is None:
            return None
        state = candidates[np.argmin(scores)]
    if min(scores) > .07:
        return None
    state[2] = wrap(state[2])
    return state


class PoseReview:
    def __init__(self, config, renderer):
        self.renderer = renderer
        self.period = 1. / config['rates']['sensor_hz']
        self.tau = config['gsnav']['safety']['response_tau_s'][0]
        self.events = Counter()
        self.source = None
        self.shadow = None
        self.previous = None
        self.speed = 0.
        self.holding = 0
        self.last_frame = None
        self.last_check = None
        self.cooldown = 0
        self.mode = config['gsnav'].get('review_mode', 'window')
        self.scores = None
        self.changes = []
        self.check_ms = []
        self.recover_ms = []
        self.poor = 0
        self.velocity = np.zeros(3)
        self.state = 'TRACK'
        self.stall = 0
        self.best = np.inf
        self.closed_loop = config['gsnav'].get('closed_loop', False)

    def start(self, tracker, frame, estimate, accepted):
        if tracker.epoch != frame.odometry_epoch:
            return
        self.source = None
        self.shadow = tracker.measurement(estimate, frame.T_odometry_base)
        offset = np.linalg.norm(self.shadow[:2] - tracker.x[:2])
        angle = abs(wrap(self.shadow[2] - tracker.x[2]))
        if offset > 1. or angle > .5:
            self.poor += 1
            self.shadow = None
            return
        if offset < .035 and angle < .04:
            self.shadow = None
            return
        self.events['reviews'] += 1
        self.source = (frame, estimate, accepted)
        self.wins = 0
        self.votes = 0

    def observe(self, navigator, frame):
        if self.last_frame == frame.frame_id:
            return
        self.last_frame = frame.frame_id
        if self.previous is not None:
            motion = inverse(self.previous) @ frame.T_odometry_base
            self.speed = np.clip(motion[0, 3] / self.period, -.35, .35)
            self.velocity = np.r_[self.speed * navigator.tracker.scale, motion[1, 3]/self.period,
                                  np.arctan2(motion[1, 0], motion[0, 0])/self.period]
        self.previous = frame.T_odometry_base
        if self.source is None:
            return
        source, estimate, accepted = self.source
        tracker = navigator.tracker
        if frame.odometry_epoch != source.odometry_epoch or frame.timestamp - source.timestamp > .95:
            self.source = self.shadow = None
            return
        if frame.timestamp <= source.timestamp:
            return
        self.shadow = tracker.measurement(estimate, source.T_odometry_base)
        begin = time.perf_counter()
        scores = self.scores = depth_comparison(self.renderer, frame, (tracker.x, self.shadow))
        self.check_ms.append((time.perf_counter() - begin) * 1000)
        self.votes += 1
        if scores is not None:
            main, alternative = scores
            self.poor = self.poor + 1 if min(scores) > .12 else 0
            if alternative < min(.08, .85 * main, main - .003):
                self.wins += 1
        if self.votes < 2:
            return
        if self.wins == 2:
            kind = 'switch_accepted' if accepted else 'switch_rejected'
            self.changes.append((kind, tracker.x.copy(), self.shadow.copy()))
            tracker.calibrate(estimate, source.T_odometry_base)
            tracker.x = self.shadow.copy()
            tracker.P = tracker.measurement_covariance(estimate) + np.diag([.0004, .0004, .0004])
            navigator.guide.reset()
            self.events[kind] += 1
        self.source = self.shadow = None

    def hold(self, navigator):
        self.holding = 1
        self.state = 'HOLD'
        self.events['holds'] += 1
        navigator.last_command = np.zeros(2)
        return True

    def should_wait(self, navigator):
        frame = navigator.frame
        if self.last_check == frame.frame_id:
            return self.holding > 0
        self.last_check = frame.frame_id
        self.state = 'REVIEW' if self.source is not None else 'TRACK'
        goal = navigator.goal.image_position_xy
        position = navigator.tracker.x
        distance = np.linalg.norm(position[:2] - goal)
        radius = navigator.stopping_radius
        if self.mode == 'pose':
            navigator.follower.completed = np.linalg.norm(position[:2] - navigator.goal.navigation_position_xy) <= radius
            return navigator.follower.completed
        if self.mode == 'fixed' and self.source is not None and not self.holding:
            return False
        if self.holding:
            self.state = 'HOLD'
            self.holding += 1
            if self.source is not None and self.holding < 5:
                return True
            if abs(self.speed) < .05:
                self.state = 'REFINE'
                if self.closed_loop:
                    refined = navigator.database.registration.refine_frame(frame, position)
                else:
                    refined = refine_stop(self.renderer, frame, position)
                if refined is not None:
                    navigator.tracker.x = refined
                    self.events['refined'] += 1
                    distance = np.linalg.norm(refined[:2] - goal)
                if distance <= radius - .01 and (not self.closed_loop or refined is not None):
                    navigator.follower.completed = True
                    return True
            if self.holding < 4:
                return True
            self.holding = 0
            self.events['resumes'] += 1
            navigator.guide.reset()
            self.cooldown = 3
            return False
        if self.cooldown:
            self.cooldown -= 1
            return False
        urgent = False
        if self.source is not None and not self.closed_loop:
            for state in (position, self.shadow):
                window = stop_window(state, navigator.last_command, goal, radius,
                                     self.period, self.speed, self.tau)
                if window[0] and not window[2 - self.votes]:
                    urgent = True
        projected = np.linalg.norm(position[:2] - navigator.goal.navigation_position_xy)
        if self.closed_loop:
            if projected > radius or distance < self.best - .015:
                self.best, self.stall = distance, 0
            else:
                self.stall += 1
            if self.stall >= 6:
                self.stall = 0
                self.events['stalled'] += 1
                return self.hold(navigator)
        if urgent or distance <= .75 * radius or (projected <= radius and distance <= radius + .04):
            return self.hold(navigator)
        return False
