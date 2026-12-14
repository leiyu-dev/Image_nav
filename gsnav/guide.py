"""External-map visual guidance for data collection and simulation."""
import math
import numpy as np
from ..geometry import pose
from ..visual_route import ExternalRoutePlanner


def along(route, distance):
    target = np.asarray(route[0]).copy()
    for end in route[1:]:
        delta = end-target; length = np.linalg.norm(delta)
        if length >= distance: return target+delta*distance/max(length, 1e-9)
        distance -= length; target = end.copy()
    return target


def rank_actions(pose_xyyaw, target, velocities, probabilities, *, horizon_s, weight, adaptive=False):
    """Reweight visual action proposals using progress to the external subgoal."""
    v, w = np.asarray(velocities).T
    remaining = np.linalg.norm(target - pose_xyyaw[:2])
    if adaptive and remaining < .55:
        horizon_s = np.clip(remaining / max(v.max(), .01), .25, horizon_s)
    turn = w*horizon_s
    midpoint = pose_xyyaw[2]+.5*turn
    travel = v*horizon_s*np.sinc(turn/(2.*np.pi))
    end = pose_xyyaw[:2]+travel[:,None]*np.c_[np.cos(midpoint),np.sin(midpoint)]
    delta = target-end
    error = np.arctan2(delta[:,1],delta[:,0])-pose_xyyaw[2]-turn
    # Penalize pointing away from the route so a turn in place can make
    # progress before a forward step is feasible.
    distance = np.linalg.norm(delta,axis=1)
    heading = (1.-np.cos(error))*np.minimum(distance/horizon_s,1.)
    cost = distance+.45*heading
    visual = np.log(.95*np.asarray(probabilities)+.05/len(probabilities))
    score = visual-weight*(cost-cost.min())
    probability = np.exp(score-score.max())
    return probability/probability.sum()


class VisualGuide:
    def __init__(self, navigation, config):
        self.map = navigation; self.planner = ExternalRoutePlanner(navigation)
        self.config = config; self.target = self.origin = None; self.heading = None
        self.serial = 0

    def reset(self): self.target = self.origin = None; self.serial = 0

    def update(self, current_xy, final_xy):
        p = np.asarray(current_xy)
        options = self.config['local_policy']
        if (self.target is not None and np.linalg.norm(p-self.origin) < options['subgoal_refresh_m']
                and np.linalg.norm(p-self.target) > options['subgoal_radius_m']): return False
        route = self.planner.path(p, final_xy)
        target = along(route, options['lookahead_m'])
        start = route[0]
        if self.config['gsnav'].get('closed_loop'):
            # A long chord can cut across the inside of a bend. Prefer the
            # clearance-aware path's shorter chords when that risk is high.
            choices = [target, along(route, .65), along(route, .45)]
            costs = []
            for candidate in choices:
                centers = np.linspace(start, candidate, 15)[4:]
                clearance = self.map.clearance[tuple(self.map.cells(centers).T)]
                costs.append(5. * max(0., .55 - clearance.min()) - np.linalg.norm(candidate-start))
            target = choices[np.argmin(costs)]
        if not (self.map.line_clear(start, target) or self.planner.footprint_line_clear(start, target)):
            candidates = [q for q in route if np.linalg.norm(q-start) <= options['lookahead_m']]
            visible = [q for q in candidates if self.map.line_clear(start, q)]
            if visible: target = visible[-1].copy()
        self.target = target; self.origin = p.copy()
        # Render along the local route direction. No scene coordinates, view
        # lookup tables or learned absolute-pose round-trip scoring are used.
        delta = target-p
        self.heading = math.atan2(delta[1], delta[0])
        self.serial += 1
        return True


def relative_path(route, current, horizon=5, spacing=.14):
    xy = np.stack([along(route, spacing*(i+1)) for i in range(horizon)])
    c, s = math.cos(current[2]), math.sin(current[2])
    return ((xy-current[:2])@np.array([[c, -s], [s, c]])).astype(np.float32)
