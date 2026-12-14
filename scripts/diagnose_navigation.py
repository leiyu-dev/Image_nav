"""Inspect visual corrections on preset long routes without changing the policy."""
import argparse
import json

import cv2
import numpy as np

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.geometry import wrap
from go2_gs_image_nav.gsnav.review import depth_comparison
from go2_gs_image_nav.gsnav.live_sim import Session


def report(event, **values):
    print(json.dumps(dict(event=event, **values), allow_nan=False), flush=True)




class DiagnosticSession(Session):
    probe = None

    def apply_visual(self, frame, estimate):
        tracker = self.navigator.tracker
        visual = tracker.measurement(estimate, frame.T_odometry_base)
        nis = None
        if tracker.x is not None:
            innovation = visual - tracker.x
            innovation[2] = wrap(innovation[2])
            covariance = tracker.P + tracker.measurement_covariance(estimate)
            nis = float(innovation @ np.linalg.solve(covariance, innovation))
        accepted = super().apply_visual(frame, estimate)
        self.probe = (frame, estimate, 2)
        report('correction', step=self.step_index, source=frame.frame_id, latest=self.frame.frame_id,
               accepted=accepted, nis=nis, inliers=estimate.inliers, method=type(estimate).__name__,
               sigma_m=getattr(estimate, 'position_sigma_m', None),
               photo=getattr(estimate, 'photometric_mae', None),
               visual_xy_m=float(np.linalg.norm(visual[:2] - self.plant.xyyaw[:2])),
               visual_yaw_deg=float(np.degrees(wrap(visual[2] - self.plant.xyyaw[2]))),
               tracker_xy_m=float(np.linalg.norm(tracker.x[:2] - self.plant.xyyaw[:2])))
        return accepted

    def capture(self):
        super().capture()
        if self.probe is None:
            return
        source, estimate, remaining = self.probe
        tracker = self.navigator.tracker
        visual = tracker.measurement(estimate, source.T_odometry_base)
        scores = depth_comparison(self.scene.renderer, self.frame, (tracker.x, visual))
        report('probe', source=source.frame_id, frame=self.frame.frame_id, tracker_visual_depth=scores,
               step=self.step_index, tracker_xy_m=float(np.linalg.norm(tracker.x[:2] - self.plant.xyyaw[:2])),
               visual_xy_m=float(np.linalg.norm(visual[:2] - self.plant.xyyaw[:2])))
        self.probe = (source, estimate, remaining - 1) if remaining > 1 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=9101)
    parser.add_argument('--case', type=int, required=True)
    parser.add_argument('--check-atlas', action='store_true', help='also evaluate the extended initial search')
    parser.add_argument('--brake-at', type=float, help='simulation seconds; diagnostic intervention only')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config = load_config()
    config['gsnav']['sampling'].update(minimum_route_m=5., maximum_route_m=8.)
    session = DiagnosticSession(config, args.case, seed=args.seed, preset_goal=True)
    session.begin()
    if args.check_atlas:
        frame = session.frame
        count = config['gsnav']['localization']['extended_refinement_candidates']
        estimate = session.navigator.database.atlas.localize(
            frame.rgb, frame.K, depth_m=frame.depth_m, valid=frame.valid, candidates=count)
        visual = session.navigator.tracker.measurement(estimate, frame.T_odometry_base)
        report('extended', candidates=count, photo=estimate.photometric_mae, sigma_m=estimate.position_sigma_m,
               xy_m=float(np.linalg.norm(visual[:2] - session.plant.xyyaw[:2])),
               yaw_deg=float(np.degrees(wrap(visual[2] - session.plant.xyyaw[2]))))
    period = session.control_period
    closest = (float('inf'), None)
    intervened = False
    while session.status in ('running', 'braking'):
        now = session.step_index * period
        if now >= 60.:
            session.finish('timeout', 'sim_time_limit')
            break
        if session.step_index % session.sensor_interval == 0:
            estimated, actual = session.goal_distances
            closest = min(closest, (actual, now))
            report('sample', sim_s=now, estimated_m=estimated, actual_m=actual)
        if session.status == 'running' and args.brake_at is not None and now >= args.brake_at:
            session.stop()
            session.status = 'braking'
            session.braking_ticks = round(1. / period)
            intervened = True
        session.tick()
    report('end', seed=args.seed, case=args.case, controller=session.status, intervention=intervened,
           sim_s=session.step_index * period, closest_sample_m=closest[0], closest_sample_s=closest[1],
           final_m=session.goal_distances[1], visual=session.visual_counts)


if __name__ == '__main__':
    main()
