"""Paired MuJoCo evaluation with isolated scoring and optional trace capture."""
import argparse
import hashlib
from copy import deepcopy
import heapq
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.goal import load_goal
from go2_gs_image_nav.gsnav.live_sim import Session
from go2_gs_image_nav.gsnav.scene import Scene

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('base', 'base_dense', 'nav_dense', 'A2', 'A3', 'A4', 'final')


def reuse_registration(registration, cache):
    register = registration.register

    def cached(rgb, intrinsics, frame=None):
        digest = hashlib.sha256()
        inputs = [rgb, intrinsics]
        if frame is not None:
            inputs.extend((frame.depth_m, frame.valid, frame.T_odometry_base))
        for array in inputs:
            digest.update(array.tobytes())
        key = digest.digest()
        if key not in cache:
            cache[key] = register(rgb, intrinsics, frame)
        else:
            registration.reused = True
        return deepcopy(cache[key])

    registration.register = cached


def shortest(grid, start, goal, radius):
    """Shortest 8-connected inflated-grid path into the success disk."""
    cell = tuple(grid.cells(grid.nearest(start)))
    best = {cell: 0.}
    queue = [(0., cell)]
    while queue:
        length, current = heapq.heappop(queue)
        if length > best[current]:
            continue
        if np.linalg.norm(grid.world(current) - goal) <= radius:
            return length
        row, col = current
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            point = row + dx, col + dy
            if not (0 <= point[0] < grid.free.shape[0] and 0 <= point[1] < grid.free.shape[1] and grid.free[point]):
                continue
            if dx and dy and not (grid.free[row + dx, col] and grid.free[row, col + dy]):
                continue
            cost = length + math.hypot(dx, dy) * grid.config.resolution_m
            if cost < best.get(point, math.inf):
                best[point] = cost
                heapq.heappush(queue, (cost, point))
    return None


def configure(variant, profile):
    config = load_config(ROOT / 'config/final.json') if variant == 'final' else load_config()
    options = config['gsnav']
    options['dense'] = variant != 'base'
    options['review'] = variant not in ('base', 'base_dense')
    options['review_mode'] = {'A2': 'pose', 'A3': 'fixed'}.get(variant, 'window')
    if variant in ('A2', 'A3', 'A4', 'final'):
        config['local_policy']['checkpoint'] = str(ROOT / 'assets/gsnav/paired_policy.pt')
    limits = {'extended': (8., 12.), 'external': (1.4, 4.)}.get(profile, (5., 8.))
    options['sampling'].update(minimum_route_m=limits[0], maximum_route_m=limits[1])
    if profile in ('slip', 'gain'):
        options['sim2real']['forward_gain'] = .75 if profile == 'slip' else 1.10
    return config


def run(session, task, variant, seed, case, profile, directory, photo):
    nav = session.navigator
    if photo:
        session.select_goal(*load_goal(ROOT / 'assets/examples' / photo / 'goal.png',
                                      fallback_fov=session.config['camera']['horizontal_fov_deg']))
    goal = session.goal_marker
    reference = shortest(nav.map, session.plant.xyyaw[:2], goal, nav.stopping_radius) if goal is not None else None
    samples, switches, ticks, seen = [], [], [], 0
    started = time.perf_counter()
    begin_ms = None
    try:
        session.begin()
        begin_ms = 1000 * (time.perf_counter() - started)
        while session.status in ('running', 'braking'):
            if session.step_index * session.control_period >= 60:
                session.finish('timeout', 'sim_time_limit')
                break
            before = session.plant.xyyaw[:2]
            now = time.perf_counter()
            session.tick()
            ticks.append(1000 * (time.perf_counter() - now))
            review = nav.review
            if review:
                for kind, old, new in review.changes[seen:]:
                    switches.append([session.step_index, kind, float(np.linalg.norm(old[:2] - before)),
                                     float(np.linalg.norm(new[:2] - before))])
                seen = len(review.changes)
            if session.step_index % session.sensor_interval == 0:
                state = nav.tracker.x
                samples.append(dict(step=session.step_index, xy=session.plant.xyyaw[:2].tolist(),
                                    estimate=state[:2].tolist() if state is not None else None,
                                    distance=session.goal_distances, command=session.command.tolist(),
                                    mode=getattr(nav.recovery, 'phase', None) or getattr(review, 'state', 'TRACK'),
                                    errors=getattr(review, 'scores', None),
                                    image_m=float(np.linalg.norm(state[:2] - nav.goal.image_position_xy)) if state is not None else None,
                                    scale=getattr(nav.tracker, 'scale', 1.)))
    except ValueError as error:
        session.finish('failed', str(error))
    elapsed = time.perf_counter() - started
    actual = session.goal_distances[1]
    if goal is not None:
        actual = float(np.linalg.norm(session.plant.xyyaw[:2] - goal))
    reached = session.status == 'reached'
    passed = bool(reached and actual <= nav.stopping_radius) if goal is not None else None
    path = np.asarray(session.trace)[:, :2]
    travel = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    errors = [np.linalg.norm(np.subtract(row['estimate'], row['xy'])) for row in samples if row['estimate']]
    review = nav.review
    result = dict(variant=variant, seed=seed, case=case, task=task['id'], profile=profile, photo=photo,
                  length=task['geodesic_m'] if goal is not None else None,
                  status=session.status, reason=session.reason, success=passed,
                  false_arrival=bool(reached and not passed) if goal is not None else None,
                  actual_m=actual if goal is not None else None,
                  rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None, travel_m=travel,
                  shortest_m=reference, spl=passed * reference/max(travel, reference) if reference else None,
                  contact=bool(session.plant.contact), fallen=bool(session.plant.fallen),
                  visual=session.visual_counts, events=getattr(nav, 'events', {}), changes=switches,
                  sim_s=session.step_index * session.control_period, wall_s=elapsed, begin_ms=begin_ms,
                  scale=float(getattr(nav.tracker, 'scale', 1.)), policy=nav.policy.sha256,
                  reused=getattr(nav.database.registration, 'reused', False))
    if goal is None:
        result['projection_m'] = actual
    trace = dict(result=result, samples=samples, ticks=ticks, review_ms=getattr(review, 'check_ms', []),
                 recover_ms=getattr(review, 'recover_ms', []),
                 goal=goal.tolist() if goal is not None else None)
    file = directory / f'{profile}-{variant}-{seed}-{case}-{photo or "preset"}.json'
    file.write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variants', choices=VARIANTS, nargs='+', default=['final'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[11101, 12101, 13101, 21101, 22101])
    parser.add_argument('--cases', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--profile', choices=['standard', 'extended', 'slip', 'gain', 'external'], default='standard')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    config = configure(args.variants[0], args.profile)
    scene = Scene(config)
    photos = ('doorway', 'humanoid') if args.profile == 'external' else (None,)
    with (args.output / 'results.jsonl').open('x') as log:
        for seed in args.seeds:
            tasks = scene.tasks(seed, max(args.cases)+1)
            for case in args.cases:
                for photo in photos:
                    cache = {}
                    for variant in args.variants:
                        options = configure(variant, args.profile)
                        session = Session(options, case, seed=seed, preset_goal=not photo, scene=scene)
                        if variant not in ('base', 'final') and len(args.variants) > 1:
                            reuse_registration(session.navigator.database.registration, cache)
                        result = run(session, tasks[case], variant, seed, case, args.profile, args.output, photo)
                        print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=log, flush=True)
                        print(seed, case, variant, photo or 'preset', result['status'], result['success'],
                              result.get('projection_m', result['actual_m']), result['events'], flush=True)
                        del session


if __name__ == '__main__':
    main()
