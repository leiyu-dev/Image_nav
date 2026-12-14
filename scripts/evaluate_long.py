"""Paired preset-goal MuJoCo evaluation. Only this runner reads ground truth."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.gsnav.live_sim import Session


def evaluate(config, seed, case, variant, output):
    start = time.perf_counter()
    session = Session(config, case, seed=seed, preset_goal=True)
    task = session.scene.tasks(seed, case + 1)[case]
    samples = []
    try:
        session.begin()
        while session.status in ('running', 'braking'):
            if session.step_index * session.control_period >= 60:
                session.finish('timeout', 'sim_time_limit')
                break
            session.tick()
            if session.step_index % session.sensor_interval == 0:
                estimate = session.navigator.tracker.x
                actual = session.plant.xyyaw
                samples.append(dict(step=session.step_index, xy=actual[:2].tolist(),
                                    estimate=estimate[:2].tolist() if estimate is not None else None,
                                    distance=session.goal_distances, command=session.command.tolist()))
    except ValueError as error:
        session.finish('failed', str(error))
    path = np.asarray(session.trace)[:, :2]
    distances = np.linalg.norm(path - session.goal_marker, axis=1)
    errors = [np.linalg.norm(np.subtract(row['estimate'], row['xy'])) for row in samples
              if row['estimate'] is not None]
    final = float(distances[-1])
    reached = session.status == 'reached'
    passed = reached and final <= .22
    result = dict(variant=variant, seed=seed, case=case, task=task['id'], length=task['geodesic_m'],
                  status=session.status, reason=session.reason, success=passed, false_arrival=reached and not passed,
                  closest_m=float(distances.min()), actual_m=final,
                  rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                  travel_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
                  contact=bool(session.plant.contact), fallen=bool(session.plant.fallen),
                  visual=session.visual_counts, events=getattr(session.navigator, 'events', {}),
                  sim_s=session.step_index * session.control_period, wall_s=time.perf_counter() - start,
                  policy=session.navigator.policy.sha256)
    trace = dict(result=result, goal=session.goal_marker.tolist(), samples=samples)
    (output / f'{seed}-{case}.json').write_text(json.dumps(trace, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['base', 'model', 'nav', 'full'], required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[11101, 12101, 13101])
    parser.add_argument('--cases', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--short', action='store_true')
    parser.add_argument('--dense', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config = load_config()
    if not args.short:
        config['gsnav']['sampling'].update(minimum_route_m=5., maximum_route_m=8.)
    if args.variant in ('model', 'full'):
        if args.checkpoint is None:
            parser.error('model/full require --checkpoint')
        config['local_policy']['checkpoint'] = str(args.checkpoint.resolve())
    if args.variant in ('nav', 'full'):
        config['gsnav']['review'] = True
    if args.dense:
        config['gsnav']['dense'] = True
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'results.jsonl').open('x') as log:
        for seed in args.seeds:
            for case in args.cases:
                name = args.variant + ('+dense' if args.dense else '')
                result = evaluate(config, seed, case, name, args.output)
                print(json.dumps(result, ensure_ascii=False), file=log, flush=True)
                print(seed, case, result['status'], round(result['actual_m'], 3), result['success'],
                      round(result['wall_s'], 1), flush=True)


if __name__ == '__main__':
    main()
