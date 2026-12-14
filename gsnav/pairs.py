"""Offline paired subgoals for visual intervention and evaluation."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .model import HEIGHT, WIDTH


def goal_cost(expert, state, target):
    step = expert.options['step_s']
    endpoints = np.broadcast_to(state, (len(expert.actions), 3)).copy()
    for _ in range(round(expert.options['horizon_s'] / step)):
        endpoints[:, 0] += np.cos(endpoints[:, 2]) * expert.actions[:, 0] * step
        endpoints[:, 1] += np.sin(endpoints[:, 2]) * expert.actions[:, 0] * step
        endpoints[:, 2] += expert.actions[:, 1] * step
    delta = target - endpoints[:, :2]
    angle = np.arctan2(delta[:, 1], delta[:, 0]) - endpoints[:, 2]
    weights = expert.options['costs']
    return (weights['distance'] * (delta ** 2).sum(axis=1) +
            weights['heading'] * np.arctan2(np.sin(angle), np.cos(angle)) ** 2)


def targets(scene, expert, state, target, *, training=False):
    offset = target - state[:2]
    radius = np.linalg.norm(offset)
    if not .45 <= radius <= .95:
        return None
    heading = np.arctan2(offset[1], offset[0])
    angles = heading + np.deg2rad([-15., 15.])
    positions = state[:2] + radius * np.column_stack((np.cos(angles), np.sin(angles)))
    if not all(scene.map.line_clear(state[:2], position) for position in positions):
        return None
    rollout = expert.rollout(state)
    feasible = rollout[1] == 0
    if not feasible.any():
        return None
    labels = [expert.score(position, *rollout, True, True)[2] for position in positions]
    views = []
    for headings in (angles, angles[::-1]) if training else (angles, [heading, heading], angles[::-1]):
        for position, yaw in zip(positions, headings):
            view = scene.render([*position, yaw])
            views.append(cv2.resize(view.rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))
    if training:
        return np.stack(views), np.stack(labels), feasible
    delta = goal_cost(expert, state, positions[1]) - goal_cost(expert, state, positions[0])
    temperature = expert.options.get('distribution_temperature', .08)
    recovered = labels[0] * np.exp(-(delta - delta.min()) / temperature)
    recovered /= recovered.sum()
    return views, np.stack(labels), float(np.abs(recovered - labels[1]).sum() / 2)


def main():
    from ..configuration import load_config
    from .expert import MPCExpert
    from .scene import Scene

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('assets/gsnav/training/train'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.data / 'manifest.json').read_text())
    if manifest['split'] != 'train':
        raise ValueError('counterfactual generation requires training split')
    config = load_config()
    scene = Scene(config)
    expert = MPCExpert(scene.map, config['robot'], config['gsnav']['expert'])
    offset = 0
    samples = []
    for episode in manifest['episodes']:
        with np.load(args.data / episode['file'], allow_pickle=False) as data:
            for index in np.flatnonzero(data['teacher_valid']):
                state = data['debug_poses_not_actor_input'][index].astype(float)
                target = data['debug_subgoals_not_actor_input'][index].astype(float)
                result = targets(scene, expert, state, target, training=True)
                if result is not None:
                    samples.append((offset + index, *result))
            offset += len(data['rgb']) + 1
    if not samples:
        raise ValueError('no valid pairs')
    ids, goals, labels, feasible = zip(*samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, ids=ids, goals=goals, labels=labels, feasible=feasible,
                            shards=[entry['sha256'] for entry in manifest['episodes']])
    print('Training pairs:', len(ids), 'feasible fraction:', np.mean(feasible))


if __name__ == '__main__':
    main()
