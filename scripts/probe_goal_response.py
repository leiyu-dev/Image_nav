"""Measure goal sensitivity of the frozen visual actor on paired local targets."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.gsnav.expert import MPCExpert
from go2_gs_image_nav.gsnav.model import TemporalPolicy
from go2_gs_image_nav.gsnav.pairs import targets
from go2_gs_image_nav.gsnav.scene import Scene




def summarize(prediction, teacher, yaw_rates):
    changes = prediction[:, 1] - prediction[:, 0]
    tv = np.abs(changes).sum(axis=-1) / 2
    result = dict(pairs=len(tv), mean_tv=float(tv.mean()),
                  top1_changes=int(np.sum(prediction[:, 0].argmax(-1) != prediction[:, 1].argmax(-1))))
    if teacher is not None:
        expected = (teacher[:, 1] - teacher[:, 0]) @ yaw_rates
        measured = changes @ yaw_rates
        strong = np.abs(expected) >= .25
        if strong.any():
            result.update(strong_pairs=int(strong.sum()),
                          correct_sign=int(np.sum((measured * expected > 0) & strong)),
                          mean_abs_delta_wz=float(np.abs(measured[strong]).mean()),
                          mean_delta_error=float(np.abs(measured[strong] - expected[strong]).mean()))
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    config = load_config()
    scene = Scene(config)
    expert = MPCExpert(scene.map, config['robot'], config['gsnav']['expert'])
    policy = TemporalPolicy(args.checkpoint or config['local_policy']['checkpoint'], robot=config['robot'], camera=config['camera'])
    root = Path(__file__).resolve().parents[1] / 'assets/gsnav/training/validation'
    manifest = json.loads((root / 'manifest.json').read_text())
    outputs, labels, errors = [], [], []
    for episode in manifest['episodes']:
        with np.load(root / episode['file'], allow_pickle=False) as data:
            history = np.concatenate((data['rgb'].astype(np.float32) / 255.,
                                      data['depth_mm'][..., None].astype(np.float32) / 10000.), axis=-1)
            states = data['debug_poses_not_actor_input'].astype(float)
            subgoals = data['debug_subgoals_not_actor_input'].astype(float)
            for index in np.flatnonzero(data['teacher_valid']):
                pair = targets(scene, expert, states[index], subgoals[index])
                if pair is None:
                    continue
                views, teacher, error = pair
                errors.append(error)
                goal = data['goal_index'][index]
                images = np.stack([data['goal_rgb'][goal], data['goal_alt_rgb'][goal], *views])
                indices = np.maximum(index - np.arange(policy.history.maxlen)[::-1], 0)
                frames = torch.as_tensor(history[indices], device=policy.device).permute(0, 3, 1, 2)
                goals = torch.as_tensor(images, device=policy.device).permute(0, 3, 1, 2).float() / 255.
                logits = policy.model(frames[None].expand(len(images), -1, -1, -1, -1), goals)['action_logits']
                outputs.append(logits.softmax(-1).cpu().numpy())
                labels.append(teacher)
    if not outputs:
        raise ValueError('no valid pairs found')
    predictions, teacher = np.stack(outputs), np.stack(labels)
    yaw_rates = expert.actions[:, 1]
    np.testing.assert_allclose(policy.model.action_codebook.cpu().numpy()[:, 1] *
                               config['robot']['maximum_turn'], yaw_rates)
    print(json.dumps(dict(step=policy.training_step, sha256=policy.sha256,
                          max_transfer_tv=max(errors),
                          view=summarize(predictions[:, :2], None, yaw_rates),
                          directed=summarize(predictions[:, 2:4], teacher, yaw_rates),
                          fixed=summarize(predictions[:, 4:6], teacher, yaw_rates),
                          crossed=summarize(predictions[:, 6:8], teacher, yaw_rates),
                          position_only=summarize(predictions[:, [2, 7, 6, 3]].reshape(-1, 2, len(yaw_rates)),
                                                  np.repeat(teacher, 2, axis=0), yaw_rates),
                          heading_only=summarize(predictions[:, [2, 6, 7, 3]].reshape(-1, 2, len(yaw_rates)),
                                                 None, yaw_rates),
                          expert=summarize(teacher, teacher, yaw_rates)), indent=2))


if __name__ == '__main__':
    main()
