"""Measure camera XY errors at each registration stage, outside the controller."""
import argparse
import json

import cv2
import numpy as np

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.gsnav.dense import DenseRegistration
from go2_gs_image_nav.gsnav.scene import Scene, perturb_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[11101, 12101, 13101])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config = load_config()
    config['gsnav']['sampling'].update(minimum_route_m=5., maximum_route_m=8.)
    scene = Scene(config)
    registration = DenseRegistration(scene)
    for seed in args.seeds:
        for case, task in enumerate(scene.tasks(seed, 10)):
            view = scene.render(task['goal'])
            stages = {}
            try:
                registration.register(perturb_image(view.rgb), scene.K, stages=stages)
                accepted = True
            except ValueError:
                accepted = False
            target = view.T_navigation_camera[:2, 3]
            errors = {name: float(np.linalg.norm(point - target)) for name, point in stages.items()}
            print(json.dumps(dict(seed=seed, case=case, task=task['id'], accepted=accepted, **errors)), flush=True)


if __name__ == '__main__':
    main()
