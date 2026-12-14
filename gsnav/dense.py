"""Map-only thumbnails and multi-start registration of calibrated RGB(-D) images."""
from pathlib import Path
import hashlib
import json
import tempfile
import time

import cv2
import numpy as np

from ..geometry import inverse, pose, wrap


def thumbnail(rgb):
    return cv2.resize(rgb, (24, 18), interpolation=cv2.INTER_AREA)


def reference_cache(scene):
    key = json.dumps([scene.manifest['source_sha256'], scene.manifest['map_frame'],
                      scene.config['camera'], scene.config['navigation_map']], sort_keys=True)
    path = Path(__file__).resolve().parents[1] / 'runs' / 'atlas'
    path.mkdir(parents=True, exist_ok=True)
    target = path / ('dense-v1-' + hashlib.sha256(key.encode()).hexdigest()[:16] + '.npz')
    if not target.exists():
        points = scene.map.anchors(.15)
        angles = np.arange(48) * (2 * np.pi / 48) - np.pi
        poses = np.column_stack((np.repeat(points, len(angles), axis=0), np.tile(angles, len(points))))
        images = np.empty((len(poses), 18, 24, 3), dtype=np.uint8)
        for index, state in enumerate(poses):
            images[index] = thumbnail(scene.render(state).rgb)
            if index % 10000 == 0:
                print(f'Building visual index {index}/{len(poses)}', flush=True)
        with tempfile.NamedTemporaryFile(dir=path, delete=False) as stream:
            np.savez(stream, poses=poses, images=images)
        Path(stream.name).replace(target)
    with np.load(target, allow_pickle=False) as data:
        return data['poses'], data['images']


def propose(poses, images, rgb, count):
    query = thumbnail(rgb).astype(np.float32)
    scores = np.empty(len(images))
    for begin in range(0, len(images), 2048):
        block = images[begin:begin + 2048]
        residual = block - query
        bias = residual.mean((1, 2), keepdims=True)
        scores[begin:begin + len(block)] = (np.abs(residual - bias).mean((1, 2, 3))
                                             + .32 * np.abs(bias).mean((1, 2, 3)))
    selected = []
    for index in np.argsort(scores):
        state = poses[index]
        if all(np.linalg.norm(state[:2]-other[:2]) > .22 or abs(wrap(state[2]-other[2])) > .18
               for other in selected):
            selected.append(state)
            if len(selected) >= count:
                break
    return selected


def compensate(prediction, query):
    mean = prediction.mean((0, 1), keepdims=True)
    center = prediction - mean
    delta = query.mean((0, 1), keepdims=True) - mean
    gain = ((center * (query - prediction)).mean((0, 1), keepdims=True) /
            ((center * center).mean((0, 1), keepdims=True) + .0005))
    return prediction + np.clip(gain, -.25, .25) * center + np.clip(delta, -.12, .12)


def damped_fit(residual, state, iterations, steps):
    state = state.copy()
    error = residual(state)
    damping = .03
    for _ in range(iterations):
        columns = [(residual(state + change) - residual(state - change)) / 2
                   for change in np.diag(steps)]
        jacobian = np.stack(columns, axis=1)
        weights = 1. / np.maximum(.02, np.abs(error))
        weighted = jacobian.T * weights
        normal = weighted @ jacobian
        gradient = weighted @ error
        improved = False
        for _ in range(3):
            system = normal + damping * np.diag(normal.diagonal() + 1e-6)
            delta = -np.linalg.solve(system, gradient)
            candidate = state + steps * np.clip(delta, -4., 4.)
            updated = residual(candidate)
            if np.mean(abs(updated)) < np.mean(abs(error)):
                state, error = candidate, updated
                damping = max(damping / 3., .001)
                improved = True
                break
            damping *= 5.
        if not improved or np.linalg.norm(delta) < .05:
            break
    state[2] = wrap(state[2])
    return float(np.mean(abs(error))), state


def separated(results, count=3):
    selected = []
    for score, state in sorted(results, key=lambda item: item[0]):
        if not np.isfinite(score):
            continue
        if all(np.linalg.norm(state[:2] - other[:2]) > .20 or
               abs(wrap(state[2] - other[2])) > .20 for _, other in selected):
            selected.append((score, state))
            if len(selected) == count:
                break
    return selected


class DenseRegistration:
    def __init__(self, scene, *, config=None):
        self.poses, self.images = reference_cache(scene)
        self.renderer = scene.renderer
        self.mount = scene.mount
        self.height = scene.config['camera']['body_height_m']
        self.fast = (config or scene.config)['gsnav'].get('multiscale', False)

    def objective(self, rgb, intrinsics, frame, size, *, full=False):
        query = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
        base = pose(0., 0., 0., z=self.height)
        if frame is not None:
            odom = frame.T_odometry_base
            base = inverse(pose(*odom[:2, 3], np.arctan2(odom[1, 0], odom[0, 0]), z=0.)) @ odom
            depth = cv2.resize(frame.depth_m, size, interpolation=cv2.INTER_NEAREST)
            valid = cv2.resize(frame.valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
            valid &= (depth > .2) & (depth < 8.)
        mount = base @ self.mount
        fast = getattr(self, 'fast', False)
        width, height = rgb.shape[:2][::-1]
        render_size = ((48, 36) if size == (24, 18) else size) if fast and not full else (width, height)
        camera_matrix = np.asarray(intrinsics, dtype=float).copy()
        camera_matrix[0] *= render_size[0] / width
        camera_matrix[1] *= render_size[1] / height

        def residual(state):
            camera = pose(*state, z=0.) @ mount
            view = self.renderer.render(camera, camera_matrix, *render_size)
            prediction = cv2.resize(view.rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
            color = (compensate(prediction, query) - query).ravel()
            if frame is None:
                return color
            expected = cv2.resize(view.depth_m, size, interpolation=cv2.INTER_NEAREST)[valid]
            if fast:
                alpha = cv2.resize(view.alpha, size, interpolation=cv2.INTER_NEAREST)[valid]
                good = (alpha > .7) & np.isfinite(expected) & (expected > .2) & (expected < 8.)
                relative = np.zeros(len(expected), np.float32)
                if good.sum() < .1 * valid.size:
                    return np.concatenate((color, np.full(valid.size, .35, np.float32)))
                relative[good] = np.clip(np.log(expected[good] / depth[valid][good]), -.35, .35)
                depth_error = np.zeros(size[::-1], np.float32)
                depth_error[valid] = relative * np.sqrt(color.size / good.sum())
                return np.concatenate((color, depth_error.ravel()))
            relative = np.log(np.maximum(expected, .1) / depth[valid])
            return np.concatenate((color, np.clip(relative, -.35, .35)))

        return residual, mount

    def register(self, rgb, intrinsics, frame=None, *, stages=None, proposals_only=False):
        from .atlas import RenderPose
        started = time.perf_counter()
        candidates = propose(self.poses, self.images, rgb, 24 if self.fast and frame is not None else 12)
        coarse, _ = self.objective(rgb, intrinsics, frame, (24, 18))
        fine, mount = self.objective(rgb, intrinsics, frame, (96, 72))
        if len(candidates) > 12:
            ordered = sorted(range(len(candidates)), key=lambda index: np.mean(abs(coarse(candidates[index]))))
            candidates = [candidates[index] for index in list(dict.fromkeys(ordered[:9] + list(range(12))))[:12]]
        results = [damped_fit(coarse, state, 5, np.array([.022, .022, .012])) for state in candidates]
        results.sort(key=lambda item: item[0])
        seeds = separated(results) if self.fast else results[:3]
        refined = [damped_fit(fine, state, 8, np.array([.006, .006, .003])) for _, state in seeds]
        if self.fast and refined and min(item[0] for item in refined) > .009:
            full, _ = self.objective(rgb, intrinsics, frame, (96, 72), full=True)
            refined = [damped_fit(full, state, 5, np.array([.008, .008, .004])) for _, state in refined]
        if not refined:
            raise ValueError('no finite registration candidate')
        score, best = min(refined, key=lambda item: item[0])
        if stages is not None:
            for name, state in [('retrieved', candidates[0]), ('coarse', results[0][1]), ('fine', best)]:
                stages[name] = (pose(*state, z=0.) @ mount)[:2, 3]
        limit = .08 if self.fast and frame is not None else .04
        if not np.isfinite(score) or (not proposals_only and score > limit):
            raise ValueError(f'dense registration rejected: residual {score:.4f}')
        camera = pose(*best, z=0.) @ mount
        result = RenderPose(camera, 0, 0, None, -1, (time.perf_counter()-started)*1000., score,
                            method='dense_multiscale', position_sigma_m=.05, yaw_sigma_rad=.04)
        if self.fast:
            alternatives = separated(refined)[1:]
            result.alternatives = tuple((cost, pose(*state, z=0.) @ mount) for cost, state in alternatives)
            if alternatives:
                result.score_margin = alternatives[0][0] - score
                weights = np.exp((score - np.array([cost for cost, _ in alternatives])) / .003)
                weights /= 1. + weights.sum()
                offsets = np.stack([state - best for _, state in alternatives])
                result.position_sigma_m = float(np.sqrt(.05**2 + weights @ (offsets[:, :2]**2).sum(1)))
                result.yaw_sigma_rad = float(np.sqrt(.04**2 + weights @ wrap(offsets[:, 2])**2))
        return result

    def refine_frame(self, frame, initial):
        residual, _ = self.objective(frame.rgb, frame.K, frame, (96, 72))
        score, state = damped_fit(residual, initial, 5, np.array([.012, .012, .006]))
        if score < .055 and np.linalg.norm(state[:2] - initial[:2]) < .3:
            return state
        return None



def main():
    from ..configuration import load_config
    from .scene import Scene
    scene = Scene(load_config())
    poses, images = reference_cache(scene)
    print(len(poses), 'views,', images.nbytes, 'image bytes')


if __name__ == '__main__':
    main()
