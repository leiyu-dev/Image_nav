"""RGB-D and odometry disturbances based on Go2 recordings."""
import cv2
import numpy as np

from ..geometry import inverse, pose, wrap


class FieldSensors:
    def __init__(self, K, profile, seed):
        self.K = np.array(K, dtype=float)
        # The deployed D435i stream reports a one-pixel crop offset.
        self.K[:2, 2] += 1.
        self.profile = profile
        self.seed = seed

    def reset(self, body_xyyaw):
        self.previous = np.asarray(body_xyyaw).copy()
        self.odometry = np.eye(4)
        self.exposure = 1.
        self.rng = np.random.default_rng(self.seed)

    def observe(self, view, base, body_xyyaw, interval):
        delta = inverse(pose(*self.previous, z=0.)) @ pose(*body_xyyaw, z=0.)
        dx, dy = delta[:2, 3]
        yaw = float(wrap(body_xyyaw[2]-self.previous[2]))
        distance = np.hypot(dx, dy)
        # Model the measured long-run visual/odometry disagreement. The
        # recordings have no independent ground-truth pose.
        noise = self.rng.normal(0., [self.profile["odometry_noise_xy_m"]]*2
                                + [self.profile["odometry_noise_yaw_rad"]])
        self.odometry = self.odometry @ pose(self.profile.get('forward_gain', .86)*dx+noise[0], dy+noise[1],
                                            yaw+np.deg2rad(1.)*distance+noise[2], z=0.)
        self.previous = np.asarray(body_xyyaw).copy()
        odometry = self.odometry @ inverse(pose(*body_xyyaw, z=0.)) @ base

        rgb = view.rgb.astype(np.float32)/255.
        self.exposure += .12*(np.clip(.46/max(rgb.mean(), .1), .75, 1.35)-self.exposure)
        rgb = rgb*self.exposure*np.array([1.02, 1., .94], dtype=np.float32)
        rgb += self.rng.normal(0., self.profile["rgb_noise"], rgb.shape)
        rgb = np.uint8(np.clip(rgb, 0., 1.)*255)
        blur_px = min(15, max(1, round(self.K[0, 0]*abs(yaw)/interval/30.)))
        if blur_px > 1:
            rgb = cv2.blur(rgb, (blur_px, 1))
        ok, encoded = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if ok:
            rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

        depth = view.depth_m.astype(np.float32)
        valid = (view.alpha > .7) & np.isfinite(depth) & (depth > .20) & (depth < 8.)
        # Aligned stereo depth often drops out near discontinuities and glare.
        edges = np.abs(cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)) > .36
        edges = cv2.dilate(np.uint8(edges), np.ones((1, 3), np.uint8)).astype(bool)
        patches = cv2.resize(self.rng.random((24, 32)).astype(np.float32),
                             (depth.shape[1], depth.shape[0]))
        reflections = rgb.max(axis=-1) > 235
        valid &= ~(edges & (patches < .48)) & ~(reflections & (patches < .30))
        valid &= self.rng.random(depth.shape) >= self.profile["depth_dropout"]
        depth = np.where(valid, depth, 0.)
        depth += self.rng.normal(0., self.profile["depth_noise_m"]*(1.+.10*depth**2)).astype(np.float32)
        depth = np.where(valid, np.rint(1000.*depth)*.001, 0.).astype(np.float32)
        return rgb, depth, valid, odometry
