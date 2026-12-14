"""Goal-image localization, visual/odometry reference, and static route planning."""
from dataclasses import dataclass
import math
import numpy as np
from .geometry import inverse,pose,wrap
from .localization import VisualDatabase
from .navigation_map import NavigationMap
from .control import RouteFollower


@dataclass(frozen=True)
class ImageGoal:
    # Position of the photograph's camera projected to the navigable floor.
    image_position_xy:np.ndarray
    navigation_position_xy:np.ndarray
    localization:object


class PoseTracker:
    """SE(2) EKF: onboard odometry predicts, verified image poses correct."""
    def __init__(self,T_base_camera,adaptive=False):
        self.T_base_camera=np.asarray(T_base_camera)
        self.adaptive = adaptive
        self.reset()
        self.epoch=None

    def reset(self):
        self.x=self.P=self.last_odometry=None
        self.anchor = None
        self.scale, self.bias = 1., 0.
        self.updates = 0
        self.last_nis = None

    def calibrate(self, estimate, odometry):
        if not self.adaptive:
            return
        visual = estimate.T_navigation_camera @ inverse(self.T_base_camera)
        current = visual, odometry
        if self.anchor is None:
            self.anchor = current
            return
        previous, reference = self.anchor
        movement = inverse(reference) @ odometry
        distance = movement[0, 3]
        rotation = math.atan2(movement[1, 0], movement[0, 0])
        if abs(rotation) > .45 or abs(movement[1, 3]) > .25:
            self.anchor = current
            return
        if distance < .5:
            return
        self.anchor = current
        observed = inverse(previous) @ visual
        ratio = observed[0, 3] / distance
        drift = wrap(rotation - math.atan2(observed[1, 0], observed[0, 0])) / distance
        if not (.65 <= ratio <= 1.55 and abs(drift) < .16):
            return
        rate = max(.18, .75 / (1 + self.updates * .5))
        self.scale = float(np.clip(self.scale + rate*np.clip(ratio-self.scale, -.24, .24), .8, 1.3))
        self.bias = float(np.clip(self.bias + rate*np.clip(drift-self.bias, -.03, .03), -.05, .05))
        self.updates += 1

    def increment(self, start, end):
        delta = inverse(start) @ end
        if self.adaptive:
            delta[:3,:3] = pose(0., 0., -self.bias * np.linalg.norm(delta[:2,3]), z=0.)[:3,:3] @ delta[:3,:3]
            delta[0,3] *= self.scale
        return delta

    def predict(self,T_odometry_base,epoch):
        odom=np.asarray(T_odometry_base,float)
        if self.epoch!=epoch:
            self.reset();self.epoch=epoch
        if self.x is None:
            self.last_odometry=odom.copy();return None
        delta=self.increment(self.last_odometry, odom)
        dx,dy=delta[:2,3];yaw=self.x[2];c,s=math.cos(yaw),math.sin(yaw)
        self.x[:2]+=[c*dx-s*dy,s*dx+c*dy]
        self.x[2]=float(wrap(yaw+math.atan2(delta[1,0],delta[0,0])))
        F=np.eye(3);F[0,2]=-s*dx-c*dy;F[1,2]=c*dx-s*dy
        distance=math.hypot(dx,dy);angle=abs(math.atan2(delta[1,0],delta[0,0]))
        Q=np.diag([.03**2*distance+.001**2]*2+[.04**2*angle+.001**2])
        self.P=F@self.P@F.T+Q;self.last_odometry=odom.copy()
        return self.x.copy()

    def measurement(self,estimate,T_odometry_base):
        base=estimate.T_navigation_camera@inverse(self.T_base_camera)
        # Image matching may finish after newer odometry has arrived. Bring
        # its measured map pose forward; NEVER rewind the live odometry state.
        base=base@self.increment(T_odometry_base, self.last_odometry)
        return np.r_[base[:2,3],math.atan2(base[1,0],base[0,0])]

    @staticmethod
    def measurement_covariance(estimate):
        position_sigma=float(getattr(estimate,'position_sigma_m',.05))
        yaw_sigma=float(getattr(estimate,'yaw_sigma_rad',.04))
        return np.diag([position_sigma**2,position_sigma**2,yaw_sigma**2])

    def correct(self,estimate,T_odometry_base,epoch):
        if self.epoch is not None and epoch!=self.epoch:return False
        if self.last_odometry is None:self.predict(T_odometry_base,epoch)
        measurement=self.measurement(estimate,T_odometry_base)
        R=self.measurement_covariance(estimate)
        if self.x is None:
            self.calibrate(estimate, T_odometry_base)
            self.x=measurement;self.P=R.copy();return True
        error=measurement-self.x;error[2]=float(wrap(error[2]))
        S=self.P+R
        # Standard 99% chi-square innovation test (3 degrees of freedom).
        self.last_nis = float(error@np.linalg.solve(S,error))
        if self.last_nis>11.345:return False
        if self.last_nis < 6. and getattr(estimate, 'inliers', 0) >= 20:
            self.calibrate(estimate, T_odometry_base)
        gain=np.linalg.solve(S.T,self.P.T).T
        self.x+=gain@error;self.x[2]=float(wrap(self.x[2]))
        I=np.eye(3)-gain;self.P=I@self.P@I.T+gain@R@gain.T
        return True

    def matrix(self,z=.31):
        if self.x is None:raise ValueError('robot has not visually localized in the Gaussian map')
        return pose(*self.x,z=z)


class ImageGoalNavigator:
    def __init__(self,prepared,T_base_camera,robot,decision=None):
        self.database=VisualDatabase(str(prepared)+'/views')
        self.map=NavigationMap.load(str(prepared)+'/navigation.npz')
        self.tracker=PoseTracker(T_base_camera)
        self.robot=robot
        self.decision=decision or {'backend':'static'}
        self.goal=self.follower=self.route=None

    def set_image_goal(self,rgb,K):
        localize=getattr(self.database,'localize_goal',self.database.localize)
        estimate=localize(rgb,K)
        location=estimate.T_navigation_camera[:2,3].copy()
        projected=self.map.nearest(location,tolerance=.5)
        self.goal=ImageGoal(location,projected,estimate)
        self.follower=self.route=None
        return self.goal

    def observe_odometry(self,frame):
        previous=self.tracker.epoch
        result=self.tracker.predict(frame.T_odometry_base,frame.odometry_epoch)
        if previous!=frame.odometry_epoch:self.follower=self.route=None
        return result

    def observe_image(self,frame):
        prior=None if self.tracker.x is None else self.tracker.matrix()@self.tracker.T_base_camera
        estimate=self.database.localize(frame.rgb,frame.K,prior=prior)
        return self.apply_image_pose(frame,estimate)

    def apply_image_pose(self,frame,estimate):
        accepted=self.tracker.correct(estimate,frame.T_odometry_base,frame.odometry_epoch)
        if accepted and self.goal is not None and self.route is None:self.plan()
        return estimate,accepted

    def plan(self):
        if self.goal is None:raise ValueError('select an image goal first')
        if self.tracker.x is None:raise ValueError('initial image localization required')
        self.route=self.map.path(self.tracker.x[:2],self.goal.navigation_position_xy)
        self.follower=RouteFollower(self.route,maximum_speed=self.robot['maximum_speed'],
            maximum_turn=self.robot['maximum_turn'],goal_radius_m=self.robot['goal_radius_m'])
        return self.route

    def reference(self):
        if self.follower is None or self.tracker.x is None:return np.zeros(2)
        return self.follower.reference(self.tracker.x)
