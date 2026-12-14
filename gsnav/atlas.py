"""External Gaussian render/compare localization for low-feature goal images.

Inspired by inverse-render localization (iComMa), with a derivative-free SE(2)
refinement suited to the existing calibrated single-floor Go2 camera. Sparse
PnP remains the fast geometric estimator; this adapter is outside the actor.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
import cv2
import numpy as np
from scipy.optimize import minimize
from ..configuration import load_config
from ..geometry import inverse, pose, wrap
from .scene import Scene


def descriptor(rgb):
    x=cv2.resize(rgb,(32,24),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    x=(x-x.mean((0,1),keepdims=True))/(.05+x.std((0,1),keepdims=True))
    return x.ravel()


@dataclass
class RenderPose:
    T_navigation_camera: np.ndarray
    inliers: int
    matches: int
    reprojection_median_px: object
    reference_view: int
    elapsed_ms: float
    photometric_mae: float
    method: str='Gaussian_render_compare_SE2'
    position_sigma_m: float=.15
    yaw_sigma_rad: float=.10
    depth_relative_mae: object=None
    alternatives: tuple=()
    score_margin: float=float('inf')


class GaussianAtlas:
    def __init__(self,root,renderer,mount,config):
        with np.load(Path(root)/'gaussian_atlas.npz',allow_pickle=False) as data:
            self.poses=data['poses'];self.rgb=data['rgb'];self.metadata=json.loads(str(data['metadata']))
        manifest=json.loads((Path(root)/'manifest.json').read_text())
        if self.metadata['source_sha256']!=manifest['source_sha256'] or self.metadata['camera']!=config['camera']:
            raise ValueError('Gaussian atlas source / camera differs from prepared scene')
        if self.metadata.get('map_frame',manifest['map_frame'])!=manifest['map_frame']:
            raise ValueError('Gaussian atlas orientation differs from prepared scene')
        self.renderer,self.mount,self.config=renderer,mount,config
        self.features=np.stack([descriptor(rgb) for rgb in self.rgb])

    def localize(self,rgb,K,*,prior=None,candidates=None,depth_m=None,valid=None,refinement_evaluations=None):
        options=self.config['gsnav']['localization'];started=time.perf_counter()
        feature=descriptor(rgb);ranked=np.argsort(np.mean((self.features-feature)**2,axis=1))
        initial=[]
        if prior is not None:
            base=prior@inverse(self.mount)
            initial.append(np.r_[base[:2,3],np.arctan2(base[1,0],base[0,0])])
        else:
            count=options['refinement_candidates'] if candidates is None else candidates
            for index in ranked:
                p=self.poses[index]
                if all(np.linalg.norm(p[:2]-q[:2])>.25 or abs(wrap(p[2]-q[2]))>.25 for q in initial):
                    initial.append(p)
                if len(initial)>=count:break
        subdivisions=int(options.get('orientation_subdivisions',1))
        if prior is None and subdivisions>1:
            # Densify the atlas orientation cell before nonlinear refinement;
            # translation must not compensate for coarse heading quantization.
            interval=2.*np.pi/self.metadata['yaw_views']
            offsets=np.linspace(-interval*.5,interval*.5,subdivisions)
            initial=[p+np.array([0.,0.,offset]) for p in initial for offset in offsets]
        width,height=self.config['camera']['width'],self.config['camera']['height']
        query=cv2.resize(rgb,(96,72),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
        query_depth=None
        if depth_m is not None:
            query_depth=cv2.resize(np.asarray(depth_m,dtype=np.float32),(96,72),interpolation=cv2.INTER_NEAREST)
            query_valid=np.isfinite(query_depth)&(query_depth>.1)&(query_depth<10.)
            if valid is not None:query_valid&=cv2.resize(np.asarray(valid,np.uint8),(96,72),interpolation=cv2.INTER_NEAREST).astype(bool)
        targetK=np.asarray(K,float).copy();targetK[0]*=width/rgb.shape[1];targetK[1]*=height/rgb.shape[0]
        gradient=np.abs(cv2.Sobel(query.mean(-1),cv2.CV_32F,1,0))+np.abs(cv2.Sobel(query.mean(-1),cv2.CV_32F,0,1))
        weight=(1.+4.*gradient)[...,None]
        def errors(q):
            view=self.renderer.render(pose(*q,z=self.config['camera']['body_height_m'])@self.mount,targetK,width,height)
            prediction=cv2.resize(view.rgb,(96,72),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
            mean=prediction.mean((0,1),keepdims=True);target_mean=query.mean((0,1),keepdims=True)
            gain=(((prediction-mean)*(query-target_mean)).mean((0,1),keepdims=True)/
                  ((prediction-mean)**2).mean((0,1),keepdims=True).clip(1e-5)).clip(.7,1.3)
            adjusted=(prediction-mean)*gain+target_mean
            photo=float(np.mean(np.abs(adjusted-query)*weight))
            relative_depth=0.
            if query_depth is not None:
                depth=cv2.resize(view.depth_m,(96,72),interpolation=cv2.INTER_NEAREST)
                alpha=cv2.resize(view.alpha,(96,72),interpolation=cv2.INTER_NEAREST)
                good=query_valid&(alpha>.7)&np.isfinite(depth)&(depth>.1)
                if good.sum()<64:return photo,1.
                residual=np.abs(np.log(depth[good]/query_depth[good]))
                relative_depth=float(np.minimum(residual,.5).mean())
            return photo,relative_depth
        def refine(p, evaluations, rotation_first):
            step=np.array([.1,.1,.05]); origin=np.zeros(3)
            def objective(delta):
                photo,depth=errors(p+delta*step)
                return photo+options.get('depth_alignment_weight',.5)*depth
            initial_error=objective(origin)
            optimizer_options=dict(maxfev=evaluations,xtol=.03,ftol=1e-4)
            if rotation_first:optimizer_options['direc']=np.eye(3)[[2,1,0]]
            optimized=minimize(objective,origin,method='Powell',bounds=[(-4,4),(-4,4),(-5,5)],
                options=optimizer_options)
            return (float(optimized.fun),p+optimized.x*step) if optimized.fun<initial_error else (initial_error,p)
        budget='tracking_evaluations' if prior is not None else 'refinement_evaluations'
        evaluations=options[budget] if refinement_evaluations is None else refinement_evaluations
        rotation_first=options.get('rotation_first',False)
        results=[refine(p,evaluations,rotation_first) for p in initial]
        results.sort(key=lambda value:value[0]);error,q=results[0]
        photo,depth_error=errors(q)
        if (photo>options['maximum_photometric_mae'] and prior is None
                and options.get('refine_global_rejection',False)):
            # Coarse atlas retrieval can leave translation and heading
            # coupled. Refine from the best continuous states in the other
            # coordinate order, then keep the original verification cut-off.
            results.extend(refine(p,evaluations,not rotation_first) for _,p in results[:2])
            results.sort(key=lambda value:value[0]);error,q=results[0]
            photo,depth_error=errors(q)
        if photo>options['maximum_photometric_mae']:
            raise ValueError(f'Gaussian image association rejected: photometric residual {photo:.4f}')
        weights=np.exp(-(np.array([r[0] for r in results])-error)/.005);weights/=weights.sum()
        hypotheses=np.array([r[1] for r in results])
        position_sigma=max(options.get('minimum_position_sigma_m',.05),float(np.sqrt(np.sum(weights*np.sum((hypotheses[:,:2]-q[:2])**2,axis=1)))))
        yaw_sigma=max(.05,float(np.sqrt(np.sum(weights*wrap(hypotheses[:,2]-q[2])**2))))
        return RenderPose(pose(*q,z=self.config['camera']['body_height_m'])@self.mount,
                          0,0,None,-1,(time.perf_counter()-started)*1000.,photo,
                          position_sigma_m=position_sigma,yaw_sigma_rad=yaw_sigma,
                          depth_relative_mae=depth_error if query_depth is not None else None,
                          method='Gaussian_RGBD_render_compare_SE2' if query_depth is not None else 'Gaussian_render_compare_SE2')


class HybridDatabase:
    def __init__(self,sparse,atlas,*,refine_sparse=False,refine_tracking=False,
                 tracking_candidates=None,extended_refinement_candidates=None,refine_goal=False):
        self.sparse,self.atlas=sparse,atlas
        self.refine_sparse,self.refine_tracking=refine_sparse,refine_tracking
        self.tracking_candidates=tracking_candidates
        self.extended_refinement_candidates=extended_refinement_candidates
        self.refine_goal=refine_goal
        self.registration = None

    def localize_goal(self,rgb,K):
        if self.registration is not None:
            try:
                return self.registration.register(rgb, K)
            except ValueError:
                pass
        estimate=self.localize(rgb,K)
        if not self.refine_goal or isinstance(estimate,RenderPose):return estimate
        try:
            return self.atlas.localize(rgb,K,prior=estimate.T_navigation_camera,
                refinement_evaluations=self.atlas.config['gsnav']['localization']['refinement_evaluations'])
        except ValueError:
            return estimate
    def localize_frame(self,frame,*,prior=None):
        if self.registration is not None and prior is None:
            try:
                return self.registration.register(frame.rgb, frame.K, frame)
            except ValueError:
                pass
        if self.atlas.config['gsnav']['localization'].get('rgbd_alignment',False):
            return self.localize(frame.rgb,frame.K,prior=prior,depth_m=frame.depth_m,valid=frame.valid)
        return self.localize(frame.rgb,frame.K,prior=prior)

    def localize(self,rgb,K,*,prior=None,candidates=None,depth_m=None,valid=None):
        if prior is not None and candidates is None:
            candidates=self.tracking_candidates
        try:estimate=self.sparse.localize(rgb,K,prior=prior,candidates=candidates)
        except ValueError:
            # Odometry predicts through low-texture tracking intervals. Reserve
            # global render/compare for startup and user goal association.
            if prior is not None:raise
            try:
                return self.atlas.localize(rgb,K,depth_m=depth_m,valid=valid)
            except ValueError:
                maximum=self.extended_refinement_candidates
                if maximum is None:raise
                return self.atlas.localize(rgb,K,candidates=maximum,depth_m=depth_m,valid=valid)
        if self.refine_sparse and (prior is None or self.refine_tracking):
            try:return self.atlas.localize(rgb,K,prior=estimate.T_navigation_camera)
            except ValueError:pass
        return estimate


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'config/baseline.json')
    p.add_argument('--spacing',type=float,default=.3);p.add_argument('--yaw-views',type=int,default=24)
    args=p.parse_args(argv);config=load_config(args.config)
    if not (Path(config['prepared'])/'manifest.json').exists():
        from ..prepare import main as prepare
        prepare(['--config',str(args.config)])
    scene=Scene(config);file=scene.root/'gaussian_atlas.npz'
    if file.exists():
        atlas=GaussianAtlas(scene.root,scene.renderer,scene.mount,config)
        print(json.dumps(dict(atlas=str(file),views=len(atlas.poses),cached=True)));return
    positions=scene.map.anchors(args.spacing)
    poses=np.array([[*xy,yaw] for xy in positions for yaw in np.linspace(-np.pi,np.pi,args.yaw_views,endpoint=False)])
    images=[];started=time.perf_counter()
    for i,p0 in enumerate(poses):
        images.append(cv2.resize(scene.render(p0).rgb,(96,72),interpolation=cv2.INTER_AREA))
        if (i+1)%250==0:print(json.dumps(dict(rendered=i+1,total=len(poses),wall_s=time.perf_counter()-started)),flush=True)
    metadata=dict(source_sha256=scene.manifest['source_sha256'],map_frame=scene.manifest['map_frame'],
                  camera=config['camera'],spacing=args.spacing,
                  yaw_views=args.yaw_views,sensor_render_size=list(scene.size))
    np.savez_compressed(file,poses=poses.astype(np.float32),rgb=np.array(images,np.uint8),metadata=np.array(json.dumps(metadata)))
    print(json.dumps(dict(atlas=str(file),views=len(poses))),flush=True)


if __name__=='__main__':main()
