from dataclasses import dataclass
import json
import hashlib
import math
from pathlib import Path
from .map import MapFrame
from .geometry import xyzrpy,camera_matrix
DEFAULT_CONFIG=Path(__file__).parent/'config/baseline.json'
NAVIGATION_POLICY=Path(__file__).resolve().parent/'assets/gsnav/policy.pt'


def load_config(path=DEFAULT_CONFIG):
    path=Path(path).resolve();data=json.loads(path.read_text())
    if data.get('preset') == 'final':
        config = load_config(DEFAULT_CONFIG)
        config['gsnav'].update(data['gsnav'])
        config['gsnav']['sampling'].update(data['sampling'])
        config['local_policy']['checkpoint'] = str((path.parent/data['checkpoint']).resolve())
        return config
    data['map']['ply']=str((path.parent/data['map']['ply']).resolve())
    data['prepared']=str((path.parent/data['prepared']).resolve())
    decision=data.get('decision',{'backend':'static'})
    if decision['backend']!='static':raise ValueError('baseline requires static map routing')
    data['decision']=decision
    if 'local_policy' in data:
        local=data['local_policy']
        if local['backend']!='temporal':
            raise ValueError('baseline requires a temporal local policy')
        local['checkpoint']=str(NAVIGATION_POLICY)
        if not (.3 <= local['lookahead_m'] <= 1.4 and .05 <= local['subgoal_refresh_m'] <= .5):
            raise ValueError('invalid visual subgoal distance / refresh distance')
        stopping_radius=local.get('stopping_radius_m',data['robot']['goal_radius_m'])
        if not math.isfinite(stopping_radius) or stopping_radius<=0:
            raise ValueError('positive finite stopping radius required')
    route_prior=data.get('gsnav',{}).get('route_action_prior')
    if route_prior is not None and (set(route_prior)!={'horizon_s','weight'} or
            not all(math.isfinite(value) and value>0 for value in route_prior.values())):
        raise ValueError('route action prior needs finite positive horizon_s and weight')
    rates=data['rates']
    if not all(math.isfinite(rates[k]) and rates[k]>0 for k in ('control_hz','sensor_hz','visual_hz')):
        raise ValueError('finite positive control/sensor/localization rates required')
    if not rates['visual_hz']<=rates['sensor_hz']<=rates['control_hz']:
        raise ValueError('require visual rate <= RGB-D rate <= control rate')
    ratio=rates['control_hz']/rates['sensor_hz']
    if abs(ratio-round(ratio))>1e-8:raise ValueError('use an integer control/sensor rate ratio for aligned simulation')
    robot=data['robot']
    if not (.35<=robot['minimum_speed']<=robot['maximum_speed']<=.5
            and .5<=robot['minimum_turn']<=robot['maximum_turn']<=1.):
        raise ValueError('robot speeds differ from the supported Go2 actuator range')
    return data


def load_prepared(path):
    root=Path(path);manifest=json.loads((root/'manifest.json').read_text())
    if manifest['format']!='go2-gs-image-navigation-v1':raise ValueError('unknown prepared-map format')
    return root,manifest,MapFrame(**manifest['map_frame'])


def verify_prepared(config,manifest):
    supplied=config['map'];frame=manifest['map_frame']
    if supplied['source_up']!=frame['source_up'] or supplied['scale_m']!=frame['scale_m']:
        raise ValueError('map axis/metric scale changed; rebuild the prepared map')
    if supplied['floor_source']!='auto' and abs(float(supplied['floor_source'])-frame['floor_source'])>1e-6:
        raise ValueError('map floor changed; rebuild the prepared map')
    if manifest['configuration']['camera']!=config['camera']:
        raise ValueError('camera configuration differs from the prepared map')
    if manifest['configuration'].get('navigation_map',{})!=config.get('navigation_map',{}):
        raise ValueError('traversability settings differ from the prepared map')
    digest=hashlib.sha256()
    with Path(supplied['ply']).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    if digest.hexdigest()!=manifest['source_sha256']:
        raise ValueError('PLY content changed; rebuild before using its old visual/navigation cache')


def rig(config):
    camera=config['camera']
    return xyzrpy(camera['base_camera_xyzrpy'])


def intrinsics(config):
    camera=config['camera']
    if 'K' in camera:
        import numpy as np
        K=np.asarray(camera['K'],float).reshape(3,3)
        if not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1]):
            raise ValueError('invalid calibrated camera intrinsics')
        return K
    return camera_matrix(camera['width'],camera['height'],camera['horizontal_fov_deg'])
