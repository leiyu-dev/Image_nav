"""ViNT-inspired temporal goal-conditioned actor, without absolute-pose heads.

Inputs: RGB-D history and goal RGB. Outputs: motion mode, angular velocity,
relative route waypoints, goal distance. Map/pose labels never enter forward().
This is an original compact implementation, not official ViNT weights/code.
"""
from collections import deque
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

FORMAT = 'go2-gsnav-temporal-v2'
WIDTH, HEIGHT = 96, 72


class ImageEncoder(nn.Module):
    def __init__(self, channels, dim):
        super().__init__()
        layers = []
        for a, b in zip((channels, 24, 48, 96), (24, 48, 96, 128)):
            layers += [nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.SiLU()]
        self.layers = nn.Sequential(*layers)
        self.output = nn.Sequential(nn.Flatten(), nn.Linear(128*5*6, dim), nn.LayerNorm(dim))

    def forward(self, x): return self.output(self.layers(x))


class TemporalActor(nn.Module):
    def __init__(self, context=4, horizon=5, dim=128, layers=2, codebook=None, feasibility=False):
        super().__init__()
        if codebook is None:
            from .actions import codebook as make_codebook
            codebook=make_codebook(dict(minimum_turn=.5,maximum_turn=1.)).tolist()
        self.spec = dict(context=context, horizon=horizon, dim=dim, layers=layers,codebook=codebook)
        self.register_buffer('action_codebook',torch.tensor(codebook,dtype=torch.float32))
        self.observation = ImageEncoder(4, dim)
        self.goal_pair = ImageEncoder(7, dim)
        self.position = nn.Parameter(torch.randn(1, context+2, dim)*.02)
        self.query = nn.Parameter(torch.randn(1, 1, dim)*.02)
        layer = nn.TransformerEncoderLayer(dim, 4, dim*2, dropout=.05,
                                            activation='gelu', batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.actions = nn.Linear(dim, len(codebook))
        self.path = nn.Linear(dim, horizon*2)
        self.distance = nn.Linear(dim, 1)
        if feasibility:
            self.spec['feasibility'] = True
            self.clearance = nn.Sequential(nn.Linear(2*dim, dim), nn.SiLU(), nn.Linear(dim, len(codebook)))

    def feasible_logits(self, obs):
        return self.clearance(torch.cat((obs[:, -1], obs.mean(dim=1)), dim=-1))

    def encode_history(self,rgbd_history):
        b,t,c,h,w=rgbd_history.shape
        return self.observation(rgbd_history.reshape(b*t,c,h,w)).reshape(b,t,-1)

    def condition(self,obs,current,goal_rgb):
        b=len(obs)
        goal=self.goal_pair(torch.cat((current,goal_rgb),1))[:,None]
        tokens=torch.cat((self.query.expand(b,-1,-1),obs,goal),1)+self.position
        latent=self.temporal(tokens)[:,0]
        logits=self.actions(latent)
        if self.spec.get('feasibility'):
            logits = logits + F.logsigmoid(self.feasible_logits(obs))
        rotate=(self.action_codebook[:,0]==0)&(self.action_codebook[:,1]!=0)
        drive=self.action_codebook[:,0]>0
        stop=(self.action_codebook==0).all(-1)
        stop_logits=torch.logsumexp(logits[:,stop],-1) if stop.any() else torch.full_like(logits[:,0],-1e4)
        mode_logits=torch.stack((stop_logits,torch.logsumexp(logits[:,rotate],-1),
                                  torch.logsumexp(logits[:,drive],-1)),-1)
        return dict(action_logits=logits,mode_logits=mode_logits,
            yaw=logits.softmax(-1)@self.action_codebook[:,1],
            waypoints=self.path(latent).reshape(b,self.spec['horizon'],2),
            distance=F.softplus(self.distance(latent)).squeeze(-1))

    def forward(self, rgbd_history, goal_rgb):
        if rgbd_history.ndim != 5 or rgbd_history.shape[1:3] != (self.spec['context'], 4):
            raise ValueError('expected B x context x 4 x H x W RGB-D history')
        return self.condition(self.encode_history(rgbd_history),rgbd_history[:,-1],goal_rgb)


def pack_rgbd(rgb, depth_m, valid=None):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('RGB must be HxWx3 uint8')
    if depth_m.shape != rgb.shape[:2]: raise ValueError('aligned RGB-D required')
    rgb = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    depth = np.nan_to_num(depth_m, nan=0., posinf=0., neginf=0.)
    if valid is not None: depth = np.where(valid, depth, 0.)
    depth = cv2.resize(depth, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
    return rgb, np.round(np.clip(depth, 0, 10)*1000).astype(np.uint16)


class TemporalPolicy:
    input_names = ['RGBD_history', 'subgoal_RGB']
    def __init__(self, checkpoint, *, robot, camera, device='cuda', inference=None):
        self.path = Path(checkpoint); self.device = torch.device(device); self.robot = robot
        self.inference=dict(inference or {})
        self.selection=self.inference.get('selection','argmax')
        self.temperature=float(self.inference.get('temperature',1.))
        self.seed=int(self.inference.get('seed',0))
        if self.selection not in ('argmax','categorical') or not np.isfinite(self.temperature) or self.temperature<=0:
            raise ValueError('invalid action distribution decoder')
        self.rng=np.random.default_rng(self.seed)
        state = torch.load(self.path, map_location='cpu', weights_only=False)
        if state.get('format') != FORMAT: raise ValueError('not a GSNav temporal policy')
        # Camera/embodiment contracts are checked; map hashes are provenance,
        # not deployment restrictions. Cross-scene success still needs testing.
        if state['camera'] != camera or state['robot'] != robot:
            raise ValueError('training camera / embodiment differs from runtime')
        self.model = TemporalActor(**state['model_spec']).to(device)
        self.model.load_state_dict(state['model']); self.model.eval()
        # Warm kernels before a real session is armed; the first CUDA call can
        # otherwise exceed the unchanged v14 motion watchdog interval.
        with torch.inference_mode():
            self.model(torch.zeros(1,state['model_spec']['context'],4,HEIGHT,WIDTH,device=self.device),
                       torch.zeros(1,3,HEIGHT,WIDTH,device=self.device))
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        self.history = deque(maxlen=state['model_spec']['context'])
        self.calls = 0; self.training_step = state['step']
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def reset(self,seed=None):
        self.history.clear()
        self.rng=np.random.default_rng(self.seed if seed is None else seed)

    @torch.inference_mode()
    def predict(self, current_rgb, current_depth_m, goal_rgb):
        rgb, depth = pack_rgbd(current_rgb, current_depth_m)
        x = np.concatenate((rgb.astype(np.float32)/255., depth[..., None].astype(np.float32)/10000.), -1)
        self.history.append(torch.from_numpy(x).permute(2, 0, 1))
        while len(self.history) < self.history.maxlen: self.history.appendleft(self.history[0])
        history = torch.stack(list(self.history))[None].to(self.device)
        goal = cv2.resize(goal_rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        goal = torch.from_numpy(goal.copy()).permute(2, 0, 1)[None].to(self.device).float()/255.
        result = self.model(history, goal)
        from .selection import choose
        probabilities=(result['action_logits'][0]/self.temperature).softmax(-1).cpu().numpy()
        quantile=float(self.rng.random()) if self.selection=='categorical' else None
        token=choose(probabilities,quantile)
        normalized=self.model.action_codebook[token].cpu().numpy()
        velocity=normalized*np.array([self.robot['maximum_speed'],self.robot['maximum_turn']])
        mode=2 if normalized[0]>0 else 1 if normalized[1]!=0 else 0
        self.calls += 1
        return dict(velocity=velocity, mode=mode,
                    action_probabilities=probabilities,sampling_quantile=quantile,
                    candidate_velocities=self.model.action_codebook.cpu().numpy()*[self.robot['maximum_speed'],self.robot['maximum_turn']],
                    mode_probabilities=result['mode_logits'][0].softmax(-1).cpu().numpy(),
                    waypoints=result['waypoints'][0].cpu().numpy(), distance=float(result['distance'][0]))
