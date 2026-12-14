"""Resumable temporal imitation training with Gaussian multiview consistency."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch
import torch.nn.functional as F
from ..configuration import load_config
from .collect import DATA_FORMAT
from .model import TemporalActor, FORMAT


class Replay:
    def __init__(self, directories, device, context, *, expected_split):
        manifests = [json.loads((Path(p)/'manifest.json').read_text()) for p in directories]
        if any(m['format'] != DATA_FORMAT or m['split'] != expected_split for m in manifests):
            raise ValueError('incorrect dataset format or train/validation split')
        self.fingerprint = hashlib.sha256(json.dumps(manifests, sort_keys=True).encode()).hexdigest()
        self.manifests = manifests; self.camera = manifests[0]['camera']; self.robot = manifests[0]['robot']
        if any(m['camera'] != self.camera or m['robot'] != self.robot for m in manifests):
            raise ValueError('multi-scene replay requires the same camera / embodiment')
        colors=[]; depths=[]; goals=[]; alts=[]; histories=[]; goal_indices=[]; modes=[]
        yaws=[]; paths=[]; distances=[]; confidence=[]; priorities=[]; distributions=[]; teacher_valid=[]; self.task_ids=set()
        from .actions import codebook
        self.codebook=np.asarray(manifests[0].get('action_codebook',codebook(self.robot)),np.float32)
        if any('action_codebook' in m and not np.array_equal(np.asarray(m['action_codebook'],np.float32),self.codebook) for m in manifests):
            raise ValueError('episode action codebooks differ')
        offset=0; goal_offset=0
        for directory, manifest in zip(directories, manifests):
            for entry in manifest['episodes']:
                self.task_ids.add(entry['task']['id'])
                if 'sha256' in entry and hashlib.sha256((Path(directory)/entry['file']).read_bytes()).hexdigest()!=entry['sha256']:
                    raise ValueError('episode shard checksum differs from collection manifest')
                with np.load(Path(directory)/entry['file'], allow_pickle=False) as d:
                    n=len(d['rgb'])
                    colors.append(np.concatenate((d['rgb'],d['terminal_rgb'][None])))
                    depths.append(np.concatenate((d['depth_mm'],d['terminal_depth_mm'][None])))
                    goals.append(d['goal_rgb']); alts.append(d['goal_alt_rgb'])
                    history=np.maximum(np.arange(n)[:,None]-np.arange(context-1,-1,-1)[None],0)+offset
                    if not manifest.get('temporal_observations',True):
                        history=np.broadcast_to(np.arange(n)[:,None]+offset,(n,context)).copy()
                    histories.append(np.vstack((history,np.full((1,context),offset+n))))
                    goal_indices.append(np.r_[d['goal_index'],len(d['goal_rgb'])-1]+goal_offset)
                    modes.append(np.r_[d['mode'],0]); yaws.append(np.r_[d['yaw'],0.])
                    paths.append(np.concatenate((d['waypoints'],np.zeros_like(d['waypoints'][:1]))))
                    distances.append(np.r_[d['distance'],0.]); confidence.append(np.r_[d['confidence'],1.])
                    priorities.append(np.r_[d['priority'] if 'priority' in d else np.ones(n),1.])
                    if 'action_distribution' in d:
                        distributions.append(np.vstack((d['action_distribution'],np.zeros((1,len(self.codebook))))))
                        teacher_valid.append(np.r_[d['teacher_valid'],False])
                    else:
                        target=np.c_[d['mode']==2,d['yaw']]
                        ids=((target[:,None]-self.codebook[None])**2).sum(-1).argmin(-1)
                        distributions.append(np.vstack((np.eye(len(self.codebook))[ids],np.zeros((1,len(self.codebook))))))
                        teacher_valid.append(np.r_[d['mode']!=0,False])
                    offset+=n+1; goal_offset+=len(d['goal_rgb'])
        def tensor(values,dtype=None):return torch.as_tensor(np.concatenate(values),dtype=dtype,device=device)
        self.rgb=tensor(colors).permute(0,3,1,2);self.depth=tensor(depths,torch.int16)
        self.goals=tensor(goals).permute(0,3,1,2);self.alts=tensor(alts).permute(0,3,1,2)
        self.history=tensor(histories,torch.long);self.goal_index=tensor(goal_indices,torch.long)
        self.mode=tensor(modes,torch.long);self.yaw=tensor(yaws,torch.float32)
        self.path=tensor(paths,torch.float32);self.distance=tensor(distances,torch.float32)
        self.confidence=tensor(confidence,torch.float32)
        self.distribution=tensor(distributions,torch.float32)
        # Balance motion modes, including terminal examples. This is sampling
        # during training, not an inference-time motion rule.
        count=torch.bincount(self.mode,minlength=3).float().clamp_min(1)
        priors=torch.tensor([0.,.35,.65],device=self.mode.device)
        self.sample_weight=priors[self.mode]/count[self.mode]*tensor(priorities,torch.float32)*tensor(teacher_valid,torch.float32)
        if float(self.sample_weight.sum())<=0:raise ValueError('no feasible expert labels in replay')

    def batch(self,size,*,augment=False,generator=None):
        ids=torch.multinomial(self.sample_weight,size,replacement=True,generator=generator)
        rgb=self.rgb[self.history[ids]].float()/255.
        depth=self.depth[self.history[ids]].float().unsqueeze(2)/10000.
        goal=self.goals[self.goal_index[ids]].float()/255.
        alt=self.alts[self.goal_index[ids]].float()/255.
        if augment:
            stationary=torch.rand(size,device=rgb.device)<.3
            rgb[stationary]=rgb[stationary,-1:];depth[stationary]=depth[stationary,-1:]
            # Keep exposure perturbations coherent across temporal history.
            gain=torch.rand(size,1,3,1,1,device=rgb.device)*.16+.92
            bias=(torch.rand(size,1,1,1,1,device=rgb.device)-.5)*.04
            rgb=(rgb*gain+bias+torch.randn_like(rgb)*.004).clamp(0,1)
            goal=(goal*gain[:,0]+bias[:,0]).clamp(0,1)
            alt=(alt*gain[:,0]+bias[:,0]).clamp(0,1)
            depth=(depth+torch.randn_like(depth)*.001).clamp(0,1)
            depth*=torch.rand_like(depth)>.02
        return dict(history=torch.cat((rgb,depth),2),goal=goal,alt=alt,mode=self.mode[ids],
                    yaw=self.yaw[ids],path=self.path[ids],distance=self.distance[ids],confidence=self.confidence[ids],
                    action_distribution=self.distribution[ids])


def transfer_loss(scores, labels):
    change = scores - scores.flip(1)
    anchored = labels.flip(1).clamp_min(1e-12).log() + change
    return F.kl_div(anchored.log_softmax(-1), labels, reduction='batchmean') / 2


class PairedReplay:
    def __init__(self, path, data):
        self.data = data
        with np.load(path, allow_pickle=False) as pairs:
            shards = [entry['sha256'] for manifest in data.manifests for entry in manifest['episodes']]
            if pairs['shards'].tolist() != shards:
                raise ValueError('paired targets must match the training shards in order')
            self.ids, self.goals, self.labels, self.feasible = [
                torch.as_tensor(pairs[key], device=data.rgb.device)
                for key in ('ids', 'goals', 'labels', 'feasible')]

    def objective(self, model, size, response):
        device = self.ids.device
        rows = torch.randint(len(self.ids), (size,), device=device)
        frames = self.data.history[self.ids[rows]]
        rgb = self.data.rgb[frames].float() / 255.
        depth = self.data.depth[frames].float().unsqueeze(2) / 10000.
        history = torch.cat((rgb, depth), 2)
        features = model.encode_history(history)
        loss = features.new_zeros(())
        if model.spec.get('feasibility'):
            feasible = self.feasible[rows].float()
            penalty = F.binary_cross_entropy_with_logits(model.feasible_logits(features), feasible,
                                                         weight=1. + 4. * (1. - feasible))
            loss = loss + .4 * penalty
        if response:
            choices = 2 * torch.randint(2, (size, 2), device=device) + torch.arange(2, device=device)
            goals = self.goals[rows[:, None], choices].flatten(0, 1).permute(0, 3, 1, 2).float() / 255.
            out = model.condition(features.repeat_interleave(2, dim=0),
                                  history[:, -1].repeat_interleave(2, dim=0), goals)
            scores = out['action_logits'].float().reshape(size, 2, -1)
            labels = self.labels[rows]
            imitation = -(labels * scores.log_softmax(-1)).sum(-1).mean()
            loss = loss + .5 * imitation + .5 * transfer_loss(scores, labels)
        return loss


def objective(model,batch,weights,*,multiview=True):
    features=model.encode_history(batch['history'])
    out=model.condition(features,batch['history'][:,-1],batch['goal'])
    confidence=.25+.75*batch['confidence']
    actual=torch.stack(((batch['mode']==2).float(),batch['yaw']),-1)
    token=(actual[:,None]-model.action_codebook[None]).square().sum(-1).argmin(-1)
    target=batch['action_distribution']
    rotate=(model.action_codebook[:,0]==0)&(model.action_codebook[:,1]!=0)
    drive=model.action_codebook[:,0]>0
    mode_target=torch.stack((torch.zeros_like(batch['yaw']),target[:,rotate].sum(-1),target[:,drive].sum(-1)),-1)
    mode=-(mode_target*F.log_softmax(out['mode_logits'],dim=-1)).sum(-1)
    action=-(target*F.log_softmax(out['action_logits'],dim=-1)).sum(-1)
    path=F.smooth_l1_loss(out['waypoints'],batch['path'],reduction='none').mean((1,2))
    direction=1.-F.cosine_similarity(out['waypoints'],batch['path'],dim=-1,eps=1e-4)
    direction=(direction*(batch['path'].norm(dim=-1)>1e-4)).mean(-1)
    distance=F.smooth_l1_loss(out['distance'],batch['distance'],reduction='none')
    loss=((weights['mode']*mode+weights.get('action',1.)*action+weights['path']*path+weights.get('direction',0.)*direction+
           weights['distance']*distance)*confidence).mean()
    consistency=torch.zeros((),device=loss.device)
    if multiview:
        other=model.condition(features,batch['history'][:,-1],batch['alt'])
        consistency=(F.mse_loss(other['waypoints'],out['waypoints'])+
                     F.mse_loss(other['action_logits'].softmax(-1),out['action_logits'].softmax(-1)))
        loss+=weights['view_consistency']*consistency
    metrics=dict(loss=float(loss.detach()),mode_accuracy=float((out['mode_logits'].argmax(-1)==batch['mode']).float().mean()),
        action_accuracy=float((out['action_logits'].argmax(-1)==token).float().mean()),
        yaw_mae=float((model.action_codebook[out['action_logits'].argmax(-1),1]-batch['yaw']).abs().mean().detach()),
        path_error_m=float(torch.linalg.vector_norm(out['waypoints']-batch['path'],dim=-1).mean().detach()),
        view_consistency=float(consistency.detach()))
    return loss,metrics


@torch.inference_mode()
def validate(model,data,weights,batches=10,batch_size=64):
    model.eval();generator=torch.Generator(device=data.rgb.device).manual_seed(99)
    values=[objective(model,data.batch(batch_size,generator=generator),weights,multiview=False)[1] for _ in range(batches)]
    return {k:sum(v[k] for v in values)/len(values) for k in values[0]}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'config/baseline.json')
    p.add_argument('--data',type=Path,nargs='+',required=True)
    p.add_argument('--validation',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=10000);p.add_argument('--seed',type=int,default=71)
    p.add_argument('--batch-size',type=int);p.add_argument('--resume',type=Path)
    p.add_argument('--device',default='cuda');p.add_argument('--no-consistency',action='store_true')
    p.add_argument('--pairs',type=Path)
    p.add_argument('--feasibility',action='store_true')
    p.add_argument('--response',action='store_true')
    args=p.parse_args(argv);config=load_config(args.config);options=config['gsnav']['training']
    if bool(args.pairs) != (args.feasibility or args.response):
        p.error('use --pairs with --feasibility and/or --response')
    if args.feasibility:
        config['gsnav']['model']['feasibility'] = True
    if (args.output/'last.pt').exists() and not args.resume:p.error('training exists; use --resume or a new output')
    if args.steps<1:p.error('positive steps required')
    torch.set_num_threads(1);random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if args.device=='cuda':torch.backends.cudnn.benchmark=True
    data=Replay(args.data,args.device,config['gsnav']['model']['context'],expected_split='train')
    val=Replay(args.validation,args.device,config['gsnav']['model']['context'],expected_split='validation')
    if data.camera!=config['camera'] or val.camera!=data.camera or data.robot!=config['robot'] or val.robot!=data.robot:
        raise ValueError('training and validation data must use the configured camera and robot')
    if data.task_ids & val.task_ids:raise ValueError('train/validation episode leakage')
    from .actions import codebook
    expected_book=codebook(data.robot,config['gsnav']['expert']['yaw_candidates'])
    if not np.array_equal(expected_book,data.codebook) or not np.array_equal(data.codebook,val.codebook):
        raise ValueError('configuration / train / validation action codebooks differ')
    pairs = PairedReplay(args.pairs, data) if args.pairs else None
    model=TemporalActor(**config['gsnav']['model'],codebook=data.codebook.tolist()).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=options['learning_rate'],weight_decay=1e-4)
    start=0;best=float('inf')
    if args.resume:
        state=torch.load(args.resume,map_location='cpu',weights_only=False)
        if state['format']!=FORMAT or state['model_spec']!=model.spec:raise ValueError('checkpoint architecture mismatch')
        if state['camera']!=data.camera or state['robot']!=data.robot:raise ValueError('embodiment mismatch')
        if state['validation_fingerprint']!=val.fingerprint:raise ValueError('validation split changed')
        if state['data_fingerprint']!=data.fingerprint:raise ValueError('training split changed')
        if state['training_args'].get('response', 'False') != str(args.response):
            raise ValueError('response objective changed')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);start=state['step']
        best=state['best_validation']
        torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
        if args.device=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
    if args.steps<=start:p.error('steps must exceed resumed step')
    args.output.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    if args.resume and not (args.output/'policy.pt').exists():
        sibling=args.resume.parent/'policy.pt'
        if sibling.exists():
            previous_best=torch.load(sibling,map_location='cpu',weights_only=False)
            if previous_best['model_spec']==model.spec and previous_best['validation_fingerprint']==val.fingerprint:
                shutil.copyfile(sibling,args.output/'policy.pt')
            else:best=float('inf')
        else:best=float('inf')
    batch_size=args.batch_size or options['batch_size']
    def save(step,name):
        state=dict(format=FORMAT,model=model.state_dict(),optimizer=optimizer.state_dict(),model_spec=model.spec,
            camera=data.camera,robot=data.robot,step=step,best_validation=best,
            data_fingerprint=data.fingerprint,validation_fingerprint=val.fingerprint,
            data_directories=[str(p.resolve()) for p in args.data],validation_directories=[str(p.resolve()) for p in args.validation],
            source_maps=sorted({m['source_sha256'] for m in data.manifests}),
            torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if args.device=='cuda' else [],initialization=None,
            policy_inputs=['RGBD_history','subgoal_RGB'],absolute_pose_head=False,map_input=False,
            configuration=config,training_args={k:str(v) for k,v in vars(args).items()})
        temporary=args.output/(name+'.tmp');torch.save(state,temporary);os.replace(temporary,args.output/name)
    for step in range(start+1,args.steps+1):
        factor=min(1.,step/200)*(.1+.9*.5*(1+math.cos(math.pi*step/args.steps)))
        for group in optimizer.param_groups:group['lr']=options['learning_rate']*factor
        model.train();optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=torch.device(args.device).type,dtype=torch.bfloat16,
                            enabled=args.device=='cuda' and torch.cuda.is_bf16_supported()):
            loss,metrics=objective(model,data.batch(batch_size,augment=True),options['loss_weights'],multiview=not args.no_consistency)
            if pairs is not None:
                extra = pairs.objective(model, max(1, batch_size // 2), args.response)
                metrics['paired_loss'] = float(extra.detach())
                loss = loss + extra
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        if step%options['validate_every']==0 or step==args.steps:
            validation=validate(model,val,options['loss_weights'],batch_size=min(batch_size,64))
            improved=validation['loss']<best
            if improved:best=validation['loss']
            save(step,'last.pt')
            if improved or not (args.output/'policy.pt').exists():save(step,'policy.pt')
            report=dict(step=step,resumed_from=start,train=metrics,validation=validation,best_loss=best,
                learning_rate=optimizer.param_groups[0]['lr'],wall_s=time.perf_counter()-started,
                train_frames=len(data.mode),validation_frames=len(val.mode),absolute_pose_supervision=False)
            with (args.output/'training.jsonl').open('a') as stream:stream.write(json.dumps(report)+'\n')
            (args.output/'training_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
