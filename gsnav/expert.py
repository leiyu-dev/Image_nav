"""Offline receding-horizon expert. Never called by the deployed actor.

Discrete candidate velocities follow the actuator's measured operating range.
Collision, progress, and heading costs choose labels for imitation learning.
"""
import numpy as np
from ..geometry import wrap
from .actions import codebook


class MPCExpert:
    def __init__(self, navigation, robot, options):
        self.map, self.robot, self.options = navigation, robot, options
        self.actions=codebook(robot,options['yaw_candidates'])*[robot['maximum_speed'],robot['maximum_turn']]
        # Candidate footprint points, including a configurable safety margin.
        size = np.array(options['body_half_size_m'])+options['collision_margin_m']
        xx, yy = np.meshgrid(np.linspace(-size[0], size[0], 17), np.linspace(-size[1], size[1], 11))
        self.footprint = np.c_[xx.ravel(), yy.ravel()]

    def label(self, current, target, *, forward_allowed=True, return_distribution=False):
        p = np.asarray(current, float); target = np.asarray(target)
        distance = np.linalg.norm(p[:2]-target)
        if distance < self.options['arrival_radius_m']:
            return (np.zeros(2),0,np.zeros(len(self.actions),np.float32),False) if return_distribution else (np.zeros(2),0)
        states, collisions, clearance_cost = self.rollout(p)
        return self.score(target, states, collisions, clearance_cost, forward_allowed, return_distribution)

    def rollout(self, p):
        duration = self.options['horizon_s']; dt = self.options['step_s']
        states = np.broadcast_to(p, (len(self.actions), 3)).copy()
        collisions = np.zeros(len(states)); clearance_cost = np.zeros(len(states))
        for _ in range(round(duration/dt)):
            v, w = self.actions.T
            states[:, :2] += np.c_[np.cos(states[:, 2]), np.sin(states[:, 2])]*v[:, None]*dt
            states[:, 2] += w*dt
            c, s = np.cos(states[:, 2]), np.sin(states[:, 2])
            f = self.footprint
            body = np.stack((c[:, None]*f[:, 0]-s[:, None]*f[:, 1],
                             s[:, None]*f[:, 0]+c[:, None]*f[:, 1]), -1)+states[:, None, :2]
            cells = self.map.cells(body)
            inside = ((cells >= 0)&(cells < self.map.free.shape)).all(-1)
            safe = np.zeros(inside.shape, bool)
            ids = cells[inside]
            safe[inside] = self.map.floor[tuple(ids.T)] & ~self.map.obstacles[tuple(ids.T)]
            collisions += ~safe.all(-1)
            center = self.map.cells(states[:, :2]).clip([0, 0], np.array(self.map.free.shape)-1)
            clearance = self.map.clearance[tuple(center.T)]
            clearance_cost += 1./np.maximum(clearance, .1)**2
        return states, collisions, clearance_cost

    def score(self, target, states, collisions, clearance_cost, forward_allowed, return_distribution):
        dt = self.options['step_s']
        delta = target-states[:, :2]
        heading = wrap(np.arctan2(delta[:, 1], delta[:, 0])-states[:, 2])
        weights = self.options['costs']
        cost = (weights['distance']*np.linalg.norm(delta, axis=1)**2+
                weights['heading']*heading**2+weights['collision']*collisions+
                weights['clearance']*clearance_cost*dt+
                weights['effort']*self.actions[:, 1]**2)
        if not forward_allowed:cost[self.actions[:,0]>0]+=weights['collision']*100.
        best = int(np.argmin(cost)); command = self.actions[best].copy()
        mode = 2 if command[0] > 0 else 1
        if return_distribution:
            feasible=collisions==0
            if not forward_allowed:feasible&=self.actions[:,0]==0
            valid=bool(feasible.any())
            probability=np.zeros(len(cost),np.float32)
            if valid:
                values=np.exp(-(cost[feasible]-cost[feasible].min())/self.options.get('distribution_temperature',.08))
                probability[feasible]=values/values.sum()
            return command,mode,probability,valid
        return command, mode
