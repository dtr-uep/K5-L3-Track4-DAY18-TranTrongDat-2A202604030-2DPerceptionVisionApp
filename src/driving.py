import math
import time
import csv
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from PIL import Image, ImageDraw
import imageio.v2 as imageio
from .common import ROOT, CLASSES, read_json, save_json
from .geometry import box_to_geometry
from .simulation import Simulation, make_scene
from .perception import Detector, draw_detections

def driving_observation(detections, camera, speed, lane_y, heading, red, scenario):
    # Hybrid proprioception and scenario light state, plus learned visual objects.
    obs=[speed/25,lane_y/4,heading, float(red), float(scenario=='highway')]
    objects=[]
    for det in detections:
        geo=box_to_geometry(det['bbox_xyxy'],det['class'],camera)
        if geo['geometry_valid']:
            x,y,z=geo['position_ego_m']
            objects.append((x,[CLASSES.index(det['class'])/2,x/100,y/10,
                               (det['bbox_xyxy'][2]-det['bbox_xyxy'][0])/camera.width,
                               (det['bbox_xyxy'][3]-det['bbox_xyxy'][1])/camera.height,
                               det['confidence']]))
    slots=[v for _,v in sorted(objects,key=lambda t:t[0])[:6]]
    slots += [[0]*6 for _ in range(6-len(slots))]
    return np.clip(np.array(obs+[v for row in slots for v in row],np.float32),-5,5)

def baseline_action(obs):
    speed=obs[0]*25
    target=15 if obs[4]>.5 else 5
    objects=obs[5:].reshape(6,6)
    for cls,x,y,w,h,confidence in objects:
        if confidence and abs(y*10)<1.8 and 0<x*100<max(8,speed*1.8):
            target=0
        if confidence and cls>.9 and obs[3]>.5 and 0<x*100<max(10,speed*2):
            target=0
    return np.array([np.clip((target-speed)/3,-1,1),np.clip(-obs[1]*2-obs[2]*2,-1,1)],np.float32)

class EpisodeRecorder:
    def __init__(self, name, metadata, folder):
        self.path=folder/f'{name}.mp4'
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.writer=imageio.get_writer(self.path,fps=1/.3,codec='libx264',quality=7,macro_block_size=1)
        self.rows=[]
        self.metadata=metadata

    def add(self, sim, detections, row):
        front=draw_detections(sim.render(),detections)
        overhead=sim.render(camera='overhead')
        canvas=Image.new('RGB',(640,240),(10,18,31))
        canvas.paste(Image.fromarray(front),(0,24));canvas.paste(Image.fromarray(overhead),(320,24))
        draw=ImageDraw.Draw(canvas)
        draw.text((8,6),'DRIVER CAMERA / LEARNED CLASSES',fill='white')
        draw.text((330,6),'OVERHEAD / APPROXIMATE WORLD',fill='white')
        steering_text=f"{row['applied_steering_deg']:+.1f}deg" if 'applied_steering_deg' in row else f"{row['steering_action']:+.2f}"
        draw.text((8,218),f"t={row['time_s']:.1f}s  speed={row['speed_mps']:.1f}m/s  accel={row['acceleration_action']:+.2f}  steer={steering_text}  reward={row['reward']:+.2f}",fill='white')
        if not self.rows:
            canvas.save(self.path.with_suffix('.jpg'),quality=85)
        self.writer.append_data(np.asarray(canvas))
        self.rows.append(dict(row,detections=detections))

    def close(self, result):
        self.writer.close()
        relative=str(self.path.relative_to(ROOT)).replace('\\','/')
        details=dict(self.metadata,**result,video=relative,frames=len(self.rows),timeline=self.rows)
        save_json(self.path.with_suffix('.json'),details)

class DrivingEnv(gym.Env):
    metadata={'render_modes':['rgb_array']}
    def __init__(self, scenario=None, seed_base=10000, record=False, stage='training', max_steps=100):
        super().__init__()
        self.scenario_fixed=scenario
        self.seed_base=seed_base;self.episode=0;self.record=record;self.stage=stage
        self.max_steps=max_steps;self.sim=None;self.recorder=None
        self.detector=Detector()
        self.action_space=spaces.Box(-1,1,(2,),np.float32)
        self.observation_space=spaces.Box(-5,5,(41,),np.float32)
        self._finished=True

    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        if self.sim is not None:
            self._finish('interrupted')
            self.sim.close()
        scene_seed=int(seed if seed is not None else self.seed_base+self.episode)
        scenario=self.scenario_fixed or ('street' if self.episode%2==0 else 'highway')
        self.scene=make_scene(scenario,scene_seed)
        self.sim=Simulation(self.scene)
        self.ego=np.array([0.,-1.8,0.])
        self.speed=2. if scenario=='street' else 10.
        self.steps=0;self.t=0.;self.total_reward=0.;self.previous_action=np.zeros(2)
        self.lane_departures=0;self.red_violations=0;self.collision=False
        self.min_clearance=100.;self.jerk_sum=0.;self.speed_sum=0.;self.inference=[]
        self._was_outside=False;self._finished=False;self.frame_rows=[]
        self.start=time.perf_counter()
        self.episode+=1
        self.sim.update(0,self.ego)
        obs=self._observe()
        if self.record:
            name=f'{self.stage}_{self.episode:04}_{scenario}_{scene_seed}'
            self.recorder=EpisodeRecorder(name,{'stage':self.stage,'scenario':scenario,'seed':scene_seed,
                                              'policy':self.stage,'observation':'trained silhouette classifier + camera geometry + ego state + supplied signal schedule'},ROOT/'docs/demo'/self.stage)
        return obs,{}

    def _observe(self):
        semantic=self.sim.render(semantic=True)
        self.detections,ms=self.detector.predict(semantic)
        self.inference.append(ms)
        self.red=self.scene['scenario']=='street' and int(self.t/6)%2==0
        return driving_observation(self.detections,self.sim.camera,self.speed,self.ego[1]+1.8,self.ego[2],self.red,self.scene['scenario'])

    def step(self,action):
        action=np.clip(np.asarray(action,dtype=float),-1,1)
        dt=.15
        oldx=self.ego[0]
        self.speed=float(np.clip(self.speed+action[0]*(3 if action[0]>=0 else 6)*dt,0,24))
        steering=float(action[1])*.45
        self.ego[2]+=self.speed/2.7*math.tan(steering)*dt
        self.ego[0]+=self.speed*math.cos(self.ego[2])*dt
        self.ego[1]+=self.speed*math.sin(self.ego[2])*dt
        self.t+=dt;self.steps+=1
        self.sim.update(self.t,self.ego)
        self.collision=False
        for obj in self.scene['objects']:
            if obj['class']=='traffic_light':
                continue
            dx,dy=np.abs(self.sim.actor_positions[obj['id']][:2]-self.ego[:2])
            width,length,_=obj['dimensions_m']
            clearance=float(np.hypot(max(0,dx-(2+length/2)),max(0,dy-(.85+width/2))))
            self.min_clearance=min(self.min_clearance,clearance)
            # Conservative axis-aligned footprints. Not MuJoCo contact dynamics.
            if dx<2+length/2 and dy<.85+width/2:
                self.collision=True
        outside=abs(self.ego[1])>self.scene['road_width']/2-.85
        self.lane_departures+=int(outside and not self._was_outside)
        self._was_outside=outside
        # Stop line belongs to the template crossing at x=23, not the signal pole.
        red_cross=self.scene['scenario']=='street' and int(self.t/6)%2==0 and oldx<23<=self.ego[0]
        self.red_violations+=int(red_cross)
        delta=float(np.linalg.norm(action-self.previous_action))
        target=5 if self.scene['scenario']=='street' else 15
        reward=(self.ego[0]-oldx)*.2-.02*abs(self.ego[1]+1.8)-.03*abs(self.ego[2])-.02*delta
        reward-=20*int(self.collision)+10*int(red_cross)+.5*int(outside)+.02*max(0,self.speed-target)
        self.total_reward+=reward;self.jerk_sum+=delta;self.speed_sum+=self.speed
        self.previous_action=action.copy()
        goal=65 if self.scene['scenario']=='street' else 160
        success=self.ego[0]>=goal
        terminated=bool(self.collision or outside or success)
        truncated=self.steps>=self.max_steps
        obs=self._observe()
        row={'step':self.steps,'time_s':self.t,'speed_mps':self.speed,'ego_x':float(self.ego[0]),
             'ego_y':float(self.ego[1]),'heading':float(self.ego[2]),
             'acceleration_action':float(action[0]),'steering_action':float(action[1]),
             'reward':float(reward),'red':bool(self.red),'collision':self.collision}
        self.frame_rows.append(row)
        if self.recorder and (self.steps%2==0 or terminated or truncated):
            self.recorder.add(self.sim,self.detections,row)
        if terminated or truncated:
            reason='collision' if self.collision else 'lane_departure' if outside else 'completed' if success else 'timeout'
            self._finish(reason)
        return obs,float(reward),terminated,bool(truncated),{'episode_result':self.result()}

    def result(self):
        return {'steps':self.steps,'reward':self.total_reward,'progress_m':float(self.ego[0]),
                'collision':self.collision,'lane_departures':self.lane_departures,'red_light_violations':self.red_violations,
                'mean_speed_mps':self.speed_sum/max(self.steps,1),'min_clearance_m':self.min_clearance,
                'mean_action_change':self.jerk_sum/max(self.steps,1),
                'inference_ms_p95':float(np.percentile(self.inference,95)) if self.inference else 0,
                'wall_seconds':time.perf_counter()-self.start}

    def _finish(self,reason):
        if self._finished:
            return
        result=dict(self.result(),outcome=reason)
        if self.recorder:
            save_json(self.recorder.path.with_suffix('.steps.json'),self.frame_rows)
            self.recorder.close(result);self.recorder=None
        self.last_result=result
        self._finished=True

    def close(self):
        if self.sim is not None:
            self._finish('interrupted');self.sim.close();self.sim=None

def run_episode(env, policy, seed):
    obs,_=env.reset(seed=seed)
    while True:
        action=baseline_action(obs) if policy is None else policy.predict(obs,deterministic=True)[0]
        obs,reward,done,truncated,info=env.step(action)
        if done or truncated:
            return dict(env.last_result,scenario=env.scene['scenario'],seed=seed)

def train_policy(timesteps=4096,record=True,seed_offset=0):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(2)
    env=DrivingEnv(record=record,seed_base=10000+seed_offset)
    model=PPO('MlpPolicy',env,n_steps=256,batch_size=64,n_epochs=5,learning_rate=.0003,
              policy_kwargs={'net_arch':[64,64]},seed=42,device='cpu',verbose=1)
    class Logger(BaseCallback):
        def __init__(self):
            super().__init__();self.rows=[]
        def _on_step(self):
            for info,done in zip(self.locals['infos'],self.locals['dones']):
                if done and 'episode_result' in info:
                    self.rows.append(dict(timestep=self.num_timesteps,**info['episode_result']))
            return True
    logger=Logger()
    try:
        model.learn(total_timesteps=timesteps,callback=logger)
        model.save(str(ROOT/'models/ppo_driving'))
        save_json(ROOT/'docs/rl-train-log.json',logger.rows)
        save_json(ROOT/'models/policy_config.json',{'algorithm':'PPO','seed':42,'timesteps':model.num_timesteps,
                  'selection':'fixed training budget, no test-based checkpoint selection',
                  'actions':['normalized acceleration/brake','normalized steering'],
                  'training_episode_seeds':'10000 + episode index; alternating scenarios',
                  'seed_offset':seed_offset,
                  'record_every_episode':record,'kinematics':'bicycle model; footprint collision checks; MuJoCo rendering/FK'})
    finally:
        env.close()

def evaluate_policies(episodes=4,record=True,seed_offset=0):
    from stable_baselines3 import PPO
    output=ROOT/'docs/driving-metrics.json'
    if output.exists():
        raise RuntimeError('Driving test already recorded; preserve the frozen evaluation.')
    model=PPO.load(str(ROOT/'models/ppo_driving'),device='cpu')
    records=[]
    for name,policy in [('baseline',None),('ppo',model)]:
        for scenario in ['street','highway']:
            env=DrivingEnv(scenario=scenario,record=record,stage=f'evaluation_{name}')
            try:
                for i in range(episodes):
                    row=run_episode(env,policy,20000+i+seed_offset)
                    records.append(dict(row,policy=name))
                    print(name,scenario,i,row['outcome'],flush=True)
            finally:
                env.close()
    summary=[]
    for name in ['baseline','ppo']:
        for scenario in ['street','highway']:
            rows=[r for r in records if r['policy']==name and r['scenario']==scenario]
            safe=sum(r['outcome']=='completed' and not r['red_light_violations'] and not r['collision'] for r in rows)
            summary.append({'policy':name,'scenario':scenario,'episodes':len(rows),
                            'collision_free_completion_rate':safe/len(rows),
                            'collision_rate':sum(r['collision'] for r in rows)/len(rows),
                            'red_light_violations':sum(r['red_light_violations'] for r in rows),
                            'lane_departure_rate':sum(r['lane_departures']>0 for r in rows)/len(rows),
                            'mean_progress_m':float(np.mean([r['progress_m'] for r in rows])),
                            'mean_speed_mps':float(np.mean([r['mean_speed_mps'] for r in rows])),
                            'mean_reward':float(np.mean([r['reward'] for r in rows]))})
    save_json(output,{'summary':summary,'episodes':records,'notes':['Same held-out seeds per scenario and policy.',
              'Small sample, no real-world safety claim. Every trial recorded when record=True.']})
    with (ROOT/'docs/driving-metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
