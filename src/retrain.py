"""Isolated PPO retraining, validation selection, and a fresh final driving test."""
import argparse
import hashlib
import math
import time
import csv
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from .common import ROOT,read_json,save_json
from .driving_v2 import ProgressDrivingEnv,stable_baseline,VERSION

RUN=ROOT/'docs/experiments/ppo_progress_v2'
MODEL=ROOT/'models/ppo_progress_v2'
VALIDATION_SEEDS=[150000,150001]
TEST_SEEDS=[220000,220001,220002,220003]

def rollout(env,policy,seed):
    obs,_=env.reset(seed=seed)
    while True:
        action=stable_baseline(obs) if policy is None else policy.predict(obs[:policy.observation_space.shape[0]],deterministic=True)[0]
        obs,_,done,truncated,_=env.step(action)
        if done or truncated:return dict(env.last_result,scenario=env.scene['scenario'],seed=seed)

def summary(rows):
    output=[]
    for name in dict.fromkeys(r['policy'] for r in rows):
        for scenario in ['street','highway']:
            group=[r for r in rows if r['policy']==name and r['scenario']==scenario]
            if not group:continue
            safe=sum(r['outcome']=='completed' and not r['red_light_violations'] and not r['collision'] for r in group)
            output.append({'policy':name,'scenario':scenario,'episodes':len(group),
                'collision_free_completion_rate':safe/len(group),'collision_rate':sum(r['collision'] for r in group)/len(group),
                'lane_departure_rate':sum(r['lane_departures']>0 for r in group)/len(group),
                'red_light_violations':sum(r['red_light_violations'] for r in group),
                'mean_progress_m':float(np.mean([r['progress_m'] for r in group])),
                'mean_speed_mps':float(np.mean([r['mean_speed_mps'] for r in group])),
                'mean_reward':float(np.mean([r['reward'] for r in group])),
                **{key:float(np.mean([r[key] for r in group])) for key in ['lane_error_rms_m','heading_rms_rad','steering_rms_deg','steering_rate_rms_deg_s','unnecessary_idle_fraction']}})
    return output

def validate(policy,step):
    rows=[]
    for scenario in ['street','highway']:
        env=ProgressDrivingEnv(scenario,record=True,stage=f'v2_validation_{step}')
        try:
            for seed in VALIDATION_SEEDS:
                row=rollout(env,policy,seed)
                rows.append(dict(row,policy='ppo_v2'))
                print('VALIDATION',step,scenario,seed,row['outcome'],round(row['progress_m'],1),flush=True)
        finally:env.close()
    normalized=[min(r['progress_m']/(65 if r['scenario']=='street' else 160),1.) for r in rows]
    score=float(np.mean([100*(r['outcome']=='completed')-60*r['collision']-50*(r['lane_departures']>0)-40*r['red_light_violations']+10*p-.2*r['lane_error_rms_m'] for r,p in zip(rows,normalized)]))
    return {'step':step,'selection_score':score,'summary':summary(rows),'episodes':rows}

def train(steps=16384):
    if steps<4096:raise ValueError('Use at least 4096 steps so a trained validation checkpoint can be selected.')
    if (RUN/'test.json').exists():raise RuntimeError('Final test exists. Start a new experiment before more tuning.')
    if (RUN/'training.json').exists():raise RuntimeError('Training run already exists; preserve it and use a new run ID for another attempt.')
    RUN.mkdir(parents=True,exist_ok=True);MODEL.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    env=ProgressDrivingEnv(record=True)
    model=PPO('MlpPolicy',env,n_steps=512,batch_size=128,n_epochs=8,learning_rate=.0003,
              gamma=.99,gae_lambda=.95,ent_coef=.001,target_kl=.025,
              policy_kwargs={'net_arch':[64,64],'log_std_init':-1.8},seed=73,device='cpu',verbose=1)
    # Mild forward initialization; no teacher controller or expert demonstrations.
    with torch.no_grad():model.policy.action_net.bias[0]=.15
    start=time.perf_counter();validations=[];episode_log=[]
    initial=validate(model,0);save_json(RUN/'initial-validation.json',initial)
    class Recorder(BaseCallback):
        def __init__(self):super().__init__();self.best=-math.inf
        def _on_step(self):
            for info,done in zip(self.locals['infos'],self.locals['dones']):
                if done:
                    episode_log.append(dict(timestep=self.num_timesteps,**info['episode_result']))
                    save_json(RUN/'training.json',episode_log)
            if self.num_timesteps%4096==0:
                measured=validate(self.model,self.num_timesteps)
                validations.append(measured);save_json(RUN/'validation.json',validations)
                self.model.save(str(MODEL)+f'_step{self.num_timesteps}')
                if measured['selection_score']>self.best:
                    self.best=measured['selection_score'];self.model.save(str(MODEL))
                    save_json(RUN/'selected.json',{'step':self.num_timesteps,'validation_score':self.best})
            return True
    try:
        model.learn(total_timesteps=steps,callback=Recorder())
        model.save(str(MODEL)+'_last')
        save_json(RUN/'training.json',episode_log)
        save_json(RUN/'config.json',{'reward_version':VERSION,'budget':steps,'actual_steps':model.num_timesteps,
            'seed':73,'training_seed_base':110000,'validation_seeds':VALIDATION_SEEDS,'test_seeds':TEST_SEEDS,
            'seconds':time.perf_counter()-start,'observation_size':45,'initial_log_std':-1.8,
            'selection':'validation score only, after at least 4096 training steps; test unopened',
            'actuation':'acceleration slew limit .3 per step; steering rate .6 rad/s; lateral acceleration envelope 3 m/s2',
            'horizon_steps':240,'dt':.15,'all_episodes_recorded':True,
            'original_policy':'models/ppo_driving.zip (unchanged)',
            'vision_sha256':hashlib.sha256((ROOT/'models/shape_detector.pt').read_bytes()).hexdigest()})
    finally:env.close()

def test():
    if (RUN/'test.json').exists():raise RuntimeError('Final test already recorded; do not overwrite it.')
    if not (RUN/'config.json').exists():raise RuntimeError('Finish training and validation selection before final test.')
    torch.set_num_threads(2)
    models=[('baseline',None),('ppo_original',PPO.load(str(ROOT/'models/ppo_driving'),device='cpu')),
            ('ppo_v2',PPO.load(str(MODEL),device='cpu'))]
    rows=[]
    for name,policy in models:
        for scenario in ['street','highway']:
            env=ProgressDrivingEnv(scenario,record=True,stage=f'v2_test_{name}')
            try:
                for seed in TEST_SEEDS:
                    row=rollout(env,policy,seed)
                    rows.append(dict(row,policy=name))
                    print('FINAL TEST',name,scenario,seed,row['outcome'],round(row['progress_m'],1),flush=True)
            finally:env.close()
    measured={'summary':summary(rows),'episodes':rows,'reward_version':VERSION,
              'checkpoint_sha256':hashlib.sha256(MODEL.with_suffix('.zip').read_bytes()).hexdigest(),
              'selected':read_json(RUN/'selected.json'),'seeds':TEST_SEEDS,
              'notes':['All policies evaluated under the same v2 reward, 36-second horizon, and actuator smoothing/envelope.',
                       'Original 41-dimensional PPO receives its original observation subset; v2 has 45 inputs including previous controls and mapped stop-line distance.',
                       'Original published v1 metrics are retained separately; they used different actuation and a 15-second horizon.',
                       'Reward uses simulator truth for hazards; policy uses the unchanged learned visual model plus supplied ego/light/map state.',
                       'Four seeds per scenario; not a real-world safety benchmark.']}
    save_json(RUN/'test.json',measured)
    with (RUN/'test.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def activate():
    if not (RUN/'test.json').exists():raise RuntimeError('Evaluate the frozen policy before activating it.')
    measured=read_json(RUN/'test.json')
    if measured['checkpoint_sha256']!=hashlib.sha256(MODEL.with_suffix('.zip').read_bytes()).hexdigest():
        raise RuntimeError('Selected checkpoint differs from the evaluated model; activation refused.')
    save_json(ROOT/'models/active_policy.json',{'checkpoint':'models/ppo_progress_v2.zip',
              'name':'PPO v2 / progress, speed, stable steering','observation_version':2,
              'metrics':'docs/experiments/ppo_progress_v2/test.json',
              'training':'docs/experiments/ppo_progress_v2/training.json',
              'config':'docs/experiments/ppo_progress_v2/config.json'})
    print('Activated PPO v2. Original policy and metrics remain unchanged.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['train','test','activate'])
    parser.add_argument('--steps',type=int,default=16384)
    args=parser.parse_args()
    {'train':lambda:train(args.steps),'test':test,'activate':activate}[args.command]()
