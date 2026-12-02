"""Progress/speed reward experiment; legacy driving.py and its evidence are retained."""
import math
import numpy as np
from gymnasium import spaces
from .driving import DrivingEnv,driving_observation,baseline_action

VERSION='progress_speed_stability_v2'
DT=.15

def augment_observation(base,previous_action=(0.,0.),steering=0.,stopline_distance=23.):
    return np.clip(np.concatenate([base,np.asarray(previous_action),[steering/.45,stopline_distance/50]]).astype(np.float32),-5,5)

def steering_control(command,speed,previous_angle):
    # Vehicle envelope and actuator rate limit, not a lane-following override.
    envelope=min(.45,math.atan(3.*2.7/max(speed*speed,1.)))
    target=float(command)*envelope
    angle=float(np.clip(target,previous_angle-.6*DT,previous_angle+.6*DT))
    return angle,envelope

def progress_reward(progress,speed,target_speed,nominal_speed,lane_error,heading,
                    steering,steering_change,action_change,collision=False,
                    outside=False,red_cross=False,success=False):
    # Speed earns a bonus only while aligned and close to the intended lane.
    alignment=max(0.,math.cos(heading))*math.exp(-.5*(lane_error/.9)**2)
    terms={
        'progress':1.5*progress*alignment,
        'speed':.45*alignment*min(speed/max(nominal_speed,1),1.),
        'speed_error':-.35*((speed-target_speed)/max(nominal_speed,1))**2,
        'lane':-.45*(lane_error/1.0)**2,
        'heading':-.5*(heading/.3)**2,
        'steering_magnitude':-.025*(steering/.1)**2,
        'steering_change':-.12*(steering_change/.05)**2,
        'action_change':-.025*float(np.dot(action_change,action_change)),
        'idle':-.25 if speed<.5 and target_speed>1. else 0.,
        'time':-.04,
        'collision':-100. if collision else 0.,
        'departure':-60. if outside else 0.,
        'red_light':-80. if red_cross else 0.,
        'completion':50. if success and not collision and not red_cross else 0.,
    }
    return float(sum(terms.values())),terms

class ProgressDrivingEnv(DrivingEnv):
    def __init__(self,scenario=None,seed_base=110000,record=True,stage='v2_training',max_steps=240):
        self.steering_angle=0.
        super().__init__(scenario,seed_base,record,stage,max_steps)
        self.observation_space=spaces.Box(-5,5,(45,),np.float32)

    def reset(self,seed=None,options=None):
        if self.sim is not None:self._finish('interrupted')
        self.steering_angle=0.
        self.speed_history=[];self.lane_history=[];self.heading_history=[]
        self.steering_history=[];self.idle_steps=0;self.reward_components={}
        self.previous_longitudinal=0.
        return super().reset(seed=seed,options=options)

    def _observe(self):
        base=super()._observe()
        return augment_observation(base,self.previous_action,self.steering_angle,23-self.ego[0])

    def desired_speed(self):
        nominal=5. if self.scene['scenario']=='street' else 15.
        target=nominal
        red=self.scene['scenario']=='street' and int(self.t/6)%2==0
        if red and self.ego[0]<23:
            target=min(target,math.sqrt(2*2.5*max(0.,23-self.ego[0]-3.)))
        # Ground truth is used only for training reward and evaluation, not policy inputs.
        for obj in self.scene['objects']:
            if obj['class']=='traffic_light':continue
            x,y,_=self.sim.actor_positions[obj['id']]
            gap=x-self.ego[0]
            if gap>0 and abs(y-self.ego[1])<1.3:
                margin=4.5 if obj['class']=='car' else 3.
                target=min(target,math.sqrt(2*2.5*max(0.,gap-margin)))
        return target,nominal

    def step(self,action):
        requested=np.clip(np.asarray(action,dtype=float),-1,1)
        # Smooth acceleration as well; raw PPO actions and actual controls are logged.
        longitudinal=float(np.clip(requested[0],self.previous_longitudinal-.3,self.previous_longitudinal+.3))
        self.previous_longitudinal=longitudinal
        oldx=float(self.ego[0]);oldsteer=self.steering_angle
        self.speed=float(np.clip(self.speed+longitudinal*(3 if longitudinal>=0 else 6)*DT,0,24))
        self.steering_angle,envelope=steering_control(requested[1],self.speed,oldsteer)
        self.ego[2]+=self.speed/2.7*math.tan(self.steering_angle)*DT
        self.ego[0]+=self.speed*math.cos(self.ego[2])*DT
        self.ego[1]+=self.speed*math.sin(self.ego[2])*DT
        self.t+=DT;self.steps+=1
        self.sim.update(self.t,self.ego)
        self.collision=False
        for obj in self.scene['objects']:
            if obj['class']=='traffic_light':continue
            dx,dy=np.abs(self.sim.actor_positions[obj['id']][:2]-self.ego[:2])
            width,length,_=obj['dimensions_m']
            clearance=float(np.hypot(max(0,dx-(2+length/2)),max(0,dy-(.85+width/2))))
            self.min_clearance=min(self.min_clearance,clearance)
            if dx<2+length/2 and dy<.85+width/2:self.collision=True
        outside=bool(abs(self.ego[1])>self.scene['road_width']/2-.85)
        self.lane_departures+=int(outside and not self._was_outside);self._was_outside=outside
        red_cross=self.scene['scenario']=='street' and int(self.t/6)%2==0 and oldx<23<=self.ego[0]
        self.red_violations+=int(red_cross)
        target,nominal=self.desired_speed()
        success=bool(self.ego[0]>=(65 if self.scene['scenario']=='street' else 160))
        action_change=requested-self.previous_action
        reward,terms=progress_reward(float(self.ego[0]-oldx),self.speed,target,nominal,float(self.ego[1]+1.8),
                                     float(self.ego[2]),self.steering_angle,self.steering_angle-oldsteer,
                                     action_change,self.collision,outside,red_cross,success)
        self.total_reward+=reward;self.jerk_sum+=float(np.linalg.norm(action_change));self.speed_sum+=self.speed
        self.previous_action=requested.copy()
        self.speed_history.append(self.speed);self.lane_history.append(float(self.ego[1]+1.8))
        self.heading_history.append(float(self.ego[2]));self.steering_history.append(self.steering_angle)
        self.idle_steps+=int(self.speed<.5 and target>1)
        for name,value in terms.items():self.reward_components[name]=self.reward_components.get(name,0.)+value
        terminated=bool(self.collision or outside or success or red_cross)
        truncated=self.steps>=self.max_steps
        obs=self._observe()
        row={'step':self.steps,'time_s':self.t,'speed_mps':self.speed,'ego_x':float(self.ego[0]),
             'ego_y':float(self.ego[1]),'heading':float(self.ego[2]),'acceleration_action':float(requested[0]),
             'steering_action':float(requested[1]),'applied_longitudinal':longitudinal,
             'applied_steering_deg':math.degrees(self.steering_angle),'steering_envelope_deg':math.degrees(envelope),
             'desired_speed_mps':target,'reward':reward,'reward_terms':terms,'red':bool(self.red),'collision':self.collision}
        self.frame_rows.append(row)
        if self.recorder and (self.steps%2==0 or terminated or truncated):self.recorder.add(self.sim,self.detections,row)
        if terminated or truncated:
            reason='collision' if self.collision else 'lane_departure' if outside else 'red_light' if red_cross else 'completed' if success else 'timeout'
            self._finish(reason)
        return obs,reward,terminated,bool(truncated),{'episode_result':self.result()}

    def result(self):
        result=super().result()
        result.update({'reward_version':VERSION,'lane_error_rms_m':float(np.sqrt(np.mean(np.square(self.lane_history)))) if self.lane_history else 0.,
                       'heading_rms_rad':float(np.sqrt(np.mean(np.square(self.heading_history)))) if self.heading_history else 0.,
                       'steering_rms_deg':float(np.degrees(np.sqrt(np.mean(np.square(self.steering_history))))) if self.steering_history else 0.,
                       'steering_rate_rms_deg_s':float(np.degrees(np.sqrt(np.mean(np.square(np.diff(self.steering_history)/DT))))) if len(self.steering_history)>1 else 0.,
                       'unnecessary_idle_fraction':self.idle_steps/max(self.steps,1)})
        return result

def stable_baseline(obs):
    action=baseline_action(obs[:41])
    if obs[4]<.5 and obs[3]>.5 and 0<obs[44]*50<max(7.,(obs[0]*25)**2/5+3):
        action[0]=-1.
    return action
