import io
import threading
import uuid
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .common import ROOT, read_json, save_json

torch.set_num_threads(2)
app=FastAPI(title='Semantic Drive Lab',description='Local simulation playback and approximate image reconstruction')
app.mount('/docs-assets',StaticFiles(directory=ROOT/'docs'),name='docs-assets')
UPLOADS=ROOT/'data/uploads'
UPLOADS.mkdir(parents=True,exist_ok=True)
app.mount('/uploads',StaticFiles(directory=UPLOADS),name='uploads')
app.mount('/static',StaticFiles(directory=ROOT/'web'),name='static')
inference_lock=threading.Lock()

@app.middleware('http')
async def no_stale_image_lab(request,call_next):
    response=await call_next(request)
    if request.url.path=='/' or request.url.path.startswith(('/static/','/api/')):
        response.headers['Cache-Control']='no-store'
    return response

@app.get('/')
def index():
    return FileResponse(ROOT/'web/index.html')

@app.get('/api/status')
def status():
    from .reconstruction import MODEL_ID
    active=read_json(ROOT/'models/active_policy.json',{})
    return {'vision_ready':(ROOT/'models/shape_detector.pt').exists(),
            'policy_ready':(ROOT/active.get('checkpoint','models/ppo_driving.zip')).exists(),
            'policy_name':active.get('name','Original PPO'),
            'policy_observation_version':active.get('observation_version',1),
            'segmenter_cached':bool(list((ROOT/'.cache/huggingface/hub').glob('models--facebook--mask2former-swin-tiny-cityscapes-panoptic/snapshots/*/config.json'))),
            'segmenter':MODEL_ID,'local_only':True}

@app.get('/api/report')
def report():
    return FileResponse(ROOT/'REPORT.md',media_type='text/markdown',filename='REPORT.md')

@app.get('/api/trials')
def trials():
    items=[]
    for path in sorted((ROOT/'docs/demo').glob('**/*.json')):
        if path.name.endswith('.steps.json'):
            continue
        row=read_json(path,{})
        if 'video' not in row:
            continue
        row.pop('timeline',None)
        row['video_url']='/docs-assets/'+row['video'].removeprefix('docs/')
        row['log_url']='/docs-assets/'+str(path.relative_to(ROOT/'docs')).replace('\\','/')
        if path.with_suffix('.jpg').exists():
            row['poster_url']='/docs-assets/'+str(path.with_suffix('.jpg').relative_to(ROOT/'docs')).replace('\\','/')
        items.append(row)
    priority={'v2_test_ppo_v2':0,'v2_test_ppo_original':1,'v2_test_baseline':2,'v2_training':3}
    return sorted(items,key=lambda row:(priority.get(row['stage'],4 if row['stage'].startswith('v2_validation') else 5),row['seed']))

@app.get('/api/metrics')
def metrics():
    active=read_json(ROOT/'models/active_policy.json',{})
    return {'vision':read_json(ROOT/'docs/test-metrics.json'),
            'driving':read_json(ROOT/active.get('metrics','docs/driving-metrics.json')),
            'original_driving':read_json(ROOT/'docs/driving-metrics.json'),
            'active_policy':active,
            'data':read_json(ROOT/'docs/data-card.json'),
            'validation':read_json(ROOT/'docs/vision-validation.json'),
            'training':read_json(ROOT/active.get('training','docs/rl-train-log.json'),[])}

@app.post('/api/reconstruct')
def reconstruct(image:UploadFile=File(...),scenario:str=Form('street'),
                camera_height:float=Form(1.5),pitch:float=Form(5),fovy:float=Form(58),
                road_width:float=Form(7.2),speed:float=Form(3),red:bool=Form(True)):
    if scenario not in ['street','highway']:
        raise HTTPException(422,'Unknown scenario.')
    if not (.5<=camera_height<=3.5 and -5<=pitch<=25 and 25<=fovy<=100 and 4<=road_width<=16 and 0<=speed<=24):
        raise HTTPException(422,'Camera, road, or speed setting is outside its supported range.')
    raw=image.file.read(10*1024*1024+1)
    if len(raw)>10*1024*1024:
        raise HTTPException(413,'Image must be at most 10 MB.')
    try:
        photo=Image.open(io.BytesIO(raw))
        if photo.width*photo.height>25_000_000:
            raise HTTPException(413,'Image must be at most 25 megapixels.')
        photo.load()
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError):
        raise HTTPException(422,'Upload a valid PNG, JPEG, or WebP image.')
    from .geometry import CameraConfig
    from .reconstruction import image_to_scene,scene_to_mujoco
    from .perception import draw_detections,Detector
    from .driving import driving_observation,baseline_action
    with inference_lock:
        try:
            scene,result=image_to_scene(photo,CameraConfig(height_m=camera_height,pitch_deg=pitch,fovy_deg=fovy),scenario,road_width)
        except (OSError,FileNotFoundError) as exc:
            raise HTTPException(503,'Required model is missing or unavailable. Run the download-segmenter and train-vision setup commands. '+str(exc)[:180])
        folder=UPLOADS/uuid.uuid4().hex
        folder.mkdir()
        for name,array in [('input',result['rgb']),('source_semantic',result['semantic'])]:
            Image.fromarray(array).save(folder/f'{name}.png')
        with scene_to_mujoco(scene) as sim:
            # Set imported signal schedule to the manually supplied current state.
            sim.update(0 if red else 6,np.zeros(3))
            mapped_semantic=sim.render(semantic=True)
            detections,detector_ms=Detector().predict(mapped_semantic)
            Image.fromarray(mapped_semantic).save(folder/'semantic.png')
            Image.fromarray(draw_detections(mapped_semantic,detections)).save(folder/'detections.png')
            Image.fromarray(sim.render()).save(folder/'mapped.png')
            Image.fromarray(sim.render(camera='overhead')).save(folder/'overhead.png')
        obs=driving_observation(detections,CameraConfig(height_m=camera_height,pitch_deg=pitch,fovy_deg=fovy),speed,0,0,red,scenario)
        active=read_json(ROOT/'models/active_policy.json',{})
        policy_path=ROOT/active.get('checkpoint','models/ppo_driving.zip')
        if policy_path.exists():
            from stable_baselines3 import PPO
            policy=PPO.load(str(policy_path),device='cpu')
            if policy.observation_space.shape[0]==45:
                from .driving_v2 import augment_observation
                obs=augment_observation(obs,stopline_distance=23.)
            action=policy.predict(obs,deterministic=True)[0]
            policy_name=active.get('name','Trained PPO')
        else:
            action=baseline_action(obs);policy_name='Scripted fallback (PPO checkpoint missing)'
        decision={'policy':policy_name,'acceleration_action':float(action[0]),'steering_action':float(action[1]),
                  'acceleration_mps2':float(action[0]*(3 if action[0]>=0 else 6)),
                  'steering_degrees':float(action[1]*.45*180/np.pi),
                  'description':('Brake' if action[0]<-.15 else 'Accelerate' if action[0]>.15 else 'Coast')+
                                (' / steer left' if action[1]>.15 else ' / steer right' if action[1]<-.15 else ' / hold steering'),
                  'supplied_state':{'speed_mps':speed,'red_light':red,'lane_offset_m':0,'heading_error_rad':0},
                  'note':'One policy action using detections from the reconstructed MuJoCo semantic camera; lane and signal state are supplied.'}
        if active.get('observation_version')==2 and policy_path.exists():
            from .driving_v2 import steering_control
            longitudinal=float(np.clip(action[0],-.3,.3))
            next_speed=max(0.,speed+longitudinal*(3 if longitudinal>=0 else 6)*.15)
            angle,envelope=steering_control(action[1],next_speed,0.)
            decision.update(acceleration_mps2=longitudinal*(3 if longitudinal>=0 else 6),
                            steering_degrees=float(np.degrees(angle)),
                            requested_steering_degrees=float(action[1]*np.degrees(envelope)),
                            actuation='First-step slew limits and speed-dependent steering envelope applied; previous controls assumed zero.')
            decision['supplied_state'].update(mapped_stop_line_distance_m=23.,previous_requested_actions=[0.,0.],previous_actual_steering_deg=0.)
        output={'scene':scene,'detections':detections,'source_objects':result['source_objects'],'segments':result['segments'],
                'detection_input':'mapped_mujoco_semantic_camera',
                'runtime_ms':{'segmentation':result['segmentation_ms'],'visual_model':detector_ms},
                'decision':decision,'images':{name:f'/uploads/{folder.name}/{name}.png' for name in ['input','source_semantic','semantic','detections','mapped','overhead']}}
        save_json(folder/'result.json',output)
        output['download_url']=f'/uploads/{folder.name}/result.json'
        return output
