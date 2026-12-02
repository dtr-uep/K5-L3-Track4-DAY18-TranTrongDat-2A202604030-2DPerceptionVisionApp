import io
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from src.common import ROOT, read_json, COLORS
from src.geometry import CameraConfig, box_to_geometry, detections_to_scene
from src.simulation import Simulation, make_scene

def test_ground_projection_recovers_known_footpoint():
    camera=CameraConfig()
    xyz=[20,-2,0]
    u,v=camera.project(xyz)
    estimate=box_to_geometry([u-5,v-15,u+5,v],'person',camera)
    assert estimate['geometry_valid']
    assert np.allclose(estimate['position_ego_m'],xyz,atol=.002)

def test_horizon_does_not_create_infinite_distance():
    result=box_to_geometry([100,0,110,10],'person',CameraConfig())
    assert not result['geometry_valid']
    assert result['position_ego_m'] is None

def test_signal_geometry_is_explicitly_a_prior():
    result=box_to_geometry([170,40,175,55],'traffic_light',CameraConfig())
    assert 'assumed' in result['geometry_source']

def test_dataset_source_groups_do_not_leak():
    manifest=read_json(ROOT/'data/generated/manifest.json')
    if not manifest:
        pytest.skip('Generate dataset to check episode isolation')
    groups={}
    for row in manifest:
        assert groups.setdefault(row['episode'],row['split'])==row['split']
    assert set(groups.values())=={'train','val','test'}

def test_mujoco_renders_instances_and_jointed_people():
    scene=make_scene('street',140)
    with Simulation(scene) as sim:
        image,labels=sim.render(semantic=True,annotations=True)
        assert image.shape==(192,320,3)
        assert sim.model.njnt>0
        for obj in labels:
            x1,y1,x2,y2=obj['bbox_xyxy']
            assert 0<=x1<x2<=320 and 0<=y1<y2<=192
            assert np.any(np.all(image[y1:y2,x1:x2]==COLORS[obj['class']],axis=-1))
        overhead=sim.render(camera='overhead')
        assert overhead.std()>10

def test_imported_empty_scene_still_renders():
    scene=detections_to_scene([],CameraConfig())
    with Simulation(scene) as sim:
        assert sim.render().shape==(192,320,3)

def test_imported_nearby_person_is_not_clipped_by_long_road_extent():
    scene=detections_to_scene([],CameraConfig())
    scene['objects']=[{'id':'near_person','class':'person','position_ego_m':[2.224,.637,0.],
                       'dimensions_m':[.5,.4,1.8],'speed':0.}]
    with Simulation(scene) as sim:
        assert np.isclose(sim.model.vis.map.znear*sim.model.stat.extent,.1)
        image,labels=sim.render(semantic=True,annotations=True)
        assert any(obj['id']=='near_person' and obj['visible_pixels']>=8 for obj in labels)
        assert np.any(np.all(image==COLORS['person'],axis=-1))

def test_episode_recording_preserves_outcome(tmp_path,monkeypatch):
    if not (ROOT/'models/shape_detector.pt').exists():
        pytest.skip('Train visual model first')
    from src import driving
    original=driving.EpisodeRecorder
    monkeypatch.setattr(driving,'EpisodeRecorder',lambda name,metadata,folder:original(name,metadata,tmp_path))
    # Recorder paths are normally relative to the repo; use a repo-local test dir instead.
    monkeypatch.setattr(driving,'ROOT',tmp_path)
    env=driving.DrivingEnv(scenario='highway',record=True,max_steps=2)
    try:
        obs,_=env.reset(seed=88001)
        assert obs.shape==(41,)
        _,_,done,truncated,_=env.step(np.zeros(2))
        _,_,done,truncated,_=env.step(np.zeros(2))
        assert done or truncated
    finally:
        env.close()
    logs=[p for p in tmp_path.glob('*.json') if not p.name.endswith('.steps.json')]
    assert logs and read_json(logs[0])['outcome']=='timeout'
    assert logs[0].with_suffix('.mp4').stat().st_size>1000

def test_local_api_rejects_invalid_uploads():
    from src.app import app
    with TestClient(app) as client:
        assert client.get('/').status_code==200
        assert client.get('/api/status').status_code==200
        response=client.post('/api/reconstruct',files={'image':('bad.png',b'not an image','image/png')})
        assert response.status_code==422
        buffer=io.BytesIO();Image.new('RGB',(16,16)).save(buffer,format='PNG')
        response=client.post('/api/reconstruct',files={'image':('ok.png',buffer.getvalue(),'image/png')},data={'camera_height':-1})
        assert response.status_code==422

def test_new_experiment_preserves_final_evidence(tmp_path,monkeypatch):
    from src import experiment
    for folder in ['src','web','tests']:
        (tmp_path/folder).mkdir()
        (tmp_path/folder/'sample.txt').write_text('source')
    (tmp_path/'REPORT.md').write_text('frozen result')
    (tmp_path/'models').mkdir()
    (tmp_path/'models/final.pt').write_bytes(b'checkpoint')
    monkeypatch.setattr(experiment,'ROOT',tmp_path)
    target=experiment.create('next_run')
    assert (target/'src/sample.txt').exists()
    assert not (target/'models').exists()
    assert (tmp_path/'REPORT.md').read_text()=='frozen result'
    with pytest.raises(FileExistsError):experiment.create('next_run')
    with pytest.raises(ValueError):experiment.create('../escape')

def test_image_lab_detects_only_after_mujoco_mapping(tmp_path,monkeypatch):
    if not (ROOT/'models/shape_detector.pt').exists():
        pytest.skip('Train visual model first')
    from src import app as app_module,reconstruction,perception
    photo=np.full((192,320,3),(17,21,24),np.uint8)
    source=np.full((192,320,3),COLORS['background'],np.uint8)
    source[90:110,130:160]=COLORS['car']
    monkeypatch.setattr(reconstruction,'segment_photo',lambda image:(photo,source,[],0.))
    monkeypatch.setattr(app_module,'UPLOADS',tmp_path)
    seen=[]
    original=perception.Detector.predict
    def capture(self,image,*args,**kwargs):
        seen.append(image.copy())
        return original(self,image,*args,**kwargs)
    monkeypatch.setattr(perception.Detector,'predict',capture)
    buffer=io.BytesIO();Image.fromarray(photo).save(buffer,format='PNG')
    with TestClient(app_module.app) as client:
        response=client.post('/api/reconstruct',files={'image':('photo.png',buffer.getvalue(),'image/png')})
    assert response.status_code==200,response.text
    result=response.json()
    assert result['detection_input']=='mapped_mujoco_semantic_camera'
    folder=next(tmp_path.iterdir())
    mapped=np.asarray(Image.open(folder/'semantic.png'))
    assert len(seen)==1 and np.array_equal(seen[0],mapped)
    assert not np.array_equal(seen[0],source)
    assert np.array_equal(np.asarray(Image.open(folder/'input.png')),photo)
