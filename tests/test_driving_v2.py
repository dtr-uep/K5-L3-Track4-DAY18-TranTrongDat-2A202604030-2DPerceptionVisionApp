import numpy as np
from src.driving_v2 import progress_reward,steering_control,augment_observation

def reward(progress=0,speed=0,target=5,lane=0,heading=0,steer=0,change=0,**events):
    return progress_reward(progress,speed,target,5,lane,heading,steer,change,np.zeros(2),**events)[0]

def test_forward_progress_beats_unnecessary_idling():
    assert reward(progress=.75,speed=5)>reward(progress=0,speed=0)
    assert reward(progress=1.,speed=5)>reward(progress=.1,speed=5)

def test_required_stop_is_not_penalized_as_unnecessary_idling():
    assert reward(speed=0,target=0)>reward(speed=0,target=5)

def test_leaving_lane_or_crashing_does_not_pay_for_short_progress():
    assert reward(progress=2.,speed=10,outside=True)<-50
    assert reward(progress=2.,speed=10,collision=True)<-90
    assert reward(progress=2.,speed=10,red_cross=True)<-70

def test_steering_wobble_and_lane_error_reduce_reward():
    stable=reward(progress=.75,speed=5)
    assert reward(progress=.75,speed=5,lane=1.0)<stable
    assert reward(progress=.75,speed=5,heading=.3)<stable
    assert reward(progress=.75,speed=5,steer=.1,change=.05)<stable

def test_steering_envelope_limits_high_speed_lateral_acceleration():
    import math
    angle,envelope=steering_control(1.,20.,0.)
    assert abs(angle)<=.6*.15
    assert 20**2/2.7*abs(math.tan(angle))<=3.+1e-8
    assert envelope<.45

def test_extended_observation_keeps_legacy_inputs_and_history():
    base=np.arange(41,dtype=np.float32)/41
    obs=augment_observation(base,[.2,-.3],.09,10)
    assert obs.shape==(45,)
    assert np.allclose(obs[:41],base)
    assert np.allclose(obs[41:],[.2,-.3,.2,.2])

def test_fast_semantic_render_matches_annotation_render():
    from src.simulation import Simulation,make_scene
    with Simulation(make_scene('street',180070)) as sim:
        image=sim.render(semantic=True)
        annotated,labels=sim.render(semantic=True,annotations=True)
        assert np.array_equal(image,annotated)
        assert labels

def test_final_driving_test_requires_finished_training(tmp_path,monkeypatch):
    import pytest
    from src import retrain
    monkeypatch.setattr(retrain,'RUN',tmp_path)
    with pytest.raises(RuntimeError,match='Finish training'):
        retrain.test()
    (tmp_path/'test.json').write_text('{}')
    with pytest.raises(RuntimeError,match='already recorded'):
        retrain.test()
