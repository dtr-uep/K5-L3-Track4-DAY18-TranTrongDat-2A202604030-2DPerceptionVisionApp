"""Approximate calibrated flat-ground mapping; no claim of monocular metric truth."""
from dataclasses import dataclass, asdict
import math
import numpy as np

@dataclass
class CameraConfig:
    width: int = 320
    height: int = 192
    height_m: float = 1.5
    pitch_deg: float = 5.0
    fovy_deg: float = 58.0

    @property
    def focal(self):
        return self.height/(2*math.tan(math.radians(self.fovy_deg)/2))

    def ray(self, u, v):
        # Forward x, left y, up z; positive pitch looks down.
        p = math.radians(self.pitch_deg)
        down = (v-self.height/2)/self.focal
        return np.array([math.cos(p)-down*math.sin(p),
                         -(u-self.width/2)/self.focal,
                         -math.sin(p)-down*math.cos(p)])

    def project(self, xyz):
        x, y, z = xyz
        z -= self.height_m
        p = math.radians(self.pitch_deg)
        depth = x*math.cos(p)-z*math.sin(p)
        down = -x*math.sin(p)-z*math.cos(p)
        if depth <= 0:
            return None
        return [self.width/2-self.focal*y/depth,
                self.height/2+self.focal*down/depth]

def box_to_geometry(box, class_name, camera: CameraConfig):
    x1, y1, x2, y2 = map(float, box)
    u, v = (x1+x2)/2, y2
    ray = camera.ray(u, v)
    source = 'ground_plane'
    if class_name == 'traffic_light':
        # Prior on signal housing height, not on pole length.
        distance = camera.focal*0.65/max(y2-y1, 2)
        ray = camera.ray(u, (y1+y2)/2)
        xyz = np.array([0., 0., camera.height_m])+ray*(distance/max(ray[0], .01))
        source = 'assumed_signal_housing_height_0.65m'
    else:
        if ray[2] >= -0.005 or ray[0] <= 0:
            return {'geometry_valid': False, 'geometry_source': 'above_ground_horizon',
                    'position_ego_m': None, 'dimensions_m': None}
        xyz = np.array([0., 0., camera.height_m])+ray*(-camera.height_m/ray[2])
    valid = bool(0.5 < xyz[0] < 100 and abs(xyz[1]) < 40 and -1 < xyz[2] < 15)
    width = (x2-x1)*xyz[0]/camera.focal
    height = (y2-y1)*xyz[0]/camera.focal
    dims = [float(max(.1, width)), 4.2 if class_name == 'car' else .5, float(max(.1, height))]
    return {'geometry_valid': valid, 'geometry_source': source,
            'position_ego_m': [round(float(n), 3) for n in xyz],
            'dimensions_m': dims, 'uncertainty': 'unvalidated scale; occlusion and camera error affect placement'}

def detections_to_scene(detections, camera, scenario='street', road_width=7.2):
    objects = []
    for i, det in enumerate(detections):
        geo = box_to_geometry(det['bbox_xyxy'], det['class'], camera)
        if geo['geometry_valid']:
            objects.append(dict(det, **geo, id=f'imported_{i}', speed=0.0))
    return {'scenario': scenario, 'seed': 0, 'camera': asdict(camera),
            'camera_near_plane_m': .1,
            'road_width': float(road_width), 'objects': objects,
            'assumptions': ['Flat road; configured camera calibration; template lanes/buildings.',
                            'One image has no measured velocity or future traffic-light schedule.',
                            'Traffic-light state must be specified separately.']}
