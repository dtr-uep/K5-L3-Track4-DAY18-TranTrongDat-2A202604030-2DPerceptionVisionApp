"""MuJoCo rendering + articulated actors; vehicle motion uses a kinematic bicycle model."""
import math
from dataclasses import asdict
import numpy as np
import mujoco
from .common import COLORS
from .geometry import CameraConfig

def make_scene(scenario='street', seed=0):
    rng = np.random.default_rng(seed)
    objects = []
    street = scenario == 'street'
    for i in range(5 if street else 3):
        objects.append({'id': f'car_{i}', 'class': 'car',
                        'position_ego_m': [float(rng.uniform(13, 80)), float(rng.choice([-1.8, 1.8])+rng.normal(0, .15)), 0.],
                        'dimensions_m': [float(rng.uniform(1.5, 2)), float(rng.uniform(3.5, 4.8)), float(rng.uniform(1.2, 1.7))],
                        'speed': float(rng.uniform(1, 4) if street else rng.uniform(10, 17))})
    for i in range(7 if street else 1):
        objects.append({'id': f'person_{i}', 'class': 'person',
                        'position_ego_m': [float(rng.uniform(14, 65)), float(rng.uniform(-5, 5)), 0.],
                        'dimensions_m': [.5, .4, float(rng.uniform(1.45, 1.9))],
                        'speed': float(rng.uniform(.3, .9))*float(rng.choice([-1, 1]))})
    if street:
        objects.append({'id': 'signal_0', 'class': 'traffic_light',
                        'position_ego_m': [float(rng.uniform(28, 45)), -3.5, 3.8],
                        'dimensions_m': [.35, .3, .65], 'speed': 0.})
    return {'scenario': scenario, 'seed': seed, 'camera': asdict(CameraConfig()),
            'road_width': 7.2, 'objects': objects, 'assumptions': []}

def _box(name, pos, size, rgba, extra=''):
    return f'<geom name="{name}" type="box" pos="{pos}" size="{size}" rgba="{rgba}" {extra}/>'

class Simulation:
    def __init__(self, scene=None, width=320, height=192):
        self.scene = scene or make_scene()
        self.width, self.height = width, height
        self.camera = CameraConfig(**self.scene.get('camera', {}))
        self.camera.width, self.camera.height = width, height
        self.actor_classes = {}
        self.actor_geom_names = {}
        self._renderer = None
        self._build()
        self.update(0, np.zeros(3))

    def _build(self):
        road = self.scene['road_width']/2
        rng = np.random.default_rng(self.scene.get('seed', 0))
        p = math.radians(self.camera.pitch_deg)
        world = ['<light pos="10 -10 30" dir="0 0 -1" diffuse=".8 .8 .8"/>',
                 '<geom name="ground" type="plane" pos="0 0 -.08" size="250 150 .1" rgba=".22 .35 .26 1"/>',
                 _box('road', '85 0 -.02', f'145 {road} .02', '.18 .21 .26 1')]
        for side in [-1, 1]:
            world.append(_box(f'sidewalk{side}', f'85 {side*(road+1)} .06', '145 1 .07', '.48 .51 .55 1'))
            world.append(_box(f'edge{side}', f'85 {side*(road-.1)} .005', '145 .055 .008', '.95 .95 .8 1'))
            if self.scene['scenario'] == 'street':
                for j in range(14):
                    x = -12+j*15
                    h = float(rng.uniform(3, 12))
                    y = side*(road+5)
                    shade = rng.uniform(.25, .6, 3)
                    rgba = ' '.join(map(str, [*shade, 1]))
                    world.append(_box(f'building_{side}_{j}', f'{x} {y} {h/2}', f'5 2 {h/2}', rgba))
                    for level in range(1, int(h/2)):
                        for dx in [-3, 0, 3]:
                            world.append(_box(f'window_{side}_{j}_{level}_{dx}',
                                              f'{x+dx} {y-side*2.02} {level*2}', '.6 .025 .55', '.44 .72 .85 1'))
            else:
                world.append(_box(f'barrier{side}', f'85 {side*(road+1.6)} .45', '145 .12 .45', '.6 .65 .7 1'))
        for j in range(60):
            world.append(_box(f'lane{j}', f'{-25+j*5} 0 .008', '1.4 .05 .008', '.95 .95 .83 1'))
        if self.scene['scenario'] == 'street':
            for j in range(9):
                world.append(_box(f'crossing{j}', f'25 {-3.2+j*.8} .01', '1.6 .2 .008', '.92 .94 .95 1'))
            world.append(_box('stop_line', '23 0 .012', '.08 3.5 .01', '.96 .96 .96 1'))
        ego = ['<body name="ego" mocap="true">',
               f'<camera name="driver" pos="0 0 {self.camera.height_m}" xyaxes="0 -1 0 {math.sin(p)} 0 {math.cos(p)}" fovy="{self.camera.fovy_deg}"/>',
               '<camera name="overhead" pos="16 0 43" xyaxes="0 -1 0 1 0 0" fovy="63"/>',
               _box('ego_body', '0 0 .45', '2 .85 .35', '.1 .8 .65 1'),
               _box('ego_cabin', '-.3 0 1', '.9 .7 .3', '.15 .25 .3 1'), '</body>']
        world.extend(ego)
        for obj in self.scene['objects']:
            name, cls = obj['id'], obj['class']
            self.actor_classes[name] = cls
            w, length, h = obj['dimensions_m']
            w, length, h = max(.2, w), max(.2, length), max(.4, h)
            pieces = [f'<body name="{name}" mocap="true">']
            geoms = []
            if cls == 'car':
                w, length, h = np.clip(w, 1, 2.5), np.clip(length, 2.5, 6), np.clip(h, 1, 2)
                tint = rng.uniform(.15, .85, 3)
                color = ' '.join(map(str, [*tint, 1]))
                pieces += [_box(name+'_body', f'0 0 {h*.3}', f'{length/2} {w/2} {h*.23}', color),
                           _box(name+'_roof', f'-.2 0 {h*.72}', f'{length*.26} {w*.42} {h*.25}', '.18 .32 .42 1')]
                geoms += [name+'_body', name+'_roof']
                for end in [-1, 1]:
                    for side in [-1, 1]:
                        gn = f'{name}_wheel{end}_{side}'
                        pieces.append(f'<geom name="{gn}" type="cylinder" pos="{end*length*.32} {side*w*.49} .28" size=".28 .12" euler="90 0 0" rgba=".08 .09 .11 1"/>')
                        geoms.append(gn)
            elif cls == 'person':
                s = float(np.clip(h/1.7, .8, 1.2))
                pieces += [f'<geom name="{name}_torso" type="capsule" fromto="0 0 {s*.8} 0 0 {s*1.35}" size="{s*.17}" rgba=".9 .5 .2 1"/>',
                           f'<geom name="{name}_head" type="sphere" pos="0 0 {s*1.58}" size="{s*.13}" rgba=".8 .65 .5 1"/>']
                geoms += [name+'_torso', name+'_head']
                for side in [-1, 1]:
                    for limb, z, limb_len, y in [('leg', .82, .68, .11), ('arm', 1.3, .48, .25)]:
                        gn = f'{name}_{limb}{side}'
                        pieces.append(f'<body pos="0 {side*y*s} {z*s}"><joint name="{gn}_joint" type="hinge" axis="0 1 0" limited="true" range="-45 45"/><geom name="{gn}" type="capsule" fromto="0 0 0 0 0 {-limb_len*s}" size="{s*.065}" rgba=".25 .35 .5 1" mass=".1"/></body>')
                        geoms.append(gn)
            elif cls == 'traffic_light':
                # Position is the bottom of the housing. Pole is context, not detection mask.
                z = obj['position_ego_m'][2]
                pieces.append(f'<geom name="{name}_pole" type="cylinder" pos="0 0 {-z/2}" size=".06 {max(z/2,.1)}" rgba=".3 .35 .4 1"/>')
                pieces.append(_box(name+'_housing', '0 0 .325', '.16 .18 .325', '.1 .12 .14 1'))
                geoms.append(name+'_housing')
                for i in range(3):
                    gn = f'{name}_bulb{i}'
                    pieces.append(f'<geom name="{gn}" type="sphere" pos="-.18 0 {.52-i*.2}" size=".075" rgba=".15 .15 .15 1"/>')
                    geoms.append(gn)
            pieces.append('</body>')
            world.extend(pieces)
            self.actor_geom_names[name] = geoms
        xml = '<mujoco><compiler angle="degree"/><option timestep=".02" gravity="0 0 0"/><visual><global offwidth="960" offheight="600"/><headlight ambient=".5 .5 .5"/><rgba haze=".15 .2 .3 1"/></visual><worldbody>'+''.join(world)+'</worldbody></mujoco>'
        self.model = mujoco.MjModel.from_xml_string(xml)
        # Imported scenes may contain nearby actors. MuJoCo's default plane is
        # relative to world extent (~3.3 m here), so use their metric setting.
        # Leave the original synthetic training/evaluation renderer unchanged.
        if 'camera_near_plane_m' in self.scene:
            self.model.vis.map.znear = self.scene['camera_near_plane_m'] / self.model.stat.extent
        self.data = mujoco.MjData(self.model)
        self.geom_actor = {}
        for actor, names in self.actor_geom_names.items():
            for name in names:
                self.geom_actor[self.model.geom(name).id] = actor
        self.geom_colors = np.zeros((self.model.ngeom,3),np.uint8)
        for g in range(self.model.ngeom):
            name=self.model.geom(g).name
            cls=self.actor_classes.get(self.geom_actor.get(g,''))
            if cls is None:
                cls='building' if name.startswith(('building','window')) else 'road' if name=='road' or name.startswith(('lane','edge','crossing','stop_line')) else 'sidewalk' if name.startswith('sidewalk') else 'background'
            self.geom_colors[g]=COLORS[cls]

    def update(self, t, ego):
        self.t = t
        self.ego = np.asarray(ego, dtype=float)
        for name, xyz, heading in [('ego', [ego[0], ego[1], 0], ego[2])]:
            mid = self.model.body(name).mocapid[0]
            self.data.mocap_pos[mid] = xyz
            self.data.mocap_quat[mid] = [math.cos(heading/2), 0, 0, math.sin(heading/2)]
        self.actor_positions = {}
        for obj in self.scene['objects']:
            xyz = np.array(obj['position_ego_m'], dtype=float)
            if obj['class'] == 'car':
                xyz[0] += obj.get('speed', 0)*t
            elif obj['class'] == 'person':
                xyz[1] += obj.get('speed', 0)*t
            self.actor_positions[obj['id']] = xyz
            mid = self.model.body(obj['id']).mocapid[0]
            self.data.mocap_pos[mid] = xyz
            if obj['class'] == 'person':
                for side in [-1, 1]:
                    for limb in ['leg', 'arm']:
                        joint = self.model.joint(f"{obj['id']}_{limb}{side}_joint")
                        self.data.qpos[joint.qposadr[0]] = side*.4*math.sin(t*5)*(1 if limb == 'leg' else -1)
            elif obj['class'] == 'traffic_light':
                red = (int(t/6)%2 == 0)
                for i in range(3):
                    self.model.geom(f"{obj['id']}_bulb{i}").rgba[:] = ([1, .04, .04, 1] if red and i == 0 else [.04, 1, .15, 1] if not red and i == 2 else [.12, .12, .12, 1])
        self.data.time = t
        mujoco.mj_forward(self.model, self.data)

    def _get_renderer(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        return self._renderer

    def render(self, camera='driver', semantic=False, annotations=False):
        renderer = self._get_renderer()
        renderer.update_scene(self.data, camera=camera)
        if not semantic and not annotations:
            return renderer.render().copy()
        renderer.enable_segmentation_rendering()
        seg = renderer.render().copy()
        renderer.disable_segmentation_rendering()
        geomids = np.where(seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[:, :, 0], -1)
        image = np.full((self.height, self.width, 3), COLORS['background'], np.uint8)
        valid=geomids>=0
        image[valid]=self.geom_colors[geomids[valid]]
        if not annotations:
            return image
        labels = []
        for actor, cls in self.actor_classes.items():
            ids = [g for g, a in self.geom_actor.items() if a == actor]
            ys, xs = np.where(np.isin(geomids, ids))
            if len(xs) < 8:
                continue
            xyz = self.actor_positions[actor]-np.array([self.ego[0], self.ego[1], 0])
            c, s = math.cos(self.ego[2]), math.sin(self.ego[2])
            relative = [c*xyz[0]+s*xyz[1], -s*xyz[0]+c*xyz[1], xyz[2]]
            labels.append({'id': actor, 'class': cls, 'bbox_xyxy': [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)],
                           'position_ego_m': relative, 'visible_pixels': int(len(xs))})
        return (image, labels) if annotations else image

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
