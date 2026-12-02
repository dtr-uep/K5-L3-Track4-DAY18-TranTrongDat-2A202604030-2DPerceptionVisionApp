from pathlib import Path
import json
import random
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['car', 'person', 'traffic_light']
COLORS = {'background': (27, 38, 58), 'road': (70, 77, 90),
          'sidewalk': (125, 130, 140), 'building': (105, 85, 130),
          'car': (52, 150, 255), 'person': (255, 168, 50),
          'traffic_light': (240, 70, 110)}

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default

def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1)*max(0, y2-y1)
    aa = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    return inter/max(aa+bb-inter, 1e-9)
