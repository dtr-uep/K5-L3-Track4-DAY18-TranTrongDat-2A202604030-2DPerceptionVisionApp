"""Learned silhouette classifier on segmentation proposals (not an RGB detector)."""
import time
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label, find_objects
import torch
from torch import nn
from .common import ROOT, COLORS, CLASSES, read_json

def proposals(image):
    result = []
    image = np.asarray(image)
    # Color only establishes connected components. Class is deliberately discarded.
    for color in [COLORS[c] for c in CLASSES]:
        mask = np.all(image == color, axis=-1)
        components, n = label(mask)
        for idx, region in enumerate(find_objects(components), 1):
            if region is None:
                continue
            ys, xs = region
            binary = (components[region] == idx).astype(np.uint8)*255
            if np.count_nonzero(binary) < 8:
                continue
            box = [xs.start, ys.start, xs.stop, ys.stop]
            result.append((box, binary))
    return result

def proposal_features(box, binary, image_size):
    w, h = image_size
    x1,y1,x2,y2 = box
    # Letterbox preserves shape. No semantic color reaches the learned model.
    crop = Image.fromarray(binary).convert('L')
    crop.thumbnail((28,28))
    padded = Image.new('L', (32,32))
    padded.paste(crop, ((32-crop.width)//2, (32-crop.height)//2))
    shape = np.asarray(padded, dtype=np.float32)[None]/255
    meta = np.array([(x2-x1)/w, (y2-y1)/h, (x1+x2)/(2*w), (y1+y2)/(2*h)], np.float32)
    return shape, meta

class ShapeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4,4)), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(16*4*4+4, 48), nn.ReLU(), nn.Linear(48, 3))

    def forward(self, image, meta):
        return self.head(torch.cat([self.features(image), meta], dim=-1))

class Detector:
    def __init__(self, checkpoint=None, threshold=None):
        path = ROOT/'models/shape_detector.pt' if checkpoint is None else checkpoint
        if not path.exists():
            raise FileNotFoundError('Visual model missing. Run python -m src.pipeline train-vision first.')
        self.model = ShapeNet().eval()
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state['state_dict'])
        self.threshold = float(threshold if threshold is not None else read_json(ROOT/'models/vision_config.json', {}).get('threshold', .5))

    @torch.inference_mode()
    def predict(self, image, threshold=None):
        start = time.perf_counter()
        candidates = proposals(image)
        if not candidates:
            return [], (time.perf_counter()-start)*1000
        features = [proposal_features(box, binary, (image.shape[1], image.shape[0])) for box,binary in candidates]
        shapes = torch.from_numpy(np.stack([a for a,b in features]))
        metas = torch.from_numpy(np.stack([b for a,b in features]))
        probabilities = self.model(shapes, metas).softmax(-1).numpy()
        detections = []
        for (box, binary), probs in zip(candidates, probabilities):
            idx = int(probs.argmax())
            confidence = float(probs[idx])
            if confidence >= (self.threshold if threshold is None else threshold):
                detections.append({'class': CLASSES[idx], 'confidence': confidence,
                                   'bbox_xyxy': list(map(int, box))})
        return detections, (time.perf_counter()-start)*1000

def draw_detections(image, detections):
    image = Image.fromarray(np.asarray(image).astype(np.uint8)).convert('RGB')
    draw = ImageDraw.Draw(image)
    for obj in detections:
        box = obj['bbox_xyxy']
        color = COLORS.get(obj['class'], (255,255,255))
        draw.rectangle(box, outline=color, width=2)
        text = f"{obj['class']} {obj.get('confidence', 1):.2f}"
        y = max(0, box[1]-12)
        draw.rectangle([box[0], y, box[0]+len(text)*6+3, y+12], fill=(8,15,25))
        draw.text((box[0]+1,y), text, fill=color)
    return np.asarray(image)
