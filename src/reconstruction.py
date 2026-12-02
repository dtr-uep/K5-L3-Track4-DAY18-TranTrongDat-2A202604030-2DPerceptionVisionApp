"""Frozen Mask2Former preprocessing and real-image -> primitive MuJoCo mapping."""
import os
os.environ.setdefault('HF_HOME', str(__import__('pathlib').Path(__file__).resolve().parents[1]/'.cache/huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
import time
import numpy as np
from PIL import Image, ImageOps
import torch
from .common import ROOT, COLORS
from .geometry import CameraConfig, detections_to_scene
from .simulation import Simulation

MODEL_ID='facebook/mask2former-swin-tiny-cityscapes-panoptic'
MODEL_REVISION='9118379c4bbadaf4ac7aa3607c897dcb9952c890'
CACHE_DIR=ROOT/'.cache/huggingface/hub'
_segmenter=None

def load_segmenter(download=False):
    global _segmenter
    if _segmenter is None:
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        processor=AutoImageProcessor.from_pretrained(MODEL_ID,revision=MODEL_REVISION,local_files_only=not download,cache_dir=CACHE_DIR,use_fast=False)
        model=Mask2FormerForUniversalSegmentation.from_pretrained(MODEL_ID,revision=MODEL_REVISION,local_files_only=not download,cache_dir=CACHE_DIR).eval()
        _segmenter=(processor,model)
    return _segmenter

@torch.inference_mode()
def segment_photo(image):
    start=time.perf_counter()
    processor,model=load_segmenter()
    image=ImageOps.fit(image.convert('RGB'),(320,192),method=Image.Resampling.LANCZOS)
    inputs=processor(images=image,return_tensors='pt',size={'shortest_edge':384,'longest_edge':640})
    outputs=model(**inputs)
    result=processor.post_process_panoptic_segmentation(outputs,target_sizes=[(192,320)])[0]
    ids=result['segmentation'].cpu().numpy()
    semantic=np.full((192,320,3),COLORS['background'],np.uint8)
    segments=[]
    for segment in result['segments_info']:
        name=model.config.id2label[segment['label_id']].lower()
        target={'truck':'car','bus':'car','rider':'person'}.get(name,name.replace(' ','_'))
        if target in COLORS:
            semantic[ids==segment['id']]=COLORS[target]
        segments.append({'label':name,'score':float(segment.get('score',0)),
                         'pixels':int(np.sum(ids==segment['id']))})
    return np.asarray(image),semantic,segments,(time.perf_counter()-start)*1000

def image_to_scene(image,camera_config=None,scenario='street',road_width=7.2):
    from .perception import proposals
    rgb,semantic,segments,segmentation_ms=segment_photo(image)
    # Frozen segmenter classes initialize the world. ShapeNet is run later,
    # exclusively on the reconstructed MuJoCo semantic camera, as in training.
    detections=[]
    for box,binary in proposals(semantic):
        x1,y1,x2,y2=box
        pixels=semantic[y1:y2,x1:x2][binary>0]
        cls=next(c for c in ['car','person','traffic_light'] if np.all(pixels[0]==COLORS[c]))
        detections.append({'class':cls,'bbox_xyxy':box,'source':'frozen_segmenter'})
    camera=camera_config or CameraConfig()
    # Current semantic representation uses a fixed, center-cropped 320x192 image.
    camera.width,camera.height=320,192
    scene=detections_to_scene(detections,camera,scenario,road_width)
    return scene,{'rgb':rgb,'semantic':semantic,'segments':segments,'source_objects':detections,
                  'segmentation_ms':segmentation_ms}

def scene_to_mujoco(scene):
    return Simulation(scene)
