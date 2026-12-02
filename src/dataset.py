import numpy as np
from PIL import Image
from .common import ROOT, save_json, read_json
from .simulation import Simulation, make_scene

DATA = ROOT/'data/generated'

def generate(episodes=40, frames=8, seed_offset=0):
    if not 2<=episodes<=800 or not 1<=frames<=100:
        raise ValueError('Use 2–800 training episodes and 1–100 frames per episode.')
    manifest = []
    # Source episode determines split before any frame is generated.
    for split, count, base in [('train', episodes, 1000), ('val', max(6, episodes//5), 2000), ('test', max(6, episodes//5), 3000)]:
        for episode in range(count):
            seed = base+episode+seed_offset
            scenario = 'street' if episode%2 == 0 else 'highway'
            scene = make_scene(scenario, seed)
            with Simulation(scene) as sim:
                for frame in range(frames):
                    t = frame*.4
                    rng = np.random.default_rng(seed*100+frame)
                    sim.update(t, np.array([t*(3 if scenario == 'street' else 10), rng.uniform(-.6,.6), rng.uniform(-.05,.05)]))
                    image, labels = sim.render(semantic=True, annotations=True)
                    stem = f'{split}/{seed}_{frame}'
                    path = DATA/(stem+'.png')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(image).save(path)
                    save_json(DATA/(stem+'.json'), labels)
                    manifest.append({'image': stem+'.png', 'labels': stem+'.json', 'split': split,
                                     'episode': seed, 'frame': frame, 'scenario': scenario})
            print(f'Generated {split} episode {episode+1}/{count}', flush=True)
    save_json(DATA/'manifest.json', manifest)
    save_json(ROOT/'docs/data-card.json', {'source': 'Original procedural MuJoCo scenes authored in this repository',
              'image_count': len(manifest), 'episodes': len(set(x['episode'] for x in manifest)),
              'counts': {s: sum(x['split']==s for x in manifest) for s in ['train','val','test']},
              'labels': 'Visible MuJoCo geometry segmentation -> per-actor boxes; minimum 8 pixels.',
              'split': 'Disjoint episode seeds assigned before rendering; no real photos in training.',
              'seed_offset': seed_offset,
              'test_label_human_review': 'PENDING: inspect all test images and their labels before final evaluation.',
              'license': 'Original generated assets; no downloaded dataset. Model licenses are separate.'})
    return manifest
