import csv
import hashlib
import time
import numpy as np
import torch
from PIL import Image
from torch.utils.data import TensorDataset, DataLoader
from .common import ROOT, CLASSES, iou, read_json, save_json, seed_all
from .dataset import DATA
from .perception import ShapeNet, Detector, proposals, proposal_features, draw_detections

def _samples(split):
    shapes, metas, targets = [], [], []
    for row in read_json(DATA/'manifest.json', []):
        if row['split'] != split:
            continue
        image = np.asarray(Image.open(DATA/row['image']).convert('RGB'))
        labels = read_json(DATA/row['labels'])
        for box, binary in proposals(image):
            if not labels:
                continue
            scores = [iou(box,l['bbox_xyxy']) for l in labels]
            j = int(np.argmax(scores))
            if scores[j] < .25:
                continue
            shape, meta = proposal_features(box,binary,(image.shape[1],image.shape[0]))
            shapes.append(shape); metas.append(meta); targets.append(CLASSES.index(labels[j]['class']))
    if not targets:
        raise RuntimeError(f'No {split} samples; generate dataset first.')
    return TensorDataset(torch.from_numpy(np.stack(shapes)),torch.from_numpy(np.stack(metas)),torch.tensor(targets))

def _match(predictions, labels, threshold=.5):
    used = set()
    matched = []
    tp = 0
    for pred in sorted(predictions,key=lambda d:-d['confidence']):
        candidates = [(iou(pred['bbox_xyxy'],target['bbox_xyxy']), j) for j,target in enumerate(labels)
                      if j not in used and target['class']==pred['class']]
        overlap,j = max(candidates,default=(0,-1))
        ok = overlap>=threshold
        if ok:
            used.add(j); tp+=1
        matched.append((pred, ok, overlap, labels[j] if ok else None))
    return tp,len(predictions)-tp,len(labels)-tp,matched,used

def evaluate(detector, split='val', errors=False):
    from .geometry import CameraConfig, box_to_geometry
    tp=fp=fn=0
    overlaps=[]; latencies=[]; geometry=[]; saved=[]
    per_class={c:{'tp':0,'fp':0,'fn':0} for c in CLASSES}
    ranked={c:[] for c in CLASSES}
    gt_count={c:0 for c in CLASSES}
    confusion=np.zeros((3,3),int)
    rows=[r for r in read_json(DATA/'manifest.json',[]) if r['split']==split]
    for row in rows:
        image=np.asarray(Image.open(DATA/row['image']).convert('RGB'))
        labels=read_json(DATA/row['labels'])
        preds,ms=detector.predict(image)
        a,b,c,matches,used=_match(preds,labels)
        tp+=a;fp+=b;fn+=c;latencies.append(ms)
        for target in labels:
            gt_count[target['class']]+=1
        for pred,ok,overlap,target in matches:
            per_class[pred['class']]['tp' if ok else 'fp']+=1
            ranked[pred['class']].append((pred['confidence'],int(ok)))
            # Confusion is class-only for boxes that overlap an annotation.
            nearest=max(labels,key=lambda l:iou(pred['bbox_xyxy'],l['bbox_xyxy']),default=None)
            if nearest and iou(pred['bbox_xyxy'],nearest['bbox_xyxy'])>=.5:
                confusion[CLASSES.index(nearest['class']),CLASSES.index(pred['class'])]+=1
            if ok:
                overlaps.append(overlap)
                if target['class'] in ['car','person']:
                    geo=box_to_geometry(pred['bbox_xyxy'],pred['class'],CameraConfig())
                    if geo['geometry_valid']:
                        error=float(np.linalg.norm(np.array(geo['position_ego_m'][:2])-np.array(target['position_ego_m'][:2])))
                        geometry.append(error)
        for j,target in enumerate(labels):
            if j not in used:
                per_class[target['class']]['fn']+=1
        if errors and (b or c) and len(saved)<6:
            path=ROOT/f'docs/errors/error-{len(saved)+1}.png'
            path.parent.mkdir(parents=True,exist_ok=True)
            left=draw_detections(image,labels)
            right=draw_detections(image,preds)
            Image.fromarray(np.concatenate([left,right],axis=1)).save(path)
            saved.append({'image':row['image'],'artifact':str(path.relative_to(ROOT)).replace('\\','/'),
                          'false_positives':b,'false_negatives':c,
                          'ground_truth':labels,'predictions':preds})
    precision=tp/max(tp+fp,1);recall=tp/max(tp+fn,1)
    aps={}
    for cls in CLASSES:
        values=sorted(ranked[cls],reverse=True)
        if not gt_count[cls]:
            aps[cls]=None;continue
        correct=np.cumsum([v for _,v in values])
        ps=correct/np.arange(1,len(values)+1) if values else np.array([])
        rs=correct/gt_count[cls]
        aps[cls]=float(np.mean([max(ps[rs>=r],default=0) for r in np.linspace(0,1,101)]))
    report={'split':split,'images':len(rows),'objects':tp+fn,'tp':tp,'fp':fp,'fn':fn,
            'precision_at_iou50':precision,'recall_at_iou50':recall,
            'f1_at_iou50':2*precision*recall/max(precision+recall,1e-9),
            'mean_matched_iou':float(np.mean(overlaps)) if overlaps else None,
            'AP50_above_operating_threshold':aps,
            'mAP50_above_operating_threshold':float(np.mean([x for x in aps.values() if x is not None])),
            'per_class':per_class,'confusion_rows_true_cols_predicted':confusion.tolist(),
            'inference_ms_median':float(np.median(latencies)), 'inference_ms_p95':float(np.percentile(latencies,95)),
            'ground_mapping_xy_mae_m':float(np.mean(geometry)) if geometry else None,
            'ground_mapping_matched_objects':len(geometry),
            'threshold':detector.threshold,'errors':saved,
            'notes':['AP is truncated at operating confidence; not COCO mAP50-95.',
                     'Geometry is evaluated only on matched cars/people, using visible box footpoint; positions are approximate.',
                     'Synthetic test only; real-photo transfer is not quantitatively validated.']}
    return report

def train(epochs=20, batch_size=128):
    seed_all(42)
    torch.set_num_threads(4)
    train_set,val_set=_samples('train'),_samples('val')
    train_loader=DataLoader(train_set,batch_size=batch_size,shuffle=True)
    val_loader=DataLoader(val_set,batch_size=batch_size)
    model=ShapeNet()
    optimizer=torch.optim.Adam(model.parameters(),lr=.002)
    weights=torch.bincount(train_set.tensors[2],minlength=3).float().clamp_min(1)
    criterion=torch.nn.CrossEntropyLoss(weight=weights.sum()/weights)
    best=float('inf')
    logs=[]
    checkpoint=ROOT/'models/shape_detector.pt'
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    for epoch in range(epochs):
        model.train();train_loss=0
        for images,meta,targets in train_loader:
            optimizer.zero_grad();loss=criterion(model(images,meta),targets)
            loss.backward();optimizer.step();train_loss+=float(loss.detach())*len(targets)
        model.eval();val_loss=0;correct=0
        with torch.inference_mode():
            for images,meta,targets in val_loader:
                logits=model(images,meta)
                val_loss+=float(criterion(logits,targets))*len(targets)
                correct+=int((logits.argmax(-1)==targets).sum())
        val_loss/=len(val_set)
        logs.append({'epoch':epoch+1,'train_loss':train_loss/len(train_set),
                     'val_loss':val_loss,'val_proposal_accuracy':correct/len(val_set)})
        if val_loss<best:
            best=val_loss
            torch.save({'state_dict':model.state_dict(),'epoch':epoch+1},checkpoint)
        print(logs[-1],flush=True)
    with (ROOT/'docs/train-log.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=logs[0].keys());writer.writeheader();writer.writerows(logs)
    # Choose threshold on val only. Test remains unopened until evaluate-test command.
    candidates=[]
    detector=Detector(threshold=.35)
    for threshold in [.35,.5,.65,.8]:
        detector.threshold=threshold
        measured=evaluate(detector,'val')
        candidates.append({'threshold':threshold,'f1':measured['f1_at_iou50']})
    chosen=max(candidates,key=lambda r:r['f1'])
    save_json(ROOT/'models/vision_config.json',{'threshold':chosen['threshold'],'selection':'highest validation F1; ties prefer lower threshold',
              'candidates':candidates,'epochs':epochs,'seed':42,'train_proposals':len(train_set),
              'val_proposals':len(val_set),'seconds':time.perf_counter()-start,
              'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'architecture':'ShapeNet CNN trained from scratch on binary segmentation proposal crops and box proportions'})
    save_json(ROOT/'docs/vision-validation.json',evaluate(Detector(),'val'))

def test():
    if (ROOT/'docs/test-metrics.json').exists():
        raise RuntimeError('Final test already recorded. Preserve it; regenerate a genuinely fresh held-out split before new development.')
    measured=evaluate(Detector(),'test',errors=True)
    measured['checkpoint_sha256']=hashlib.sha256((ROOT/'models/shape_detector.pt').read_bytes()).hexdigest()
    save_json(ROOT/'docs/test-metrics.json',measured)
    (ROOT/'docs/test-metrics.txt').write_text(str(measured),encoding='utf-8')
    print(measured,flush=True)
