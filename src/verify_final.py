"""Check the two saved experiments, without fitting models. Run python -m src.verify_final."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean, median, stdev
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from .rureviews_data import file_hash, normalize, write_json, CLASSES

OUT = Path('reports/final')
IM = Path('data/final/images')
TXT = Path('data/final/text')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def rows(path):
    with path.open(encoding='utf8') as f:
        return list(map(json.loads,f))


def stats(scores):
    avg, sd = mean(scores), stdev(scores)
    radius = 2.776445105*sd/len(scores)**.5
    return dict(mean=avg,sd=sd,descriptive_t95=[avg-radius,avg+radius])


def check_agreement(path, source_ids):
    """Compare the two columns from revision 582 before filtering or reconciliation."""
    pairs = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(pairs.columns) != ['review_id', 'annotator_1', 'annotator_2']:
        raise ValueError(f'Unexpected columns in {path}')
    ids = 'ozon-' + pairs.review_id.str.zfill(3)
    if not ids.is_unique or set(ids) != set(source_ids):
        raise ValueError('Expected one pair of labels per original Ozon review')
    a, b = pairs.annotator_1, pairs.annotator_2
    if not (a.isin(CLASSES) & b.isin(CLASSES)).all():
        raise ValueError('Missing or unknown sentiment in pre-agreement labels')
    return dict(matrix=confusion_matrix(a, b, labels=CLASSES).tolist(),
                agreement=float((a == b).mean()),
                kappa=float(cohen_kappa_score(a, b, labels=CLASSES)))


def check_reviews():
    t = read(OUT/'reviews.json')
    assert t['complete'] and t['script']==file_hash(Path('src/final_reviews.py'))
    assert t['generator']==file_hash(Path('src/review_generation.py'))
    for f,key in [('split.csv','split'),('ozon_annotated.jsonl','manual'),('rureviews_mix.zip','archive')]:
        assert file_hash(TXT/f)==t['provenance'][key+'_sha256']
    assert t['full_sha256']==file_hash(TXT/'full.jsonl')
    original = pd.read_csv(TXT/'split.csv',keep_default_na=False)
    assert len(original)==84640 and original.normalized.is_unique
    hand = {x['source_id']:x for x in rows(TXT/'ozon_annotated.jsonl')}
    accepted = set(hand)-{r['source_id'] for r in t['provenance']['manual_excluded']}
    texts = set(original.normalized)
    unseen = [normalize(hand[k]['review']) for k in accepted]
    assert len(set(unseen))==len(accepted)==150 and '' not in unseen and texts.isdisjoint(unseen)
    texts.update(unseen)
    with ZipFile(TXT/'rureviews_mix.zip') as z, z.open('synthetic_reviews.jsonl') as f:
        old = {x['synthetic_id']:x for x in map(json.loads,f)}
    for fold in range(-1,5):
        ids = read(TXT/f'split_{fold}.json')
        pool = set(original.loc[(original.fold>=0)&(original.fold!=fold),'source_id'])
        assert set(ids['pool'])==pool and set(ids['valid'])==set(original.loc[original.fold==fold,'source_id'])
        assert len(set(ids['small']))==300 and set(ids['small'])<=pool and accepted==set(ids['manual'])
        for size,n in [('small',150),('full',90000)]:
            parents = pool if size=='full' else set(ids['small'])
            sources = ids['inherited_'+size]
            assert all(old[i]['source_id'] in parents for i in sources)
            methods = t['generation'][str(fold)][size]['methods']
            assert sum(methods.values())==n and sum(methods.get(k,0) for k in ('synonym','back_translation'))<=n/4
            assert Counter(old[i]['method'] for i in sources)==Counter({k:v for k,v in methods.items() if k!='trigram'})
            if fold!=-1:
                continue
            data = rows(TXT/(size+'.jsonl'))
            norm = [normalize(x['review']) for x in data]
            assert len(data)==len(set(norm))==n and texts.isdisjoint(norm)
            assert all(x==old[x['synthetic_id']] if x['method']!='trigram' else not x['source_id'] for x in data)
            assert Counter(x['method'] for x in data)==methods
            counts = Counter(x['sentiment'] for x in data)
            assert counts==(dict.fromkeys(CLASSES,30000) if size=='full' else t['provenance']['manual_by_class'])
            if size=='full':
                check = read(OUT/'trigram_audit.json')
                sample = random.Random(check['seed']).sample([x for x in data if x['method']=='trigram'],30)
                matches = sum(x['sentiment']==v for x,v in zip(sample,check['ratings'],strict=True))
                audit = dict(n=len(sample),matches=matches,natural=len(check['natural_positions_1based']),
                             ids=[x['synthetic_id'] for x in sample])
    preds = pd.read_json(TXT/'predictions.jsonl',lines=True)
    ref = original[original.fold==-1].set_index('source_id').sentiment
    assert len(preds)==preds.source_id.nunique()==len(ref) and (preds.source_id.map(ref)==preds.sentiment).all()
    for case,v in t['test'].items():
        assert len(t['cv'][case])==5 and (TXT/(case+'.joblib')).is_file()
        for suffix,key in [('', 'macro_f1'),('_noisy','noisy_macro_f1')]:
            assert abs(f1_score(preds.sentiment,preds[case+suffix],average='macro')-v[key])<1e-9
    agreement = check_agreement(TXT/'ozon_before_agreement.csv', hand)
    return dict(trigram_audit=audit, **agreement,
                cv={k:stats([v['macro_f1'] for v in group]) for k,group in t['cv'].items()})


def check_images():
    result = read(OUT/'images.json')
    assert result['complete'] and result['pretrained'] is False
    assert result['script_sha256']==file_hash(Path('src/grid_detector.py'))
    assert result['manifest_sha256']==file_hash(IM/'manifest.json')
    m = read(IM/'manifest.json')
    assert file_hash(IM/'pixels.npy')==m['pixels_sha256']
    pixels = np.load(IM/'pixels.npy',mmap_mode='r',allow_pickle=False)
    by_id = {r['id']:r for r in m['rows']}
    assert len(by_id)==len(set(x['sha256'] for x in m['rows']))==6557
    assert Counter(x['part'] for x in m['rows'])==dict(manual=167,synthetic=3200,train=1190,test=2000)
    for img,r in zip(pixels,m['rows'],strict=True):
        assert hashlib.sha256(img.tobytes()).hexdigest()==r['sha256']
        a,b,c,d = r['box']
        assert 0<=a<c<=1 and 0<=b<d<=1
    folds = read(IM/'splits.json')
    covered = []
    for fold,s in folds.items():
        test = fold=='test'
        if not test:
            covered.extend(s['eval'])
        assert all(by_id[i]['part']==('test' if test else 'train') for i in s['eval'])
        excluded = {by_id[i]['group'] for i in s['eval']}
        tr = s['train']
        for case,indices in tr.items():
            assert len(indices)==len(set(indices))
            assert all(by_id[i]['part']!='test' and by_id[i]['group'] not in excluded for i in indices)
            summary = result['test'][case] if test else result['cv'][case][int(fold)-1]
            assert summary['n_train']==len(indices) and summary['n_eval']==len(s['eval'])
        assert set(tr['manual']) & set(tr['synthetic'])==set(tr['base'])
        assert set(tr['manual']) | set(tr['synthetic'])==set(tr['joint'])
    assert len(set(covered))==len(covered)==1190
    data = read(IM/'predictions.json')
    assert data['ids']==folds['test']['eval'] and len(set(data['ids']))==2000
    truth = np.array([by_id[k]['box'] for k in data['ids']],dtype='f')
    for name,item in data['predictions'].items():
        assert (IM/(name+'.pt')).is_file()
        for cond,record in [('clean',item),('noisy',item['noisy'])]:
            y = np.array(record['box'],dtype='f')
            assert np.isfinite(y).all() and y.min()>=0 and y.max()<=1
            inter = (np.minimum(y[:,2:],truth[:,2:])-np.maximum(y[:,:2],truth[:,:2])).clip(0).prod(1)
            union = sum((z[:,2:]-z[:,:2]).prod(1) for z in [truth,y])-inter
            iou = inter/union
            np.testing.assert_allclose(iou,record['iou'],atol=1e-6)
            ranked = iou[np.argsort(-np.array(record['confidence']),kind='stable')]
            hits = np.cumsum(ranked>=.5)
            pr = hits/np.arange(1,len(hits)+1)
            ap = mean(max(pr[hits/len(hits)>=x],default=0.) for x in np.linspace(0,1,101))
            assert abs(ap-result['test'][name][cond]['ap50'])<1e-7
    control = read(OUT/'image_control.json')
    assert control['training_script']==result['script_sha256']
    assert control['split_hash']==file_hash(IM/'splits.json')
    assert control['script']==file_hash(Path('src/grid_control.py'))
    assert len(control['folds'])==5
    for fold,counts in control['folds'].items():
        assert counts['validation']==len(folds[fold]['eval'])
        assert counts['base']+counts['validation']==1190
        assert counts['expanded']==counts['base']+3200
    for variant,scores in control['ap50'].items():
        assert len(scores)==5 and all(0<=v<=1 for v in scores)
        assert stats(scores)==control['summary'][variant]
    agree = m['annotations']
    valid = [r['iou'] for r in agree if r['iou'] is not None]
    return dict(pairs=len(agree),mean_iou=mean(valid),median_iou=median(valid),matched_75=sum(x>=.75 for x in valid),
                time=[median(r[key] for r in agree) for key in ['time1','time2']],
                cv={k:stats([v['clean']['ap50'] for v in group]) for k,group in result['cv'].items()})


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to enable integrity checks')
    report = dict(images=check_images(),reviews=check_reviews())
    write_json(OUT/'checks.json',report)
    print('OK. Verified 6 image and 8 review test variants, clean and noisy. Five folds checked.')
