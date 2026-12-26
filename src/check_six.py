"""Cross-check extra test predictions and assemble six protocol rows per task."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from .verify_final import (OUT, TXT, IM, read, stats, file_hash, write_json,
                           check_reviews, check_images)


def check_extra():
    text, image = (read(OUT/f'extra_{key}.json') for key in ('reviews','images'))
    for data, key in [(text,'reviews'), (image,'images')]:
        assert data['script']==file_hash(Path(f'src/extra_{key}.py'))
        assert data['seed']==42 and data['epochs']==(6 if key=='reviews' else 24)
        assert all(len(v)==5 for v in data['cv'].values())
    assert text['full_sha256']==file_hash(TXT/'full.jsonl')
    for fold in (-1,0,1,2,3,4):
        assert text['splits'][str(fold)]==file_hash(TXT/f'split_{fold}.json')
    tp = pd.read_json(TXT/'extra_predictions.jsonl',lines=True)
    ref = pd.read_json(TXT/'predictions.jsonl',lines=True)
    assert tp[['source_id','sentiment']].equals(ref[['source_id','sentiment']])
    for key,n in [('small_all_joint',90450),('small_all_syn',90300)]:
        assert (TXT/(key+'.joblib')).is_file()
        assert all(m['train_rows']==n for m in [*text['cv'][key],text['test'][key]])
        for suffix,field in [('', 'macro_f1'),('_noisy','noisy_macro_f1')]:
            score = f1_score(tp.sentiment,tp[key+suffix],average='macro')
            assert abs(score-text['test'][key][field])<1e-9
    assert image['pretrained'] is False
    assert image['detector']==file_hash(Path('src/grid_detector.py'))
    assert image['splits']==file_hash(IM/'splits.json')
    ip = read(IM/'extra_predictions.json')
    assert ip['ids']==read(IM/'splits.json')['test']['eval']
    boxes = {r['id']:r['box'] for r in read(IM/'manifest.json')['rows']}
    y = np.array([boxes[i] for i in ip['ids']],dtype='f')
    for key,n in [('all_joint',3517),('all_syn',3350)]:
        assert (IM/(key+'.pt')).is_file()
        assert all(m['n_train']==n for m in [*image['cv'][key],image['test'][key]])
        item = ip['predictions'][key]
        for field,p in [('clean',item),('noisy',item['noisy'])]:
            b = np.array(p['box'],dtype='f')
            assert y.shape==b.shape==(2000,4) and b.min()>=0 and b.max()<=1
            inter = (np.minimum(y[:,2:],b[:,2:])-np.maximum(y[:,:2],b[:,:2])).clip(0).prod(1)
            union = sum((z[:,2:]-z[:,:2]).prod(1) for z in [y,b])-inter
            iou = inter/union
            np.testing.assert_allclose(iou,p['iou'],atol=1e-6)
            hits = np.cumsum(iou[np.argsort(-np.array(p['confidence']),kind='stable')]>=.5)
            pr = hits/np.arange(1,len(hits)+1)
            ap = np.mean([max(pr[hits/len(hits)>=t],default=0.) for t in np.linspace(0,1,101)])
            assert abs(ap-image['test'][key][field]['ap50'])<1e-7
    return text,image


def main():
    old_t,old_i = check_reviews(),check_images()
    t,i = check_extra()
    results = {}
    for kind,old,new,keys in [
        ('reviews',old_t,t,['small_base','small_manual','small_synthetic','small_all_joint','small_all_syn','full_base']),
        ('images',old_i,i,['base','manual','synthetic','all_joint','all_syn','full_base'])]:
        raw = read(OUT/(kind+'.json'))
        table = []
        for k in keys:
            if k in new['test']:
                m = new['test'][k]
                cv = stats([x['macro_f1'] if kind=='reviews' else x['clean']['ap50'] for x in new['cv'][k]])
            else:
                m = raw['test'][k]
                cv = old['cv'][k] if k in old['cv'] else read(OUT/'image_control.json')['summary']['base']
            if kind=='reviews':
                count,clean,noisy = m['train_rows'],m['macro_f1'],m['noisy_macro_f1']
            else:
                count,clean,noisy = m['n_train'],m['clean']['ap50'],m['noisy']['ap50']
            table.append(dict(key=k, train=count,clean=clean,noisy=noisy,cv=cv,fit_seconds=m['fit_seconds']))
            print(kind,k,count,round(clean,5),round(noisy,5),round(cv['mean'],5))
        results[kind] = table
    write_json(OUT/'six.json',results)


if __name__=='__main__':
    main()
