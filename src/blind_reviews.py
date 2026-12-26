"""Create independent review queues and compare two submitted Label Studio exports."""
import argparse
import csv
import json
import random
from pathlib import Path
from collections import Counter

ROOT=Path('data/annotation/reviews')
PROJECT=ROOT/'independent'
VALUES=('Отрицательный','Нейтральный','Положительный')


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(name,obj):
    PROJECT.mkdir(exist_ok=True,parents=True)
    (PROJECT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def tasks(extra=False):
    if extra:
        with (ROOT/'ozon_scibox_2026-12-23.csv').open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream, delimiter=';'))
        queue = {int(r['review_id']): dict(review_id=int(r['review_id']),
                 review_text=r['review_text'], rating_text=r['rating'] or 'нет оценки') for r in rows}
        if len(rows) != 20 or set(queue) != set(range(155,175)):
            raise ValueError('Expected IDs 155–174')
        return queue
    rows=load(ROOT/'ozon_snapshot.json')
    assert len(rows)==len({r['review_id'] for r in rows})==154
    return {r['review_id']:dict(review_id=r['review_id'],review_text=r['review_text'],
                                 rating_text=str(r['rating']) if r['rating'] else 'нет оценки') for r in rows}


def parse(path,source):
    result={}
    for item in load(path):
        info=item['data']
        key=int(info['review_id'])
        if key in result or info!=source[key]:
            raise ValueError(f'Unexpected task or repeated review {key}')
        done=[a for a in item['annotations'] if not a.get('was_cancelled') and a.get('result')]
        if len(done)!=1:
            raise ValueError(f'Cannot identify one submitted annotation for {key}')
        a=done[0]
        choices={x['from_name']:x['value']['choices'] for x in a['result'] if x['type']=='choices'}
        if choices.get('status')==['Недостаточно смысла']:
            label=None
        elif choices.get('status')==['Можно оценить'] and len(choices.get('sentiment',[]))==1 and choices['sentiment'][0] in VALUES:
            label=choices['sentiment'][0]
        else:
            raise ValueError(f'Unexpected selection for {key}')
        if not isinstance(a.get('lead_time'),(int,float)) or a['lead_time']<=0:
            raise ValueError(f'Missing annotation time for {key}')
        result[key]=dict(label=label,seconds=a['lead_time'])
    if result.keys()!=source.keys():
        raise ValueError('Missing review IDs')
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--compare',nargs=2,type=Path)
    parser.add_argument('--extra',action='store_true',help='Review the additional 20 texts')
    args=parser.parse_args()
    source=tasks(args.extra)
    prefix='extra_' if args.extra else ''
    if not args.compare:
        for letter,seed in [('A',42),('B',43)]:
            items=[{'data':d} for d in source.values()]
            random.Random(seed).shuffle(items)
            save(f'{prefix}blind_{letter}.json',items)
        return
    if args.compare[0].read_bytes()==args.compare[1].read_bytes():
        raise ValueError('Select two different exports')
    a,b=[parse(p,source) for p in args.compare]
    valid=[k for k in source if a[k]['label'] and b[k]['label']]
    n=len(valid)
    observed=sum(a[k]['label']==b[k]['label'] for k in valid)/n if n else None
    x,y=[Counter(side[k]['label'] for k in valid) for side in [a,b]]
    expected=sum(x[k]*y[k] for k in VALUES)/n**2 if n else 1
    save(prefix+'comparison.json',dict(comparable=n,agreement=observed,
        kappa=(observed-expected)/(1-expected) if expected<1 else None,
        reconcile=[k for k in source if k not in valid or a[k]['label']!=b[k]['label']],
        labels_A=a,labels_B=b))


if __name__=='__main__':
    main()
