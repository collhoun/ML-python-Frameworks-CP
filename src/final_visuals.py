"""Figures and distribution checks. No fitting on the classifier's test labels."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path('reports/final')
FIG = OUT/'figures'
DATA = Path('data/final')
FIG.mkdir(exist_ok=True,parents=True)
COLORS = ['#294760','#00857C','#CB7332','#795398']
LABELS = ['База','Ручные','Синтетика','Обе добавки']


def save(fig, name):
    fig.savefig(FIG/(name+'.png'),dpi=180,facecolor='white',bbox_inches='tight')
    plt.close(fig)


def quality():
    import corpus_quality as q
    q.OUT,q.FIG=OUT,FIG
    q.image_quality()


def curves():
    for dataset in ('images','reviews'):
        result=json.loads((OUT/(dataset+'.json')).read_text())
        fig, ax = plt.subplots(figsize=(7.2,3.55),layout='constrained')
        for i,suffix in enumerate(['base','manual','synthetic','joint']):
            folds=result['cv'][('small_' if dataset=='reviews' else '')+suffix]
            series=np.array([[r['macro_f1'] for r in f['curve']] if dataset=='reviews'
                             else f['train_loss'] for f in folds])
            epochs=np.arange(1,len(series[0])+1)
            avg,sd=series.mean(0),series.std(0,ddof=1)
            ax.plot(epochs,avg,color=COLORS[i],label=LABELS[i],lw=2)
            ax.fill_between(epochs,avg-sd,avg+sd,color=COLORS[i],alpha=.09)
        ax.set_xlabel('Эпоха')
        ax.set_ylabel('Macro-F1 на проверке' if dataset=='reviews' else 'Ошибка на обучении')
        ax.grid(axis='y',alpha=.24)
        ax.legend(frameon=False,ncol=2,fontsize=9)
        save(fig,dataset+'_curve')


def projection():
    import pandas as pd
    from sklearn.manifold import TSNE
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.decomposition import TruncatedSVD
    root=DATA/'text'
    base=pd.read_csv(root/'split.csv',keep_default_na=False)
    real=base[base['fold']>=0]
    log=json.loads((root/'split_-1.json').read_text())
    manual=pd.read_json(root/'ozon_annotated.jsonl',lines=True)
    synthetic=pd.read_json(root/'full.jsonl',lines=True)
    groups=[real,manual[manual.source_id.isin(log['manual'])],synthetic]
    selected=[f.groupby('sentiment').sample(n=30,random_state=42) for f in groups]
    points=pd.concat(selected,ignore_index=True)
    features=HashingVectorizer(analyzer='char',ngram_range=(3,4),n_features=2**17).transform(points.review)
    reduced=TruncatedSVD(n_components=40,random_state=42).fit_transform(features)
    coords=TSNE(perplexity=25,random_state=42).fit_transform(reduced)
    fig,ax=plt.subplots(figsize=(7.2,4.35),layout='constrained')
    for i,title in enumerate(['RuReviews','Ozon','Синтетика']):
        xy=coords[90*i:90*(i+1)]
        ax.scatter(*xy.T,s=24,alpha=.72,c=COLORS[i],label=title)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.13))
    save(fig,'reviews_tsne')


def detection():
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    root=DATA/'images'
    meta=json.loads((root/'manifest.json').read_text())
    rows={r['id']:(i,r) for i,r in enumerate(meta['rows'])}
    data=json.loads((root/'predictions.json').read_text())
    pred=data['predictions']['full_synthetic']
    pix=np.load(root/'pixels.npy',mmap_mode='r')
    order=np.argsort(pred['iou'])
    fig,axes=plt.subplots(1,3,figsize=(7.5,3.4),layout='constrained')
    for ax,quantile in zip(axes,[.15,.5,.85]):
        i=order[int(len(order)*quantile)]
        k,r=rows[data['ids'][i]]
        ax.imshow(pix[k],cmap='gray',vmin=0,vmax=255,extent=(0,1,1,0))
        for box,color,style in [(r['box'],'#00F0C4','-'),(pred['box'][i],'#FF972C','--')]:
            x1,y1,x2,y2=box
            ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,lw=2,edgecolor=color,ls=style))
        ax.set_title(f"IoU = {pred['iou'][i]:.2f}".replace('.',','))
        ax.axis('off')
    fig.legend(handles=[Line2D([0],[0],color='#008D7A',lw=2,label='Эталон'),
                        Line2D([0],[0],color='#DD7517',ls='--',lw=2,label='Прогноз')],
               loc='lower center',ncol=2,frameon=False)
    save(fig,'examples')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('what',choices=['fid','curves','detection','projection'])
    option=p.parse_args().what
    dict(fid=quality,curves=curves,detection=detection,projection=projection)[option]()
