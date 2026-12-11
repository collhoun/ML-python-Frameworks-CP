"""Measure visual distance and plot reproducible projections of enrichment sources."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer

from review_experiments import prepare


OUT = Path('reports/experiments')
FIG = OUT / 'figures'
LABELS = ('RuReviews / KAIST', 'Ручное пополнение', 'Синтетика')
COLORS = ('#3667a4', '#ad672b', '#36815f')


def umap_figure(groups, name):
    from umap import UMAP

    fit = UMAP(n_neighbors=15, min_dist=.15, random_state=42, n_jobs=1).fit_transform(np.concatenate(groups))
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout='constrained')
    start = 0
    for data, title, color in zip(groups, LABELS, COLORS):
        points = fit[start:start+len(data)]; start += len(data)
        ax.scatter(*points.T, color=color, s=19, alpha=.72, label=title)
    ax.set_xlabel('UMAP 1'); ax.set_ylabel('UMAP 2')
    ax.legend(loc='best', frameon=False)
    fig.savefig(FIG / f'{name}.png', dpi=170)
    plt.close(fig)


def fid(a, b):
    # The nonzero covariance-product square-root eigenvalues are the
    # singular values of the cross-product of centered sample matrices.
    mean_gap = np.sum((a.mean(axis=0) - b.mean(axis=0))**2)
    x = (a - a.mean(axis=0)) / np.sqrt(len(a) - 1)
    y = (b - b.mean(axis=0)) / np.sqrt(len(b) - 1)
    return max(0.0, float(mean_gap + np.sum(x*x) + np.sum(y*y) - 2*np.linalg.svd(x @ y.T, compute_uv=False).sum()))


def text_quality():
    real, human, synth, _ = prepare()
    train_names = set(json.loads(Path('data/text_splits.json').read_text())['real_pool'])
    real = [row for row in real if row[0] in train_names]
    rng = np.random.default_rng(42)
    groups = [[records[i][1] for i in rng.choice(len(records), 120, replace=False)] for records in (real, human, synth)]
    x = HashingVectorizer(n_features=2**16, analyzer='char', ngram_range=(3, 4)).transform(sum(groups, []))
    features = TruncatedSVD(40, random_state=42).fit_transform(x)
    umap_figure(np.split(features, 3), 'text_umap')


def image_quality(count=256):
    import torch
    from pytorch_fid.inception import InceptionV3
    from barcode_experiments import ARCHIVE, assemble

    torch.set_num_threads(4)
    device = torch.device('cpu')
    model = InceptionV3([3]).eval().to(device)
    rng = np.random.default_rng(42)
    rows, _, _ = assemble()
    raw = [r for r in rows if r['part'] == 'train']
    fake = [r for r in rows if r['part'] == 'synthetic']
    hand = [r for r in rows if r['part'] == 'manual']
    reference, second = np.split(rng.choice(len(raw), 2 * count, replace=False), 2)
    refer, other = [raw[i] for i in reference], [raw[i] for i in second]
    syn = [fake[i] for i in rng.choice(len(fake), count, replace=False)]

    def vectors(records, archive):
        features = []
        for start in range(0, len(records), 16):
            batch = []
            for row in records[start:start+16]:
                source = row.get('file') or BytesIO(archive.read('barcode_bb/' + row['id']))
                with Image.open(source) as raw_image:
                    oriented = ImageOps.exif_transpose(raw_image) if row['part'] == 'manual' else raw_image
                    image = oriented.convert('RGB').resize((299, 299), Image.Resampling.BILINEAR)
                    batch.append(np.asarray(image, dtype=np.float32) / 255)
            arr = torch.from_numpy(np.array(batch)).permute(0, 3, 1, 2).to(device)
            with torch.inference_mode():
                features.append(model(arr)[0].flatten(1).cpu().numpy().astype(np.float64))
        return np.concatenate(features)

    with ZipFile(ARCHIVE) as archive:
        a = vectors(refer, archive); print('FID real reference complete', flush=True)
        b = vectors(other, archive); print('FID real control complete', flush=True)
        c = vectors(syn, archive); print('FID synthetic complete', flush=True)
        k = min(120, len(hand))
        h = vectors([hand[i] for i in rng.choice(len(hand), k, replace=False)], archive)
    result = {'samples_per_group': count, 'feature_dimensions': 2048, 'reference_vs_synthetic': fid(a, c),
              'reference_vs_real_control': fid(a, b), 'reference_ids': [r['id'] for r in refer],
              'real_control_ids': [r['id'] for r in other], 'synthetic_ids': [r['id'] for r in syn]}
    (OUT / 'fid.json').write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if not k.endswith('_ids')}, flush=True)
    umap_figure([a[:len(h)], h, c[:len(h)]], 'image_umap')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modality', choices=('text', 'image'))
    args = parser.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    (text_quality if args.modality == 'text' else image_quality)()
