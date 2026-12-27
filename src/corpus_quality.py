"""Сравнение изображений по FID и проекция признаков на плоскость"""

import argparse
from contextlib import nullcontext
import hashlib
from importlib.metadata import version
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

OUT = Path('reports/experiments')
FIG = OUT / 'figures'
COLORS = ('#3667a4', '#ad672b', '#36815f')


def umap_figure(groups, name, reference_label):
    from umap import UMAP

    fit = UMAP(n_neighbors=15, min_dist=.15, random_state=42, n_jobs=1).fit_transform(np.concatenate(groups))
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout='constrained')
    start = 0
    labels = (reference_label, 'Ручное пополнение', 'Синтетика')
    for data, title, color in zip(groups, labels, COLORS):
        points = fit[start:start+len(data)]
        start += len(data)
        ax.scatter(*points.T, color=color, s=19, alpha=.72, label=title)
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.legend(loc='best', frameon=False)
    fig.savefig(FIG / f'{name}.png', dpi=170)
    plt.close(fig)


def fid(a, b):
    # Ненулевые собственные значения корня из произведения ковариаций
    # равны сингулярным значениям перекрёстного произведения центрированных матриц
    mean_gap = np.sum((a.mean(axis=0) - b.mean(axis=0))**2)
    x = (a - a.mean(axis=0)) / np.sqrt(len(a) - 1)
    y = (b - b.mean(axis=0)) / np.sqrt(len(b) - 1)
    return max(0.0, float(mean_gap + np.sum(x*x) + np.sum(y*y) - 2*np.linalg.svd(x @ y.T, compute_uv=False).sum()))


def text_quality():
    from review_experiments import prepare

    real, human, synth, _ = prepare()
    train_names = set(json.loads(Path('data/text_splits.json').read_text())['real_pool'])
    real = [row for row in real if row[0] in train_names]
    rng = np.random.default_rng(42)
    groups = [[records[i][1] for i in rng.choice(len(records), 120, replace=False)] for records in (real, human, synth)]
    x = HashingVectorizer(n_features=2**16, analyzer='char', ngram_range=(3, 4)).transform(sum(groups, []))
    features = TruncatedSVD(40, random_state=42).fit_transform(x)
    umap_figure(np.split(features, 3), 'text_umap', 'RuReviews')


def image_quality(count=256):
    import torch
    from pytorch_fid.inception import InceptionV3
    from barcode_experiments import ARCHIVE, DATA, assemble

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
                source = row.get('file')
                if source is None:
                    source = (BytesIO(archive.read('barcode_bb/' + row['id'])) if archive is not None
                              else DATA / 'barcode_bb' / row['id'])
                with Image.open(source) as raw_image:
                    oriented = ImageOps.exif_transpose(raw_image) if row['part'] == 'manual' else raw_image
                    image = oriented.convert('RGB').resize((299, 299), Image.Resampling.BILINEAR)
                    batch.append(np.asarray(image, dtype=np.float32) / 255)
            arr = torch.from_numpy(np.array(batch)).permute(0, 3, 1, 2).to(device)
            with torch.inference_mode():
                features.append(model(arr)[0].flatten(1).cpu().numpy().astype(np.float64))
        return np.concatenate(features)

    hand_sample = [hand[i] for i in rng.choice(len(hand), min(120, len(hand)), replace=False)]
    with (ZipFile(ARCHIVE) if ARCHIVE.exists() else nullcontext(None)) as archive:
        a = vectors(refer, archive)
        print('FID real reference complete', flush=True)
        b = vectors(other, archive)
        print('FID real control complete', flush=True)
        c = vectors(syn, archive)
        print('FID synthetic complete', flush=True)
        h = vectors(hand_sample, archive)
    weights = Path(torch.hub.get_dir()) / 'checkpoints/pt_inception-2015-12-05-6726825d.pth'
    with weights.open('rb') as stream:
        weights_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = {'seed': 42, 'samples_per_group': count, 'feature_dimensions': 2048,
              'feature_model': 'pytorch-fid InceptionV3 pool3', 'weights_sha256': weights_hash,
              'versions': {p: version(p) for p in ('pytorch-fid', 'torch', 'torchvision', 'numpy', 'pillow', 'umap-learn')},
              'preprocessing': 'RGB 299x299 bilinear; same preprocessing for every group',
              'reference_vs_synthetic': fid(a, c), 'reference_vs_real_control': fid(a, b),
              'reference_ids': [r['id'] for r in refer], 'real_control_ids': [r['id'] for r in other],
              'synthetic_ids': [r['id'] for r in syn], 'umap_samples_per_group': len(h),
              'umap_manual_ids': [r['id'] for r in hand_sample]}
    (OUT / 'fid.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print({k: v for k, v in result.items() if not k.endswith('_ids')}, flush=True)
    umap_figure([a[:len(h)], h, c[:len(h)]], 'image_umap', 'Исходные фото')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modality', choices=('text', 'image'))
    args = parser.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    (text_quality if args.modality == 'text' else image_quality)()
