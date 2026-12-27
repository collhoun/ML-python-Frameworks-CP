"""Подготовка кадров и проверка детектора одного штрихкода на снимке"""

from collections import defaultdict
from contextlib import nullcontext
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import platform
from time import perf_counter
from zipfile import ZipFile

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass  # для готового архива JPEG достаточно, HEIC нужен только для исходных фото
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


DATA = Path('data')
OUT = Path('reports/experiments')
EDA = Path('docs/eda_barcodes/tables')
ARCHIVE = DATA / 'sources/barcode_bb.zip'
MANUAL = DATA / 'annotation/barcodes'
SYNTH = DATA / 'synthetic/barcodes/full_3200'
SEED = 42
SIZE = 160
STEPS = 45


def tsv(name):
    with (EDA / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def iou(boxes, truth):
    area = np.prod(np.maximum(0, boxes[..., 2:] - boxes[..., :2]), axis=-1)
    target = np.prod(np.maximum(0, truth[..., 2:] - truth[..., :2]), axis=-1)
    overlap = np.prod(np.maximum(0, np.minimum(boxes[..., 2:], truth[..., 2:]) - np.maximum(boxes[..., :2], truth[..., :2])), axis=-1)
    return overlap / np.maximum(area + target - overlap, 1e-9)


def manual_boxes(person):
    file = MANUAL / f'exports/annotator_{person}/barcodes_annotator_{person}.json'
    data = json.loads(file.read_text())
    output = {}
    for row in data:
        name = row['data']['image']
        match = re.search(r'new_barcode_(\d+)\.', name)
        annotations = [a for a in row['annotations'] if not a.get('was_cancelled') and a.get('result')]
        if not match or len(annotations) != 1:
            raise ValueError(f'Unresolved manual task: {name}')
        annotation = annotations[0]
        boxes = []
        for r in annotation['result']:
            v = r['value']
            if v['rectanglelabels'] != ['barcode'] or v['rotation'] or r['image_rotation']:
                raise ValueError(f'Unexpected label or rotation: {name}')
            boxes.append([v['x'], v['y'], v['x'] + v['width'], v['y'] + v['height']])
        r = annotation['result'][0]
        index = int(match[1])
        assert index not in output
        output[index] = (np.array(boxes) * .01, (r['original_width'], r['original_height']), annotation.get('lead_time'))
    return output


def assemble():
    images = {row['image_id']: row for row in tsv('images.tsv')}
    rects = {row['image_id']: row for row in tsv('objects.tsv')}
    split_groups = {name: name for name in images}

    def group(item):
        while split_groups[item] != item:
            item = split_groups[item]
        return item

    for key in ('name_base', 'pixel_sha256'):
        first = {}
        for name, row in images.items():
            previous = first.setdefault(row[key], name)
            split_groups[group(name)] = group(previous)
    for row in tsv('similar_pairs.tsv'):
        a, b = row['image_a'], row['image_b']
        split_groups[group(a)] = group(b)

    held_groups = {group(name) for name in images if name.startswith('single_test/')}
    seen = set()
    real = []
    excluded = defaultdict(int)
    for name in sorted(images, key=lambda name: (not name.startswith('single_test/'), name)):
        row = images[name]
        box = rects[name]
        part = 'test' if row['folder'] == 'single_test' else 'train'
        if row['pixel_sha256'] in seen:
            excluded['exact_pixel_duplicate'] += 1
            continue
        if part == 'train' and group(name) in held_groups:
            excluded['train_linked_to_test'] += 1
            continue
        seen.add(row['pixel_sha256'])
        coords = [float(box[k]) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
        size = [int(row['width']), int(row['height'])]
        real.append({'id': name, 'group': group(name), 'part': part, 'box': np.array(coords) / (size * 2)})

    photos = {int(p.stem.rsplit('_', 1)[1]): p for p in (MANUAL / 'images').iterdir() if p.stem.startswith('new_barcode_')}
    a, b = manual_boxes(1), manual_boxes(2)
    # Номер в имени файла может отличаться у одного и того же снимка
    # При расхождении номеров сверяем содержимое обоих файлов
    if a.keys() - b.keys() == {123} and b.keys() - a.keys() == {124}:
        if 123 in photos and 124 in photos and sha256(photos[123].read_bytes()).digest() == sha256(photos[124].read_bytes()).digest():
            b[123] = b.pop(124)
    excluded['manual_only_annotator_1'] = len(a.keys() - b.keys())
    excluded['manual_only_annotator_2'] = len(b.keys() - a.keys())
    h, agreement = [], []
    manual_seen = {row['pixel_sha256'] for row in images.values()}
    for index in sorted(a.keys() & b.keys()):
        first, dims, t1 = a[index]
        second, dims2, t2 = b[index]
        compatible = abs(dims[0] / dims[1] - dims2[0] / dims2[1]) < .01
        single_pair = compatible and len(first) == len(second) == 1
        overlap = float(iou(first[0], second[0])) if single_pair else None
        agreement.append({'id': index, 'iou': overlap, 'boxes1': len(first), 'boxes2': len(second),
                          'compatible_aspect': compatible, 'time1': t1, 'time2': t2})
        if single_pair and overlap is not None and overlap >= 0.5:
            if index not in photos:
                raise FileNotFoundError(f'Missing agreed manual photo {index}')
            with Image.open(photos[index]) as source:
                photo = ImageOps.exif_transpose(source).convert('RGB')
                if abs(photo.width / photo.height - dims[0] / dims[1]) >= .01:
                    excluded['manual_photo_aspect_mismatch'] += 1
                    continue
                digest = sha256(f'{photo.width}x{photo.height}:RGB:'.encode())
                digest.update(photo.tobytes())
                pixel_hash = digest.hexdigest()
            if pixel_hash in manual_seen:
                excluded['manual_exact_pixel_duplicate'] += 1
                continue
            manual_seen.add(pixel_hash)
            h.append({'id': f'manual-{index}', 'group': 'manual', 'part': 'manual',
                      'box': (first[0] + second[0]) / 2, 'file': photos[index], 'size': dims})
        else:
            excluded['manual_geometry_or_disagreement'] += 1

    entries = json.loads((SYNTH / 'manifest.json').read_text())['samples']
    synthetic = [{'id': Path(s['image']).stem, 'part': 'synthetic', 'file': SYNTH / s['image'],
                  'group': 'procedural', 'box': np.array(s['bbox_xyxy']) / ([s['width'], s['height']] * 2)} for s in entries]
    return real + h + synthetic, agreement, dict(excluded)


def read_image(row, archive):
    if row['part'] == 'manual':
        with Image.open(row['file']) as source:
            im = ImageOps.exif_transpose(source)
            if abs(im.width / im.height - row['size'][0] / row['size'][1]) >= .01:
                raise ValueError(f"Label Studio dimensions differ: {row['file']}: {im.size} != {row['size']}")
            return np.array(im.convert('L').resize((SIZE, SIZE)))
    flags = cv2.IMREAD_REDUCED_GRAYSCALE_2 | cv2.IMREAD_IGNORE_ORIENTATION
    if 'file' in row:
        raw = cv2.imread(str(row['file']), cv2.IMREAD_GRAYSCALE)
    else:
        if archive is None:
            raw = cv2.imread(str(DATA / 'barcode_bb' / row['id']), flags)
        else:
            raw = cv2.imdecode(np.frombuffer(archive.read('barcode_bb/' + row['id']), np.uint8), flags)
    if raw is None:
        raise ValueError(f"Unreadable image: {row['id']}")
    return cv2.resize(raw, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def proposals(image):
    blurred = cv2.GaussianBlur(image, (3, 3), 0.55)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    gradients, anisotropy = [], []
    rects = set()
    close = np.ones((7, 7), np.uint8)
    for theta in np.linspace(0, np.pi, 6, endpoint=False):
        along = np.abs(gx * np.cos(theta) + gy * np.sin(theta))
        across = np.abs(-gx * np.sin(theta) + gy * np.cos(theta))
        heat = np.maximum(cv2.blur(along - across * .85, (7, 7)), 0)
        gradients.append(along)
        anisotropy.append(heat)
        for level in (0.25, 0.48):
            cut = max(8.0, float(heat.max()) * level)
            mask = cv2.morphologyEx((heat > cut).astype(np.uint8), cv2.MORPH_CLOSE, close)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
                x, y, w, h = cv2.boundingRect(c)
                if min(w, h) < 4 or w * h < 28 or w * h > SIZE**2 * .65:
                    continue
                for scale in (0.85, 1.0, 1.20):
                    margin_x = round(w * (scale - 1) / 2)
                    margin_y = round(h * (scale - 1) / 2)
                    rects.add((max(0, x - margin_x), max(0, y - margin_y), min(SIZE, x + w + margin_x), min(SIZE, y + h + margin_y)))
    rects.add((SIZE // 4, SIZE // 4, SIZE * 3 // 4, SIZE * 3 // 4))
    b = np.array(sorted(rects), dtype=np.int32)
    x1, y1, x2, y2 = b.T
    area = (x2 - x1) * (y2 - y1)
    pad = np.maximum(2, np.minimum(x2 - x1, y2 - y1) // 4)
    a, c, d, e = (x1 - pad).clip(0), (y1 - pad).clip(0), (x2 + pad).clip(max=SIZE), (y2 + pad).clip(max=SIZE)
    surrounding = (d - a) * (e - c)
    features = [(x1 + x2) / (2 * SIZE), (y1 + y2) / (2 * SIZE), (x2 - x1) / SIZE, (y2 - y1) / SIZE]
    for img in [image.astype(np.float32), image.astype(np.float32)**2] + gradients + anisotropy:
        integral = cv2.integral(img, sdepth=cv2.CV_64F)
        inner = integral[y2, x2] + integral[y1, x1] - integral[y2, x1] - integral[y1, x2]
        outer = integral[e, d] + integral[c, a] - integral[e, a] - integral[c, d]
        features.extend((inner / area, (outer - inner) / np.maximum(1, surrounding - area)))
    return b.astype(np.float32) / SIZE, np.array(features, dtype=np.float32).T


def pack(data, indices):
    values = [data[i] for i in indices]
    return np.vstack([v[0] for v in values]), np.vstack([v[1] for v in values]), np.cumsum([0] + [len(v[0]) for v in values])


def fit(data, truth, indices):
    b, x, offsets = pack(data, indices)
    y = np.repeat(truth[indices], np.diff(offsets), axis=0)
    targets = iou(b, y)
    model = HistGradientBoostingRegressor(max_iter=STEPS, max_leaf_nodes=17, learning_rate=.13,
                                         min_samples_leaf=16, random_state=SEED, early_stopping=False)
    model.fit(x, targets, sample_weight=1 + 4 * targets)
    good = targets >= .35
    size = np.tile(b[good, 2:] - b[good, :2], (1, 2))
    scale = np.maximum(np.abs(x[good]).mean(axis=0), 1e-6)
    corrector = Ridge(alpha=12.0).fit(x[good] / scale, (y[good] - b[good]) / size)
    return model, corrector, scale


def predict(bundle, packed, scores=None):
    model, reg, scale = bundle
    b, x, offsets = packed
    pred = model.predict(x) if scores is None else scores
    best = np.array([a + int(np.argmax(pred[a:z])) for a, z in zip(offsets, offsets[1:])])
    proposals = b[best]
    adjust = reg.predict(x[best] / scale).clip(-.6, .6)
    box = (proposals + adjust * np.tile(proposals[:, 2:] - proposals[:, :2], (1, 2))).clip(0, 1)
    valid = (box[:, 2:] > box[:, :2]).all(axis=1)
    return np.where(valid[:, None], box, proposals), pred[best]


def ap(overlaps, confidence, threshold):
    order = np.argsort(-confidence, kind='stable')
    hits = np.cumsum(overlaps[order] >= threshold)
    recalls = hits / len(overlaps)
    precision = np.maximum.accumulate((hits / np.arange(1, len(hits) + 1))[::-1])[::-1]
    indices = np.searchsorted(recalls, np.linspace(0, 1, 101))
    return float(np.r_[precision, 0][indices].mean())


def metrics(overlaps, confidence):
    return {'mean_iou': float(overlaps.mean()), 'recall50': float(np.mean(overlaps >= .5)),
            'ap50': ap(overlaps, confidence, .5), 'map50_95': float(np.mean([ap(overlaps, confidence, t) for t in np.linspace(.5, .95, 10)]))}


def noise(image, index):
    rng = np.random.default_rng(SEED + int(index))
    blurred = cv2.GaussianBlur(image, (7, 7), 1.35).astype(np.float32)
    return np.clip(.82 * blurred + rng.normal(0, 9, image.shape), 0, 255).astype(np.uint8)


def comparisons(base, manual, synth):
    return {'base': base, 'manual': np.r_[base, manual], 'synthetic': np.r_[base, synth], 'joint': np.r_[base, manual, synth]}


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    (DATA / 'models').mkdir(exist_ok=True)
    rows, agreement, excluded = assemble()
    names = [row['id'] for row in rows]
    np_truth = np.array([row['box'] for row in rows])
    groups = np.array([row['group'] for row in rows])
    indices = {part: np.array([i for i, row in enumerate(rows) if row['part'] == part])
               for part in ('train', 'test', 'manual', 'synthetic')}
    pool, test, manual, s = (indices[k] for k in ('train', 'test', 'manual', 'synthetic'))
    assert set(groups[pool]).isdisjoint(groups[test])
    print({part: len(index) for part, index in indices.items()}, flush=True)
    clean, damaged = {}, {}
    with (ZipFile(ARCHIVE) if ARCHIVE.exists() else nullcontext(None)) as archive:
        for i, row in enumerate(rows):
            image = read_image(row, archive)
            clean[i] = proposals(image)
            if row['part'] in ('train', 'test'):
                damaged[i] = proposals(noise(image, i))
            if (i + 1) % 500 == 0:
                print(f'Barcode features {i + 1}/{len(rows)}', flush=True)
    result = {'complete': False, 'seed': SEED, 'model': 'OpenCV proposals + HistGradientBoostingRegressor + Ridge',
              'platform': platform.platform(), 'image_size': SIZE, 'boosting_iterations': STEPS,
              'data_counts': {k: len(v) for k, v in indices.items()}, 'excluded': excluded,
              'agreement': agreement, 'cv': {}, 'test': {}}
    splits = {'train': [names[i] for i in pool], 'test': [names[i] for i in test], 'folds': [], 'manual': [names[i] for i in manual]}

    def save_progress():
        pending = OUT / 'image_results.tmp'
        pending.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        pending.replace(OUT / 'image_results.json')

    def run_group(sets, val, saved):
        clean_view = pack(clean, val)
        noise_view = pack(damaged, val)
        for name, train in sets.items():
            started = perf_counter()
            bundle = fit(clean, np_truth, train)
            duration = perf_counter() - started
            boxes, conf = predict(bundle, clean_view)
            nb, nc = predict(bundle, noise_view)
            overlaps = iou(boxes, np_truth[val])
            noise_overlaps = iou(nb, np_truth[val])
            observed = {'n_train': len(train), 'fit_seconds': duration, 'clean': metrics(overlaps, conf), 'noisy': metrics(noise_overlaps, nc)}
            if not saved:
                epochs = []
                for iteration, scores in enumerate(bundle[0].staged_predict(clean_view[1]), 1):
                    if iteration in (1, 10, 20, 30, STEPS):
                        stage_boxes, stage_conf = predict(bundle, clean_view, scores)
                        epochs.append({'iteration': iteration, 'ap50': ap(iou(stage_boxes, np_truth[val]), stage_conf, .5)})
                observed['curve'] = epochs
            if saved:
                joblib.dump(bundle, DATA / 'models' / f'barcode_{name}.joblib', compress=3)
                records[name] = {'boxes': boxes.tolist(), 'iou': overlaps.tolist(), 'confidence': conf.tolist(),
                                 'iou_noisy': noise_overlaps.tolist(), 'confidence_noisy': nc.tolist()}
                result['test'][name] = observed
                print(f"Barcode test {name}: AP50 {observed['clean']['ap50']:.4f}", flush=True)
            else:
                result['cv'].setdefault(name, []).append(observed)
            save_progress()

    for number, (tr, va) in enumerate(GroupKFold(5).split(pool, groups=groups[pool]), start=1):
        rng = np.random.default_rng(SEED + number)
        small = rng.choice(pool[tr], 150, replace=False)
        addon = rng.choice(s, len(manual), replace=False)
        splits['folds'].append({'base': [names[i] for i in small], 'validation': [names[i] for i in pool[va]],
                                'synthetic': [names[i] for i in addon]})
        run_group(comparisons(small, manual, addon), pool[va], False)
        print(f'Barcode finished fold {number}/5', flush=True)
    rng = np.random.default_rng(SEED)
    small = rng.choice(pool, 150, replace=False)
    addon = rng.choice(s, len(manual), replace=False)
    splits['test_small'] = {'base': [names[i] for i in small], 'synthetic': [names[i] for i in addon]}
    sets = comparisons(small, manual, addon)
    sets.update(full_base=pool, full_synthetic=np.r_[pool, s])
    records = {}
    run_group(sets, test, True)
    try:
        import resource
        result['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == 'Darwin' else 1024)
    except ImportError:
        import psutil
        memory = psutil.Process().memory_info()
        result['peak_rss_bytes'] = getattr(memory, 'peak_wset', memory.rss)
    result['complete'] = True
    save_progress()
    (DATA / 'image_splits.json').write_text(json.dumps(splits, ensure_ascii=False))
    (DATA / 'image_predictions.json').write_text(json.dumps({'ids': splits['test'], 'truth': np_truth[test].tolist(), 'pred': records}))


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
