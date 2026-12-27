"""Повтор первого разбиения для расчёта потерь на обучении и проверке"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

import grid_detector as g
from run_sources import verify_input


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def first_fold(device):
    """Сверяем группы и порядок кадров с сохранённым разбиением"""
    meta = read(g.DATA / 'manifest.json')
    saved = read(g.DATA / 'splits.json')['1']
    kept = [i for i, r in enumerate(meta['rows']) if r['part'] in ('train', 'manual', 'synthetic')]
    rows = [meta['rows'][i] for i in kept]
    ids = np.array([r['id'] for r in rows])
    groups = np.array([r['group'] for r in rows])
    pool, manual, synth = [np.array([i for i, r in enumerate(rows) if r['part'] == part])
                           for part in ('train', 'manual', 'synthetic')]
    assert len(set(ids)) == len(rows) and (len(pool), len(manual), len(synth)) == (1190, 167, 3200)
    tr, va = next(GroupKFold(5).split(pool, groups=groups[pool]))
    real, val = pool[tr], pool[va]
    assert ids[val].tolist() == saved['eval']
    rng = np.random.default_rng(g.SEED + 1)
    small = g.images.comparisons(rng.choice(real, 150, replace=False), manual,
                                 rng.choice(synth, len(manual), replace=False))
    assert {k: ids[v].tolist() for k, v in small.items()} == saved['train']
    variants = dict(base=small['base'], manual=small['manual'], synthetic=small['synthetic'],
                    all_joint=np.r_[small['manual'], synth], all_syn=np.r_[small['base'], synth],
                    full_base=real, joint=small['joint'], full_synthetic=np.r_[real, synth])
    for idx in variants.values():
        assert len(set(idx)) == len(idx) and set(groups[val]).isdisjoint(groups[idx])

    # Число шагов в контрольном запуске должно совпасть с grid_control.run
    shuffle = np.random.default_rng(g.SEED + 1).permutation(real)
    variants["full_repeat"] = np.resize(shuffle, len(real) + len(synth))
    assert set(variants["full_repeat"]) == set(real)

    # Загружаем только кадры для обучения и проверки, затем сверяем их хеши
    pixels = np.load(g.DATA / 'pixels.npy', mmap_mode='r', allow_pickle=False)[kept]
    assert all(hashlib.sha256(a.tobytes()).hexdigest() == r['sha256']
               for a, r in zip(pixels, rows, strict=True))
    x = torch.from_numpy(pixels[:, None]).to(device).float() / 127.5 - 1
    y = torch.tensor([r['box'] for r in rows], dtype=torch.float32, device=device)
    return x, y, variants, torch.from_numpy(val).to(device)


@torch.no_grad()
def validation_loss(model, x, y):
    model.eval()
    pred = torch.cat([model(batch) for batch in x.split(128)])
    return g.loss(pred, y).item()


def replay(x, y, train, vx, vy):
    """Повторяем инициализацию, порядок пакетов и шаги оптимизатора из grid_detector.train"""
    torch.manual_seed(g.SEED)
    model = g.Detector().to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, g.EPOCHS, eta_min=.0002)
    rng = np.random.default_rng(g.SEED)
    curve = []
    for epoch in range(1, g.EPOCHS + 1):
        model.train()
        order = rng.permutation(train)
        total = torch.zeros((), device=x.device)
        for j in range(0, len(order), g.BATCH):
            sample = torch.from_numpy(order[j:j + g.BATCH]).to(x.device)
            optimizer.zero_grad(set_to_none=True)
            loss = g.loss(model(x[sample]), y[sample])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(sample)
        schedule.step()
        curve.append(dict(epoch=epoch, train_loss=total.item() / len(train),
                          validation_loss=validation_loss(model, vx, vy)))
    metrics, _ = g.evaluate(model, vx, vy.cpu().numpy())
    return curve, metrics['ap50']


def run(device):
    main = read(g.OUT / 'images.json')
    extra = read(g.OUT / 'extra_images.json')
    control = read(g.OUT / 'image_control.json')
    assert main['manifest_sha256'] == g.fingerprint(g.DATA / 'manifest.json')
    assert extra['splits'] == control['split_hash'] == g.fingerprint(g.DATA / 'splits.json')
    assert main['script_sha256'] == extra['detector'] == control['training_script']
    verify_input(Path(g.__file__), main['script_sha256'])
    assert all((r['seed'], r['epochs']) == (g.SEED, g.EPOCHS) for r in (main, extra, control))
    x, y, variants, val = first_fold(device)
    vx, vy = x[val], y[val]
    results = {}
    for case, train in variants.items():
        curve, ap50 = replay(x, y, train, vx, vy)
        if case.startswith('full_'):
            # В контрольном запуске для каждого разбиения сохранена только AP50
            reference = control['ap50'][case.removeprefix('full_')][0]
            max_delta = None
        else:
            old = (extra if case.startswith('all_') else main)['cv'][case][0]
            assert (old['n_train'], old['n_eval']) == (len(train), len(val))
            reference = old['clean']['ap50']
            max_delta = max(abs(step['train_loss'] - value)
                            for step, value in zip(curve, old['train_loss'], strict=True))
        results[case] = dict(train_rows=len(train), curve=curve, validation_ap50=ap50,
                             reference_ap50=reference, max_train_loss_delta=max_delta)
        print(case, len(train), 'AP50', ap50, 'reference', reference, 'max loss delta', max_delta, flush=True)
    g.save(g.OUT / 'image_loss.json', dict(fold=1, validation_rows=len(val), device=device,
           seed=g.SEED, epochs=g.EPOCHS, batch=g.BATCH, cases=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    torch.set_num_threads(4)
    g.cv2.setNumThreads(1)
    run(parser.parse_args().device)
