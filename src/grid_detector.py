"""Сеточный детектор одного штрихкода на фотографии"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import resource
import time
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import GroupKFold

import barcode_experiments as images

DATA = Path("data/final/images")
OUT = Path("reports/final")
SIDE, GRID, EPOCHS, BATCH, SEED = 128, 8, 24, 32, 42
NAMES = ["base", "manual", "synthetic", "joint", "full_base", "full_synthetic"]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    temp.replace(path)


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare():
    """Сохраняем пиксели и идентификаторы для повторного запуска на другом компьютере"""
    DATA.mkdir(exist_ok=True, parents=True)
    rows, agreement, rejected = images.assemble()
    if Counter(r["part"] for r in rows) != dict(
        train=1190, test=2000, manual=167, synthetic=3200
    ):
        raise ValueError(
            "Unexpected dataset. Check both original files 123 and 124 and their SHA-256."
        )
    images.SIZE = SIDE
    pixels, records, unique = [], [], set()
    with ZipFile(images.ARCHIVE) as archive:
        for row in rows:
            gray = images.read_image(row, archive)
            name = row["id"]
            box = row["box"]
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                raise ValueError("Invalid rectangle " + name)
            digest = hashlib.sha256(gray.tobytes()).hexdigest()
            if digest in unique:
                raise ValueError("Repeated input pixels " + name)
            unique.add(digest)
            records.append(
                dict(
                    id=name,
                    group=row["group"],
                    part=row["part"],
                    box=box.tolist(),
                    sha256=digest,
                )
            )
            pixels.append(gray)
    np.save(DATA / "pixels.npy", np.stack(pixels), allow_pickle=False)
    save(
        DATA / "manifest.json",
        dict(
            side=SIDE,
            pixels_sha256=fingerprint(DATA / "pixels.npy"),
            annotations=agreement,
            rejected=rejected,
            rows=records,
        ),
    )
    print("Prepared", len(rows), "frames", flush=True)


class Detector(nn.Module):
    """Каждая ячейка предсказывает оценку центра и четыре параметра рамки"""

    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for width, stride in [(12, 2), (24, 2), (32, 2), (48, 2), (64, 1), (64, 1)]:
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                ]
            )
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Conv2d(channels, 5, 1)

    def forward(self, x):
        return self.head(self.features(x)).flatten(2).transpose(1, 2)


def targets(boxes):
    center = (boxes[:, :2] + boxes[:, 2:]) * (GRID / 2)
    cell = center.floor()
    index = (cell[:, 1] * GRID + cell[:, 0]).long()
    wh = (boxes[:, 2:] - boxes[:, :2]) * GRID
    return index, torch.cat([center - cell - 0.5, wh.log()], dim=1)


def loss(pred, boxes):
    index, offsets = targets(boxes)
    correct_cell = pred[torch.arange(len(boxes), device=pred.device), index, 1:]
    return F.cross_entropy(pred[:, :, 0], index) + 4 * F.smooth_l1_loss(
        correct_cell, offsets, beta=0.25
    )


def decode(pred):
    scores, index = pred[:, :, 0].softmax(dim=1).max(dim=1)
    offsets = pred[torch.arange(len(pred)), index, 1:]
    xy = torch.stack([index % GRID, index // GRID], dim=1)
    center = (xy + 0.5 + offsets[:, :2].clamp(-0.5, 0.5)) / GRID
    radius = offsets[:, 2:].clamp(-5, 3).exp() / (2 * GRID)
    return torch.cat([center - radius, center + radius], dim=1).clamp(0, 1), scores


def splits(rows):
    groups = np.array([r["group"] for r in rows])
    pool, test, manual, syn = [
        np.array([i for i, r in enumerate(rows) if r["part"] == part])
        for part in ("train", "test", "manual", "synthetic")
    ]
    assert set(groups[pool]).isdisjoint(groups[test])
    folds = GroupKFold(5).split(pool, groups=groups[pool])
    for number, (tr, va) in enumerate(folds, 1):
        assert set(groups[pool[tr]]).isdisjoint(groups[pool[va]])
        rng = np.random.default_rng(SEED + number)
        small = rng.choice(pool[tr], 150, replace=False)
        extra = rng.choice(syn, len(manual), replace=False)
        yield str(number), images.comparisons(small, manual, extra), pool[va]
    rng = np.random.default_rng(SEED)
    variants = images.comparisons(
        rng.choice(pool, 150, replace=False),
        manual,
        rng.choice(syn, len(manual), replace=False),
    )
    variants.update(full_base=pool, full_synthetic=np.r_[pool, syn])
    yield "test", variants, test


def train(x, y, idx, device):
    torch.manual_seed(SEED)
    model = Detector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.0002
    )
    rng = np.random.default_rng(SEED)
    history = []
    for _ in range(EPOCHS):
        order = rng.permutation(idx)
        total = torch.zeros((), device=device)
        for j in range(0, len(order), BATCH):
            sample = torch.from_numpy(order[j : j + BATCH]).to(device)
            optimizer.zero_grad(set_to_none=True)
            err = loss(model(x[sample]), y[sample])
            err.backward()
            optimizer.step()
            total += err.detach() * len(sample)
        scheduler.step()
        history.append(float(total.cpu()) / len(order))
    return model.eval(), history


@torch.no_grad()
def evaluate(model, inputs, boxes):
    pred = torch.cat([model(batch).cpu() for batch in inputs.split(128)])
    found, conf = decode(pred)
    overlaps = images.iou(found.numpy(), boxes)
    return images.metrics(overlaps, conf.numpy()), dict(
        box=found.tolist(), iou=overlaps.tolist(), confidence=conf.tolist()
    )


def bootstrap(rows, indices, pred):
    # В обоих вариантах выбираем целые группы тестовых снимков с одинаковым числом повторов
    ids = np.array([rows[i]["group"] for i in indices])
    groups = [np.where(ids == g)[0] for g in sorted(set(ids))]
    rng = np.random.default_rng(SEED)
    pairs = [
        (np.array(pred[k]["iou"]), np.array(pred[k]["confidence"])) for k in NAMES[-2:]
    ]
    diffs = []
    for _ in range(1000):
        ix = np.concatenate(
            [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        )
        a, b = [images.ap(o[ix], c[ix], 0.5) for o, c in pairs]
        diffs.append(b - a)
    return dict(
        groups=len(groups),
        rounds=len(diffs),
        ci95=np.quantile(diffs, [0.025, 0.975]).tolist(),
    )


def experiment(device):
    manifest = json.loads((DATA / "manifest.json").read_text())
    assert manifest["pixels_sha256"] == fingerprint(DATA / "pixels.npy")
    rows = manifest["rows"]
    pixels = np.load(DATA / "pixels.npy", allow_pickle=False)
    assert all(
        hashlib.sha256(a.tobytes()).hexdigest() == r["sha256"]
        for a, r in zip(pixels, rows, strict=True)
    )
    boxes = np.array([r["box"] for r in rows], dtype=np.float32)
    x = torch.from_numpy(pixels[:, None]).to(device).float() / 127.5 - 1
    y = torch.from_numpy(boxes).to(device)
    result = dict(
        complete=False,
        device=device,
        platform=platform.platform(),
        torch=str(torch.__version__),
        cv2=cv2.__version__,
        numpy=np.__version__,
        epochs=EPOCHS,
        batch=BATCH,
        grid=GRID,
        side=SIDE,
        seed=SEED,
        parameters=sum(p.numel() for p in Detector().parameters()),
        pretrained=False,
        cv={},
        test={},
        manifest_sha256=fingerprint(DATA / "manifest.json"),
        script_sha256=fingerprint(Path(__file__)),
    )
    ids = np.array([r["id"] for r in rows])
    records = {}
    for fold, variants, ev in splits(rows):
        clean = x[torch.from_numpy(ev).to(device)]
        damaged = np.stack([images.noise(pixels[i], i) for i in ev])
        noisy = torch.from_numpy(damaged[:, None]).to(device).float() / 127.5 - 1
        records[fold] = dict(eval=ids[ev].tolist(), train={})
        predictions = {}
        for name, idx in variants.items():
            assert not set(ev) & set(idx)
            records[fold]["train"][name] = ids[idx].tolist()
            started = time.perf_counter()
            model, curve = train(x, y, idx, device)
            elapsed = time.perf_counter() - started
            normal, pred = evaluate(model, clean, boxes[ev])
            corrupt, bad = evaluate(model, noisy, boxes[ev])
            stats = dict(
                n_train=len(idx),
                n_eval=len(ev),
                steps=EPOCHS * ((len(idx) + BATCH - 1) // BATCH),
                train_loss=curve,
                fit_seconds=elapsed,
                clean=normal,
                noisy=corrupt,
            )
            if fold == "test":
                torch.save(model.cpu().state_dict(), DATA / (name + ".pt"))
                predictions[name] = {**pred, "noisy": bad}
                result["test"][name] = stats
            else:
                result["cv"].setdefault(name, []).append(stats)
            print(
                f"{fold} {name}: AP50 {normal['ap50']:.4f}, noisy {corrupt['ap50']:.4f}, {elapsed:.2f}s",
                flush=True,
            )
            del model
        if fold == "test":
            result["paired"] = bootstrap(rows, ev, predictions)
            save(
                DATA / "predictions.json",
                dict(ids=ids[ev].tolist(), predictions=predictions),
            )
    save(DATA / "splits.json", records)
    result["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if platform.system() == "Darwin" else 1024
    )
    result["complete"] = True
    save(OUT / "images.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--prepare", action="store_true", help="rebuild pixels from the original files"
    )
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = p.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.prepare:
        prepare()
    experiment(args.device)
