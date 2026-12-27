"""Подготовка выборок без пересечений и дообучение YOLO11n

Запуск из корня проекта сохраняет изображения, рамки, веса и журналы в data/
YOLO обучается независимо от детектора на основе OpenCV
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import GroupKFold

import barcode_experiments as baseline


ROOT = Path("data/barcode_yolo")
VARIANTS = ("base", "manual", "synthetic", "joint", "full_base", "full_synthetic")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pending.replace(path)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def prepare(root=ROOT, fold=1):
    """Выбираем модель на первом групповом разбиении, тест оставляем для оценки"""
    rows, agreement, excluded = baseline.assemble()
    pool = np.array([i for i, row in enumerate(rows) if row["part"] == "train"])
    test = np.array([i for i, row in enumerate(rows) if row["part"] == "test"])
    manual = np.array([i for i, row in enumerate(rows) if row["part"] == "manual"])
    synthetic = np.array(
        [i for i, row in enumerate(rows) if row["part"] == "synthetic"]
    )
    groups = np.array([row["group"] for row in rows])
    tr, va = list(GroupKFold(5).split(pool, groups=groups[pool]))[fold - 1]
    train, val = pool[tr], pool[va]
    assert set(groups[train]).isdisjoint(groups[val])
    assert set(groups[pool]).isdisjoint(groups[test])
    rng = np.random.default_rng(baseline.SEED + fold)
    small = rng.choice(train, 150, replace=False)
    matched = rng.choice(synthetic, len(manual), replace=False)
    sets = baseline.comparisons(small, manual, matched)
    sets.update(full_base=train, full_synthetic=np.r_[train, synthetic])
    selected = set(test) | set(val)
    for indices in sets.values():
        selected.update(indices)
    manifest = {
        "seed": baseline.SEED,
        "validation_fold": fold,
        "excluded": excluded,
        "protocol": "original single_test held out; grouped validation; synthetic/manual training only",
        "counts": {},
        "rows": {},
        "train": {},
        "val": [],
        "test": [],
        "source_generator_sha256": digest(Path("src/barcode_synthesis.py")),
        "source_synthetic_manifest_sha256": digest(baseline.SYNTH / "manifest.json"),
    }
    archive = ZipFile(baseline.ARCHIVE) if baseline.ARCHIVE.exists() else None
    # Сверяем содержимое изображений во всех наборах, включая собственные фото и синтетику
    seen = {}
    with archive if archive is not None else nullcontext():
        for number, index in enumerate(sorted(selected), 1):
            row = rows[index]
            if "file" in row:
                source = Image.open(row["file"])
            elif archive is not None:
                source = Image.open(archive.open("barcode_bb/" + row["id"]))
            else:
                source = Image.open(baseline.DATA / "barcode_bb" / row["id"])
            with source:
                image = (
                    ImageOps.exif_transpose(source)
                    if row["part"] == "manual"
                    else source
                ).convert("RGB")
                value = hashlib.sha256(f"{image.width}x{image.height}:RGB:".encode())
                value.update(image.tobytes())
                image_hash = value.hexdigest()
                if image_hash in seen:
                    raise ValueError(
                        f"Decoded duplicate across exported data: {row['id']} / {seen[image_hash]}"
                    )
                seen[image_hash] = row["id"]
                image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                name = (
                    row["id"].replace("/", "_").replace("\\", "_").rsplit(".", 1)[0]
                    + ".jpg"
                )
                relative = Path("images") / row["part"] / name
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                image.save(target, quality=95)
            x1, y1, x2, y2 = row["box"].tolist()
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError(f"Invalid ground-truth box: {row['id']}")
            label = root / "labels" / row["part"] / Path(name).with_suffix(".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(
                f"0 {(x1+x2)/2:.9f} {(y1+y2)/2:.9f} {x2-x1:.9f} {y2-y1:.9f}\n",
                encoding="ascii",
            )
            manifest["rows"][row["id"]] = {
                "image": relative.as_posix(),
                "box": [x1, y1, x2, y2],
                "part": row["part"],
                "group": row["group"],
                "pixel_sha256": image_hash,
            }
            if number % 500 == 0:
                print(f"Prepared {number}/{len(selected)}", flush=True)
    manifest["val"] = [rows[i]["id"] for i in val]
    manifest["test"] = [rows[i]["id"] for i in test]
    for name, indices in sets.items():
        manifest["train"][name] = [rows[i]["id"] for i in indices]
        manifest["counts"][name] = len(indices)
    manifest["counts"].update(
        val=len(val),
        test=len(test),
        manual_addition=len(manual),
        synthetic_total=len(synthetic),
    )
    write_json(root / "manifest.json", manifest)
    compact(root)
    relocate(root)
    print(json.dumps(manifest["counts"]), flush=True)


def compact(root):
    """Сохраняем разрешение для обучения и контрольные суммы файлов в архиве данных"""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))

    def convert(item):
        name, row = item
        path = root / row["image"]
        with Image.open(path) as source:
            size = source.size
            if max(size) > 640:
                image = source.convert("RGB")
                image.thumbnail((640, 640), Image.Resampling.LANCZOS)
                size = image.size
                pending = path.with_suffix(".tmp.jpg")
                image.save(pending, quality=95)
                pending.replace(path)
        return name, digest(path), size

    with ThreadPoolExecutor(max_workers=4) as workers:
        for name, file_hash, size in workers.map(convert, manifest["rows"].items()):
            row = manifest["rows"][name]
            row["prepared_sha256"] = file_hash
            row["prepared_size"] = size
    manifest["image_export"] = {
        "max_side": 640,
        "jpeg_quality": 95,
        "resize": "Pillow LANCZOS, initial cap 1280 then cap 640",
    }
    manifest["manual_annotation_sources_sha256"] = {
        str(person): digest(
            baseline.MANUAL
            / f"exports/annotator_{person}/barcodes_annotator_{person}.json"
        )
        for person in (1, 2)
    }
    manifest["manual_consensus"] = {
        "minimum_iou": 0.5,
        "coordinates": "mean of both annotators",
        "unmatched_ids": "123 in annotator 1 / 124 in annotator 2 excluded",
    }
    write_json(root / "manifest.json", manifest)


def relocate(root):
    """После распаковки обновляем абсолютные пути в списках изображений и файлах YAML"""
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    splits = root / "splits"
    splits.mkdir(exist_ok=True)
    for name, ids in {
        **manifest["train"],
        "val": manifest["val"],
        "test": manifest["test"],
    }.items():
        images = [str(root / manifest["rows"][i]["image"]) for i in ids]
        if not all(Path(i).is_file() for i in images):
            raise FileNotFoundError(f"Missing image in {name}")
        (splits / f"{name}.txt").write_text("\n".join(images) + "\n", encoding="utf-8")
    for name in manifest["train"]:
        lines = [
            f"path: {json.dumps(root.as_posix())}",
            f'train: {json.dumps((splits / (name+".txt")).as_posix())}',
            f'val: {json.dumps((splits / "val.txt").as_posix())}',
            f'test: {json.dumps((splits / "test.txt").as_posix())}',
            "names: {0: barcode}",
        ]
        (splits / f"{name}.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def train(args):
    os.environ.setdefault("YOLO_CONFIG_DIR", str((args.root / "config").resolve()))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    import ultralytics
    from ultralytics import YOLO, settings

    torch.set_num_threads(4)
    settings.update(
        {
            key: False
            for key in (
                "sync",
                "hub",
                "wandb",
                "mlflow",
                "comet",
                "clearml",
                "neptune",
                "raytune",
            )
            if key in settings
        }
    )
    manifest = relocate(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": baseline.SEED,
        "device": args.device,
        "weights_sha256": digest(args.weights),
        "dataset_sha256": digest(args.root / "manifest.json"),
        "ultralytics": ultralytics.__version__,
        "training_script_sha256": digest(Path(__file__)),
        "torch": torch.__version__,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "augmentations": "fixed common settings: HSV/scale/translation/flip; mosaic, mixup, erasing off",
    }
    config_file = args.output / "experiment_config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError(
            "This output belongs to a different configuration. Choose a new --output."
        )
    write_json(config_file, config)
    for variant in args.variants:
        run = args.output / variant
        result_file = run / "test_metrics.json"
        if result_file.exists():
            print(f"{variant}: already evaluated", flush=True)
            continue
        last, best = run / "weights/last.pt", run / "weights/best.pt"
        started = perf_counter()
        complete_training = False
        if last.exists():
            checkpoint = torch.load(last, map_location="cpu", weights_only=False)
            complete_training = (
                checkpoint.get("epoch", -1) == -1
                or checkpoint.get("epoch", 0) >= args.epochs - 1
            )
            del checkpoint
        if not complete_training:
            model = YOLO(str(last if last.exists() else args.weights))
            if last.exists():
                model.train(resume=True, device=args.device)
            else:
                model.train(
                    data=str((args.root / "splits" / f"{variant}.yaml").resolve()),
                    epochs=args.epochs,
                    imgsz=args.imgsz,
                    batch=args.batch,
                    device=args.device,
                    workers=0,
                    seed=baseline.SEED,
                    deterministic=True,
                    optimizer="AdamW",
                    lr0=0.001,
                    patience=0,
                    amp=args.device != "cpu",
                    cache=False,
                    plots=True,
                    mosaic=0.0,
                    mixup=0.0,
                    copy_paste=0.0,
                    erasing=0.0,
                    project=str(args.output.resolve()),
                    name=variant,
                    exist_ok=True,
                    save=True,
                )
            del model
        if not best.is_file():
            raise FileNotFoundError(best)
        model = YOLO(str(best))
        val = model.val(
            data=str((args.root / "splits" / f"{variant}.yaml").resolve()),
            split="test",
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=0,
            conf=0.001,
            iou=0.7,
            max_det=100,
            plots=True,
            project=str(args.output.resolve()),
            name=f"{variant}_test",
            exist_ok=True,
        )
        metrics = {
            "complete": True,
            "variant": variant,
            "n_train": len(manifest["train"][variant]),
            "n_validation": len(manifest["val"]),
            "n_test": len(manifest["test"]),
            "test": {k: float(v) for k, v in val.results_dict.items()},
            "elapsed_this_invocation_seconds": perf_counter() - started,
            "best_weights_sha256": digest(best),
            "config": config,
        }
        write_json(result_file, metrics)
        print(
            f"{variant}: test mAP50={val.box.map50:.4f}, mAP50-95={val.box.map:.4f}",
            flush=True,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summarize(args.output)


def summarize(output):
    results = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(output.glob("*/test_metrics.json"))
    ]
    write_json(
        output / "results.json",
        {
            "results": results,
            "expected_variants": list(VARIANTS),
            "all_six_complete": {r["variant"] for r in results} == set(VARIANTS),
        },
    )
    for result in results:
        print(result["variant"], result["n_train"], result["test"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", choices=["prepare", "compact", "relocate", "train", "summarize"]
    )
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    p.add_argument("--weights", type=Path, default=Path("data/models/yolo11n.pt"))
    p.add_argument("--output", type=Path, default=ROOT / "runs/full_50ep_640")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.fold)
    elif args.command == "compact":
        compact(args.root)
    elif args.command == "relocate":
        relocate(args.root)
    elif args.command == "train":
        train(args)
    else:
        summarize(args.output)


if __name__ == "__main__":
    main()
