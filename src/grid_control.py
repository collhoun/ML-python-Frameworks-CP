"""Пять разбиений для проверки детектора, включая контроль с равным числом шагов"""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
import grid_detector as g


def run(device):
    meta = json.loads((g.DATA / "manifest.json").read_text())
    assert meta["pixels_sha256"] == g.fingerprint(g.DATA / "pixels.npy")
    data = np.load(g.DATA / "pixels.npy", allow_pickle=False)
    # Исключаем тестовые кадры до построения разбиений
    index = [
        i for i, r in enumerate(meta["rows"]) if r["part"] in ("train", "synthetic")
    ]
    rows = [meta["rows"][i] for i in index]
    x = torch.from_numpy(data[index, None]).to(device).float() / 127.5 - 1
    boxes = np.asarray([r["box"] for r in rows], dtype="f")
    y = torch.from_numpy(boxes).to(device)
    splits = json.loads((g.DATA / "splits.json").read_text())
    syn = np.array([i for i, r in enumerate(rows) if r["part"] == "synthetic"])
    results = dict(base=[], repeat=[], synthetic=[])
    record = {}
    for part in range(1, 6):
        valid_ids = set(splits[str(part)]["eval"])
        val = np.array([i for i, r in enumerate(rows) if r["id"] in valid_ids])
        real = np.array(
            [
                i
                for i, r in enumerate(rows)
                if r["part"] == "train" and r["id"] not in valid_ids
            ]
        )
        assert len(val) == len(valid_ids) and len(real) + len(val) == 1190
        assert set(rows[i]["group"] for i in val).isdisjoint(
            rows[i]["group"] for i in real
        )
        rng = np.random.default_rng(g.SEED + part)
        # Перемешиваем один раз, чтобы число повторов разных кадров отличалось максимум на один
        repeat = np.resize(rng.permutation(real), len(syn) + len(real))
        record[part] = dict(validation=len(val), base=len(real), expanded=len(repeat))
        for name, idx in [
            ("base", real),
            ("repeat", repeat),
            ("synthetic", np.r_[real, syn]),
        ]:
            model, curve = g.train(x, y, idx, device)
            stats, _ = g.evaluate(
                model, x[torch.from_numpy(val).to(device)], boxes[val]
            )
            results[name].append(stats["ap50"])
            print(part, name, len(idx), stats["ap50"], flush=True)
    summary = {}
    for k, values in results.items():
        avg, sd = mean(values), stdev(values)
        radius = 2.776445105 * sd / len(values) ** 0.5
        summary[k] = dict(mean=avg, sd=sd, descriptive_t95=[avg - radius, avg + radius])
    g.save(
        g.OUT / "image_control.json",
        dict(
            folds=record,
            ap50=results,
            summary=summary,
            seed=g.SEED,
            epochs=g.EPOCHS,
            device=device,
            training_script=g.fingerprint(Path(g.__file__)),
            script=g.fingerprint(Path(__file__)),
            split_hash=g.fingerprint(g.DATA / "splits.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    torch.set_num_threads(4)
    run(parser.parse_args().device)
