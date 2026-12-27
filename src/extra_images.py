"""Влияние всех синтетических сцен на малую базу с собственными снимками и без них"""

import argparse
import json
import time

import numpy as np
import torch

import grid_detector as g


def run(device):
    data = g.DATA
    meta = json.loads((data / "manifest.json").read_text())
    assert meta["pixels_sha256"] == g.fingerprint(data / "pixels.npy")
    splits = json.loads((data / "splits.json").read_text())
    rows = meta["rows"]
    ids = np.array([r["id"] for r in rows])
    index = {k: i for i, k in enumerate(ids)}
    syn = np.array([i for i, r in enumerate(rows) if r["part"] == "synthetic"])
    assert len(syn) == 3200
    pixels = np.load(data / "pixels.npy", allow_pickle=False)
    boxes = np.asarray([r["box"] for r in rows], dtype="f")
    x = torch.from_numpy(pixels[:, None]).to(device).float() / 127.5 - 1
    y = torch.from_numpy(boxes).to(device)
    out = dict(
        cv={},
        test={},
        device=device,
        seed=g.SEED,
        epochs=g.EPOCHS,
        script=g.fingerprint(g.Path(__file__)),
        detector=g.fingerprint(g.Path(g.__file__)),
        splits=g.fingerprint(data / "splits.json"),
        pretrained=False,
    )
    for fold in ["1", "2", "3", "4", "5", "test"]:
        s = splits[fold]
        ev = np.array([index[k] for k in s["eval"]])
        clean = x[torch.from_numpy(ev).to(device)]
        damaged = np.stack([g.images.noise(pixels[i], i) for i in ev])
        noisy = torch.from_numpy(damaged[:, None]).to(device).float() / 127.5 - 1
        predictions = {}
        for case, key in [("all_joint", "manual"), ("all_syn", "base")]:
            idx = np.r_[[index[k] for k in s["train"][key]], syn]
            assert len(set(idx)) == len(idx) == (3517 if case == "all_joint" else 3350)
            assert not {rows[i]["group"] for i in ev}.intersection(
                rows[i]["group"] for i in idx
            )
            start = time.perf_counter()
            model, curve = g.train(x, y, idx, device)
            elapsed = time.perf_counter() - start
            normal, pred = g.evaluate(model, clean, boxes[ev])
            corrupt, bad = g.evaluate(model, noisy, boxes[ev])
            metrics = dict(
                fold=fold,
                n_train=len(idx),
                n_eval=len(ev),
                train_loss=curve,
                fit_seconds=elapsed,
                clean=normal,
                noisy=corrupt,
            )
            if fold == "test":
                out["test"][case] = metrics
                torch.save(model.cpu().state_dict(), data / (case + ".pt"))
                predictions[case] = {**pred, "noisy": bad}
            else:
                out["cv"].setdefault(case, []).append(metrics)
            print(fold, case, len(idx), normal["ap50"], corrupt["ap50"], flush=True)
    g.save(
        data / "extra_predictions.json",
        dict(ids=splits["test"]["eval"], predictions=predictions),
    )
    g.save(g.OUT / "extra_images.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    torch.set_num_threads(4)
    g.cv2.setNumThreads(1)
    run(parser.parse_args().device)
