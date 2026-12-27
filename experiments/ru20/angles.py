"""Оценка наклона штрихов в плоскости снимка"""

from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import sobel

ART = Path(__file__).parent / "analysis"
ROOT = Path("data/final/images")
SYN = Path("data/synthetic/barcodes/full_3200")
BINS = ["vertical", "diagonal", "horizontal", "uncertain"]


def estimate(patch):
    # Градиент яркости направлен поперёк штрихов
    if min(patch.shape) < 12:
        return None, 0.0
    x = sobel(patch, axis=1)
    y = sobel(patch, axis=0)
    a, b, c = (
        np.sum(x * x, dtype=float),
        np.sum(y * y, dtype=float),
        np.sum(x * y, dtype=float),
    )
    if a + b == 0:
        return None, 0.0
    ratio = np.hypot(a - b, 2 * c) / (a + b)
    angle = abs(np.rad2deg(0.5 * np.arctan2(2 * c, a - b)))
    return float(angle), float(ratio)


def measure(im, box):
    w, h = im.size
    left, top, right, bottom = box
    dx, dy = (right - left) * 0.14, (bottom - top) * 0.14
    roi = im.crop(
        ((left + dx) * w, (top + dy) * h, (right - dx) * w, (bottom - dy) * h)
    ).convert("L")
    return estimate(np.asarray(roi, dtype=np.float32))


def group(angle, coh, threshold):
    if angle is None or coh < threshold:
        return "uncertain"
    if angle < 15:
        return "vertical"
    if angle >= 75:
        return "horizontal"
    return "diagonal"


def run():
    ART.mkdir(exist_ok=True)
    gy, gx = np.mgrid[:180, :180]
    for deg in [0, 10, 35, 50, 80, 90]:
        rad = np.deg2rad(deg)
        stripes = np.cos((gx * np.cos(rad) + gy * np.sin(rad)) * 0.5)
        assert abs(estimate(stripes)[0] - deg) < 1.0
    man = json.loads((ROOT / "manifest.json").read_text())["rows"]
    pred = json.loads((ROOT / "predictions.json").read_text())
    hits = {
        name: dict(
            zip(
                pred["ids"],
                (np.array(pred["predictions"][name]["iou"]) >= 0.5)
                .astype(int)
                .tolist(),
            )
        )
        for name in ("full_base", "full_synthetic")
    }
    synth = {
        Path(rec["image"]).stem: SYN / rec["image"]
        for rec in json.loads((SYN / "manifest.json").read_text())["samples"]
    }
    manual = {
        int(p.stem.rsplit("_", 1)[-1]): p
        for p in Path("data/annotation/barcodes/images").glob("new_barcode_*")
    }
    measurements = []
    with ZipFile("data/sources/barcode_bb.zip") as archive:
        for row in man:
            part, key = row["part"], row["id"]
            if part in ("train", "test"):
                src = BytesIO(archive.read("barcode_bb/" + key))
            elif part == "synthetic":
                src = synth[key]
            else:
                src = manual[int(key.split("-")[-1])]
            with Image.open(src) as im:
                if part == "manual":
                    im = ImageOps.exif_transpose(im)
                angle, ratio = measure(im, row["box"])
            measurements.append(dict(id=key, part=part, angle=angle, coherence=ratio))
    assert len(measurements) == 6557
    (ROOT.parent.parent / "ru20_v2" / "orientations.json").write_text(
        json.dumps(measurements, indent=2)
    )
    stats = {}
    for threshold in (0.4, 0.5, 0.6):
        groups = {}
        for part in ("train", "manual", "synthetic", "test"):
            summary = {}
            for category in BINS:
                ids = [
                    r["id"]
                    for r in measurements
                    if r["part"] == part
                    and group(r["angle"], r["coherence"], threshold) == category
                ]
                summary[category] = dict(n=len(ids))
                if part == "test":
                    summary[category].update(
                        {k: sum(d[i] for i in ids) for k, d in hits.items()}
                    )
            groups[part] = summary
        stats[str(threshold)] = groups
        assert sum(g["full_synthetic"] for g in groups["test"].values()) == 1201
        assert sum(g["full_base"] for g in groups["test"].values()) == 937
    print(stats["0.5"])
    (ART / "angles.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    run()
