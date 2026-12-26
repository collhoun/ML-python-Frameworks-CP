"""Summarize document frequencies and the appearance of original images."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

BASE = Path(__file__).resolve().parents[1]


def words():
    docs = Counter()
    counts = defaultdict(Counter)
    with (BASE / "data/final/text/split.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            label = row["sentiment"]
            docs[label] += 1
            counts[label].update(set(re.findall("[а-яё]+", row["review"].lower())))
    assert sum(docs.values()) == 84640
    result = {}
    for label in sorted(docs):
        common = {k: v for k, v in counts[label].most_common(35)}
        common.update({k: counts[label][k] for k in ("плохое","плохо","отлично","хорошее","но","качество","ужас","отличное")})
        result[label] = {"n": docs[label], "document_counts": common}
    return result


def colors():
    stats = []
    with ZipFile(BASE / "data/sources/barcode_bb.zip") as source:
        for name in source.namelist():
            if name.lower().endswith((".jpeg", ".jpg", ".png")) and not Path(name).name.startswith("."):
                im = cv2.imdecode(np.frombuffer(source.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                stats.append([gray.mean(), gray.std(), *cv2.mean(im)[:3][::-1]])
    assert len(stats) == 3200, len(stats)
    return {key: np.percentile(values, [25, 50, 75]).round(2).tolist()
            for key, values in zip(["luma", "contrast", "red", "green", "blue"], zip(*stats))}


if __name__ == "__main__":
    cv2.setNumThreads(1)
    result = {"reviews": words(), "kaist_quartiles": colors()}
    path = BASE / "reports/final/source_features.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    for label, info in result["reviews"].items():
        print(label, info["n"], {w: round(100*info["document_counts"][w]/info["n"], 1)
                                 for w in ["плохое", "ужас", "отлично", "хорошее", "но", "качество","отличное"]})
    print(result["kaist_quartiles"])
