"""Чтение RuReviews и сохранение разбиения для повторных запусков"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

CLASSES = ("negative", "neutral", "positive")
SEED = 42
FOLDS = 5
DATASET = Path("data/women-clothing-accessories.3-class.balanced.csv")
WORKDIR = Path("data/rureviews_synthetic")


def normalize(text):
    # Группируем тексты по тому же правилу, что и при первичном анализе
    return re.sub(r"[^0-9a-zа-яё]+", " ", text.lower()).strip()


def read_reviews(path):
    labels = {**{label: label for label in CLASSES}, "neautral": "neutral"}
    with path.open(encoding="utf-8-sig") as source:
        if source.readline().rstrip("\n") != "review\tsentiment":
            raise ValueError(f"Unexpected RuReviews header in {path}")
        buffer = []
        record = 0
        for line in source:
            body, separator, label = line.rstrip("\n").rpartition("\t")
            label = label.strip()
            if not separator or label not in labels:
                buffer.append(line.rstrip("\n"))
                continue
            buffer.append(body)
            record += 1
            yield record, "\n".join(buffer), labels[label]
            buffer.clear()
        if buffer:
            raise ValueError(f"RuReviews has an unterminated review after row {record}")


def repair_text(text):
    if re.search(r"[\x80-\x9f]", text):
        try:
            repaired = text.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text
        if re.search(r"[а-яё]", repaired, re.IGNORECASE):
            return repaired
    return text


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(dataset, workdir):
    records = list(read_reviews(dataset))
    counts = Counter(label for _, _, label in records)
    if counts != dict.fromkeys(CLASSES, 30_000):
        raise ValueError(f"Expected the published balanced RuReviews file, got {dict(counts)}")

    rows = []
    repaired_count = 0
    for row, text, label in records:
        repaired = repair_text(text)
        repaired_count += repaired != text
        rows.append((f"ru-{row:06}", repaired, label, normalize(repaired)))
    frame = pd.DataFrame(rows, columns=["source_id", "review", "sentiment", "normalized"])
    blank = frame["normalized"].eq("")
    nonblank = frame.loc[~blank]
    label_counts = nonblank.groupby("normalized", sort=False)["sentiment"].transform("nunique")
    conflicts = nonblank.loc[label_counts.gt(1)]
    eligible = nonblank.loc[label_counts.eq(1)]
    eligible = eligible.drop_duplicates("normalized").reset_index(drop=True)

    development, test = train_test_split(eligible, test_size=0.2, random_state=SEED,
                                        stratify=eligible["sentiment"])
    eligible["fold"] = -1
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, validation) in enumerate(splitter.split(development, development["sentiment"])):
        eligible.loc[development.index[validation], "fold"] = fold
    assert (eligible.loc[test.index, "fold"] == -1).all()

    workdir.mkdir(parents=True, exist_ok=True)
    manifest = workdir / "split.csv"
    temporary = manifest.with_suffix(".tmp")
    eligible.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(manifest)
    write_json(workdir / "split_summary.json", {
        "source_sha256": file_hash(dataset),
        "split_sha256": file_hash(manifest),
        "seed": SEED,
        "source_rows": len(records),
        "repaired_rows": repaired_count,
        "empty_normalized_rows": int(blank.sum()),
        "conflicting_groups": int(conflicts["normalized"].nunique()),
        "conflicting_rows": len(conflicts),
        "deduplicated_rows": int(label_counts.eq(1).sum()) - len(eligible),
        "development_rows": len(development),
        "test_rows": len(test),
        "class_counts_by_fold": {
            str(fold): part["sentiment"].value_counts().to_dict()
            for fold, part in eligible.groupby("fold")
        },
    })
    return manifest


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_manifest(workdir):
    return pd.read_csv(workdir / "split.csv", keep_default_na=False)


def training_rows(frame, fold):
    return frame.loc[(frame["fold"] >= 0) & (frame["fold"] != fold)]
