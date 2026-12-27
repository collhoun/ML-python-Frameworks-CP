"""Сборка отзывов, проверка их происхождения и отбор примеров для слепой оценки"""

import csv
import json
import random
from collections import Counter
from pathlib import Path
from .generate import LABELS, ROOT, SOURCE, batches, normalize, banned
from .prepare import write_jsonl


def select(folder):
    rng = random.Random(51)
    items = []
    stats = Counter()
    byfold = Counter()
    reasons = json.loads((ROOT / "semantic.json").read_text())["reasons"]
    for batch in batches(folder):
        for idx, entry in enumerate(batch["rows"]):
            label = batch["label"]
            sid = f"qwen:{batch['seed']}:{idx}"
            reason = entry["rejection"] or reasons.pop(sid)
            if reason:
                stats[reason] += 1
                continue
            items.append(
                dict(
                    synthetic_id=sid,
                    method="qwen",
                    source_id=None,
                    review=entry["review"],
                    sentiment=label,
                )
            )
    assert not reasons
    rng.shuffle(items)
    selected = []
    beginnings, common = Counter(), Counter()
    blocked = banned()
    aug = list(
        map(json.loads, (ROOT / "transformations.jsonl").read_text().splitlines())
    )
    for entry in aug:
        blocked.add(normalize(entry["review"]))
    for r in items:
        label = r["sentiment"]
        if byfold[label] >= 5000:
            stats["surplus"] += 1
            continue
        key = normalize(r["review"])
        words = key.split()
        opening = tuple(words[:3])
        pieces = {tuple(words[i : i + 5]) for i in range(len(words) - 4)}
        if (
            key in blocked
            or beginnings[opening] >= 9
            or any(common[w] >= 5 for w in pieces)
        ):
            stats["diversity_exclusions"] += 1
            continue
        blocked.add(key)
        beginnings[opening] += 1
        common.update(pieces)
        r["fold"] = byfold[label] % 5
        byfold[label] += 1
        selected.append(r)
    stats["selected"] = len(selected)
    print(dict(stats), dict(byfold))
    assert byfold == Counter(dict.fromkeys(LABELS, 5000))
    result = selected + aug
    rng.shuffle(result)
    return result, stats


def verify(rows):
    ids = json.loads((ROOT / "real_ids.json").read_text())
    with (SOURCE / "split.csv").open() as f:
        real = {x["source_id"]: x for x in csv.DictReader(f)}
    assert len(ids) == len(set(ids)) == 20000
    assert Counter(int(real[i]["fold"]) for i in ids) == {
        -1: 4000,
        **dict.fromkeys(range(5), 3200),
    }
    parent_ids = {r["source_id"] for r in rows if r["source_id"]}
    assert len(parent_ids) == 5000 and parent_ids.issubset(ids)
    for r in rows:
        if r["method"] == "qwen":
            assert r["source_id"] is None
        else:
            parent = real[r["source_id"]]
            assert (
                int(parent["fold"]) == r["fold"] >= 0
                and parent["sentiment"] == r["sentiment"]
            )
    keys = {normalize(r["review"]) for r in rows}
    forbidden = {r["normalized"] for r in real.values()}
    forbidden.update(
        normalize(json.loads(t)["review"])
        for t in (SOURCE / "ozon_annotated.jsonl").read_text().splitlines()
    )
    for t in json.loads(
        Path("data/annotation/reviews/independent/extra_blind_A.json").read_text()
    ):
        forbidden.add(normalize(t["data"]["review_text"]))
    assert len(rows) == len(keys) == len(set(r["synthetic_id"] for r in rows)) == 20000
    assert not keys & forbidden and "" not in keys
    assert Counter(r["sentiment"] for r in rows) == dict(
        zip(LABELS, [6667, 6667, 6666])
    )
    for fold in range(5):
        assert Counter(r["method"] for r in rows if r["fold"] == fold) == {
            "qwen": 3000,
            "synonym": 600,
            "back_translation": 400,
        }
    write_jsonl(ROOT / "real_20k.jsonl", [real[i] for i in ids])


def audit(rows):
    # Отбираем примеры отдельно для каждого метода и класса, затем скрываем оба признака
    rng = random.Random(812)
    candidates = []
    for method in ("qwen", "synonym", "back_translation"):
        for label in LABELS:
            candidates += rng.sample(
                [r for r in rows if r["method"] == method and r["sentiment"] == label],
                20 if method == "qwen" else 10,
            )
    rng.shuffle(candidates)
    key = [dict(audit_id=i + 1, **row) for i, row in enumerate(candidates)]
    write_jsonl(ROOT / "audit_key.jsonl", key)
    tasks = [
        dict(data=dict(audit_id=row["audit_id"], review_text=row["review"]))
        for row in key
    ]
    for person in "AB":
        rng.shuffle(tasks)
        (ROOT / f"audit_{person}.json").write_text(
            json.dumps(tasks, ensure_ascii=False, indent=2)
        )


if __name__ == "__main__":
    data, stats = select(ROOT / "generation")
    verify(data)
    audit(data)
    write_jsonl(ROOT / "synthetic_20k.jsonl", data)
    (ROOT / "screen_counts.json").write_text(json.dumps(stats, indent=2))
