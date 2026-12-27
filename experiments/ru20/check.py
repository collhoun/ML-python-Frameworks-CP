"""Сверка идентификаторов, меток, прогнозов, метрик и времени по сохранённым данным"""

import json
from collections import Counter
from pathlib import Path
from src.run_sources import verify_input

import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .generate import ROOT, LABELS, SOURCE, normalize
from .train import OUT, OLD, compare
from src.rureviews_data import file_hash


def verify():
    stats = json.loads((OUT / "metrics.json").read_text())
    old = json.loads(OLD.read_text())
    assert stats["provenance"] == old["provenance"]
    for path in (
        ROOT / "synthetic_20k.jsonl",
        ROOT / "real_ids.json",
        OLD,
        SOURCE / "predictions.jsonl",
        Path(__file__).with_name("train.py"),
    ):
        verify_input(path, stats["hashes"][path.name])
    for path, key in [
        ("split.csv", "split_sha256"),
        ("ozon_annotated.jsonl", "manual_sha256"),
        ("rureviews_mix.zip", "archive_sha256"),
    ]:
        assert file_hash(SOURCE / path) == stats["provenance"][key]
    real = pd.read_csv(SOURCE / "split.csv", keep_default_na=False).set_index(
        "source_id"
    )
    sub = set(json.loads((ROOT / "real_ids.json").read_text()))
    added = pd.read_json(ROOT / "synthetic_20k.jsonl", lines=True).set_index(
        "synthetic_id"
    )
    assert len(added) == len(sub) == 20000 and added.index.is_unique
    assert len(real) == 84640 and real.index.is_unique
    reduced = pd.read_json(ROOT / "real_20k.jsonl", lines=True).set_index("source_id")
    assert set(reduced.index) == sub
    pd.testing.assert_frame_equal(real.loc[reduced.index], reduced, check_dtype=False)
    assert Counter(added.method) == dict(
        qwen=15000, back_translation=2000, synonym=3000
    )
    assert added.review.map(normalize).is_unique
    hand = {
        r["source_id"]
        for r in map(
            json.loads, (SOURCE / "ozon_annotated.jsonl").read_text().splitlines()
        )
    }
    hand -= {x["source_id"] for x in stats["provenance"]["manual_excluded"]}
    assert len(hand) == 150
    raw = json.loads((ROOT / "screen_counts.json").read_text())
    assert raw["selected"] == 15000
    assert sum(raw.values()) == sum(
        len(json.loads(p.read_text())["rows"])
        for p in (ROOT / "generation").glob("batch*.json")
    )
    byteam = [json.loads((ROOT / f"audit_{p}.json").read_text()) for p in "AB"]
    assert byteam[0] != byteam[1]
    for q in byteam:
        assert len(q) == 120 and all(
            set(x["data"]) == {"audit_id", "review_text"} for x in q
        )
    review_key = list(
        map(json.loads, (ROOT / "audit_key.jsonl").read_text().splitlines())
    )
    for q in byteam:
        assert {t["data"]["audit_id"]: t["data"]["review_text"] for t in q} == {
            t["audit_id"]: t["review"] for t in review_key
        }
    assert Counter(r["method"] for r in review_key) == dict(
        qwen=60, back_translation=30, synonym=30
    )
    count = 0
    for fold in range(-1, 5):
        plan = json.loads((OUT / f"fold_{fold}.json").read_text())
        train = set(real.index[(real.fold >= 0) & (real.fold != fold)])
        valid = set(real.index[real.fold == fold])
        assert set(plan["base"]) == train & sub and set(plan["val"]) == valid & sub
        assert set(plan["hand"]) == hand and not (train & valid)
        assert set(plan["small"]) <= train & sub and len(set(plan["small"])) == 300
        assert set(plan["big"]) == set(added.index[added.fold != fold])
        assert (
            set(plan["little"]) <= set(plan["big"]) and len(set(plan["little"])) == 150
        )
        for which, orig in [("big", "base"), ("little", "small")]:
            rows = added.loc[plan[which]]
            assert set(rows.source_id.dropna()) <= set(plan[orig])
            assert rows.source_id.notna().mean() <= 0.25
            if which == "little":
                assert Counter(rows.sentiment) == stats["provenance"]["manual_by_class"]
        for scale, expected in [("reduced", valid & sub), ("full", valid)]:
            pred = pd.read_csv(OUT / f"{scale}_predictions_{fold}.csv")
            assert pred.source_id.is_unique and set(pred.source_id) == expected
            assert (
                pred.sentiment.tolist()
                == real.loc[pred.source_id, "sentiment"].tolist()
            )
            scope = stats[scale]
            metrics = (
                scope["test"]
                if fold == -1
                else {k: v[fold] for k, v in scope["cv"].items()}
            )
            for name, entry in metrics.items():
                if name == "legacy" and fold != -1:
                    assert (
                        entry["macro_f1"]
                        == old["cv"]["full_synthetic"][fold]["macro_f1"]
                    )
                    continue
                m = f1_score(pred.sentiment, pred[name], labels=LABELS, average="macro")
                assert abs(entry["macro_f1"] - m) < 1e-12
                count += 1
                if name == "legacy":
                    continue
                assert entry["fold"] == fold and entry["n_eval"] == len(pred)
                assert (
                    entry["confusion"]
                    == confusion_matrix(
                        pred.sentiment, pred[name], labels=LABELS
                    ).tolist()
                )
                noisy = f1_score(
                    pred.sentiment,
                    pred[name + "_noisy"],
                    labels=LABELS,
                    average="macro",
                )
                assert abs(noisy - entry["noisy_macro_f1"]) < 1e-12
                if fold == -1:
                    assert (
                        not entry["curve"]
                        and (OUT / f"{scale}_{name}.joblib").stat().st_size > 0
                    )
                else:
                    assert entry["curve"][-1]["steps"] == entry["steps"]
                    assert np.isfinite(
                        [[p["train_loss"], p["val_loss"]] for p in entry["curve"]]
                    ).all()
                    assert abs(entry["curve"][-1]["macro_f1"] - m) < 1e-12
            if fold == -1:
                for line in scope["paired"]:
                    assert compare(pred, line["reference"], line["treatment"]) == line
            if scale == "reduced":
                assert all(
                    metrics[k]["steps"] == 3600
                    for k in ("base_eq", "manual_eq", "little_eq", "joint")
                )
                assert metrics["all_eq"]["steps"] == metrics["all_joint"]["steps"]
            else:
                assert (
                    metrics["real_long"]["steps"]
                    == metrics["synth_long"]["steps"]
                    == metrics["legacy"]["steps"]
                )
            assert metrics["real_eq"]["steps"] == metrics["real_synth"]["steps"]
    print(f"Verified {count} sets of predictions, all six splits and source lineage.")


if __name__ == "__main__":
    verify()
