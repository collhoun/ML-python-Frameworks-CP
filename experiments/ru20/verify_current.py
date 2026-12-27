"""Проверка разбиений, состава классов, метрик и прогнозов 14 классификаторов"""

from collections import Counter
import json
from pathlib import Path
from src.run_sources import verify_input

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from .refresh import (
    agreed,
    CLEAN,
    CURRENT,
    OUT,
    MAIN,
    ROOT,
    LABELS,
    SOURCE,
    SHEET,
    compare,
    f,
)


def read(path):
    return json.loads(path.read_text())


def check_data(stats):
    for filename, digest in stats["hashes"].items():
        verify_input(Path(filename), digest)
    real = f.data.read_manifest(SOURCE)
    assert len(real) == 84640 and real.source_id.is_unique and real.normalized.is_unique
    sub = set(read(ROOT / "real_ids.json"))
    limited = pd.read_json(ROOT / "real_20k.jsonl", lines=True).set_index("source_id")
    assert set(limited.index) == sub and len(limited) == 20000
    pd.testing.assert_frame_equal(
        real.set_index("source_id").loc[limited.index], limited, check_dtype=False
    )
    raw, modified = agreed()
    saved = pd.read_json(CURRENT / "ozon_annotated.jsonl", lines=True)
    pd.testing.assert_frame_equal(raw.reset_index(drop=True), saved)
    clean, excluded = f.mix.prepare_manual(
        CURRENT / "ozon_annotated.jsonl", set(real.normalized)
    )
    hand = pd.read_json(CLEAN, lines=True)
    pd.testing.assert_frame_equal(clean[hand.columns].reset_index(drop=True), hand)
    summary = read(CURRENT / "selection.json")
    assert stats["selection"] == summary
    assert modified == summary["sheet_modified"] and excluded == summary["excluded"]
    assert (
        Counter(hand.sentiment) == summary["clean"] and len(hand) == summary["usable"]
    )
    assert Counter(raw.sentiment) == summary["raw"] and len(raw) == len(hand) + len(
        excluded
    )
    assert summary["deficit_to_50"] == {
        k: max(0, 50 - summary["clean"].get(k, 0)) for k in LABELS
    }
    warnings = [
        r["review_id"]
        for r in read(SHEET)["rows"]
        if r["rating"] is not None
        and (
            (r["rating"] <= 2 and r["final_label"] == "Положительный")
            or (r["rating"] >= 4 and r["final_label"] == "Отрицательный")
        )
    ]
    print("Check stars against codebook, unchanged IDs:", warnings)
    gen = pd.read_json(ROOT / "synthetic_20k.jsonl", lines=True).set_index(
        "synthetic_id"
    )
    assert len(gen) == 20000 and gen.index.is_unique
    assert Counter(gen.sentiment) == dict(zip(LABELS, [6667, 6667, 6666]))
    keys = gen.review.map(f.data.normalize)
    assert keys.is_unique and "" not in keys.values
    assert set(keys).isdisjoint(real.normalized) and set(keys).isdisjoint(
        clean.normalized
    )
    for fid in range(5):
        assert Counter(gen[gen.fold == fid].method) == dict(
            qwen=3000, synonym=600, back_translation=400
        )
    transformed = gen[gen.method != "qwen"]
    assert transformed.source_id.is_unique and set(transformed.source_id) <= sub
    assert gen[gen.method == "qwen"].source_id.isna().all()
    assert (transformed.fold >= 0).all()
    for k in ("sentiment", "fold"):
        np.testing.assert_array_equal(
            transformed[k], limited.loc[transformed.source_id, k]
        )
    return real.set_index("source_id"), sub, gen, hand


def verify():
    stats = read(OUT / "metrics.json")
    real, sub, gen, hand = check_data(stats)
    res = stats["reduced"]
    scores = pd.read_csv(OUT / "scores.csv").set_index("experiment")
    assert list(scores.index[:6]) == list(MAIN)
    assert len(res["cv"]) == len(res["test"]) == len(scores) == 14
    total = 0
    for fid in (0, 1, 2, 3, 4, -1):
        plan = read(OUT / f"fold_{fid}.json")
        assert all(len(vals) == len(set(vals)) for vals in plan.values())
        dev = set(real.index[(real.fold >= 0) & (real.fold != fid)])
        val = set(real.index[real.fold == fid]) & sub
        assert set(plan["val"]) == val and val.isdisjoint(dev)
        assert set(plan["base"]) == dev & sub and set(plan["small"]) <= dev & sub
        assert Counter(real.loc[plan["small"], "sentiment"]) == dict.fromkeys(
            LABELS, 100
        )
        assert plan["hand"] == hand.source_id.tolist()
        assert set(plan["big"]) == set(gen.index[gen.fold != fid])
        assert set(plan["little"]) <= set(plan["big"])
        for label, parents in [("little", "small"), ("big", "base")]:
            s = gen.loc[plan[label]]
            assert (
                set(s.source_id.dropna()) <= set(plan[parents])
                and s.source_id.notna().mean() <= 0.25
            )
        assert Counter(gen.loc[plan["little"], "sentiment"]) == Counter(hand.sentiment)
        pred = pd.read_csv(OUT / f"predictions_{fid}.csv")
        assert pred.source_id.tolist() == plan["val"] and len(pred) == (
            4000 if fid == -1 else 3200
        )
        test = real.loc[pred.source_id].reset_index()
        np.testing.assert_array_equal(test.sentiment, pred.sentiment)
        frozen = pd.read_csv(ROOT / "results" / f"reduced_predictions_{fid}.csv")
        columns = ["source_id", "sentiment"] + [
            n + suffix
            for n in ("base", "real", "original", "all_synth", "real_synth", "real_eq")
            for suffix in ("", "_noisy")
        ]
        pd.testing.assert_frame_equal(pred[columns], frozen[columns])
        entries = (
            res["test"] if fid == -1 else {k: v[fid] for k, v in res["cv"].items()}
        )
        assert (
            entries["manual"]["train_by_class"]
            == entries["little"]["train_by_class"]
            == {k: 100 + v for k, v in Counter(hand.sentiment).items()}
        )
        assert (
            entries["all_joint"]["train_rows"]
            == len(hand) + entries["all_synth"]["train_rows"]
        )
        assert all(
            entries[k]["steps"] == 6 * (300 + 2 * len(hand))
            for k in ("base_eq", "manual_eq", "little_eq", "joint")
        )
        assert entries["all_eq"]["steps"] == entries["all_joint"]["steps"]
        assert entries["real_eq"]["steps"] == entries["real_synth"]["steps"]
        if fid == -1:
            noisy = f.mix.typo_validation(test)
            for c in res["paired"]:
                assert c == compare(pred, c["reference"], c["treatment"])
        for name, m in entries.items():
            assert m["fold"] == fid and m["balanced"] and m["n_eval"] == len(test)
            assert sum(m["train_by_class"].values()) == m["train_rows"]
            assert (
                m["confusion"]
                == confusion_matrix(pred.sentiment, pred[name], labels=LABELS).tolist()
            )
            scores_by_class = f1_score(
                pred.sentiment, pred[name], average=None, labels=LABELS
            )
            np.testing.assert_allclose(
                scores_by_class, [m["f1_" + x] for x in LABELS], atol=1e-12
            )
            assert abs(scores_by_class.mean() - m["macro_f1"]) < 1e-12
            assert (
                abs(
                    f1_score(pred.sentiment, pred[name + "_noisy"], average="macro")
                    - m["noisy_macro_f1"]
                )
                < 1e-12
            )
            if fid == -1:
                assert not m["curve"]
                assert abs(m["macro_f1"] - scores.loc[name, "macro_f1"]) < 1e-8
                assert (
                    abs(
                        np.mean([a["macro_f1"] for a in res["cv"][name]])
                        - scores.loc[name, "cv_mean"]
                    )
                    < 1e-8
                )
                vec, model = joblib.load(OUT / f"{name}.joblib")
                assert model.t_ == m["steps"] + 1
                if name == "base":
                    x = vec.transform(test.review)
                    changed = vec.transform(noisy)
                    params = vec.get_params()
                assert vec.get_params() == params
                np.testing.assert_array_equal(model.predict(x), pred[name])
                np.testing.assert_array_equal(
                    model.predict(changed), pred[name + "_noisy"]
                )
            else:
                assert m["curve"][-1]["steps"] == m["steps"]
                assert abs(m["curve"][-1]["macro_f1"] - m["macro_f1"]) < 1e-12
                assert np.isfinite(
                    [[p["train_loss"], p["val_loss"]] for p in m["curve"]]
                ).all()
            total += 1
    print(
        f"Verified {total} clean + {total} noisy predictions, 14 models, 5 folds and holdout, {len(hand)} Ozon records, all paired comparisons."
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()
