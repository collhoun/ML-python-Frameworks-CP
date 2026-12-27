"""Обучение с нуля на полной выборке RuReviews с отдельным тестом"""

from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import (
    f1_score,
    confusion_matrix,  # noqa: F401  исходный импорт для сверки с запуском
)
from threadpoolctl import threadpool_limits

from .refresh import (
    OUT as SMALL,
    CURRENT,
    SOURCE,
    ROOT,
    CLEAN,
    LABELS,  # noqa: F401  сохраняем исходный порядок импортов
    f,
    fit,
    compare,
    save,
)
from .verify_current import check_data, read

OUT = CURRENT / "full"
MAIN = ("base", "manual", "little", "all_joint", "all_synth", "joint")
CASES = MAIN + ("base_eq",)
PAIRS = [("base", name) for name in MAIN[1:]] + [
    ("little", "manual"),
    ("all_synth", "all_joint"),
    ("base_eq", "all_synth"),
]
FOLDS = (0, 1, 2, 3, 4, -1)


def data():
    info = read(SMALL / "metrics.json")
    real, _, gen, hand = check_data(info)
    real = real.reset_index()
    hand.index += len(real)
    gen = gen.reset_index()
    gen.index += len(real) + len(hand)
    return real, hand, gen


def split(real, hand, gen, fid):
    full = f.data.training_rows(real, fid)
    val = real[real.fold == fid]
    plan = read(SMALL / f"fold_{fid}.json")
    big = gen[gen.fold != fid]
    indices = pd.Series(gen.index, index=gen.synthetic_id)
    little = gen.loc[indices.loc[plan["little"]].to_numpy()]
    assert len(val) in ((16928,) if fid == -1 else (13542, 13543))
    assert len(full) + (0 if fid == -1 else len(val)) == 67712
    assert set(full.source_id).isdisjoint(real[real.fold == -1].source_id)
    assert set(val.source_id).isdisjoint(full.source_id)
    assert set(big.source_id.dropna()) <= set(full.source_id)
    assert big.synthetic_id.tolist() == plan["big"]
    assert little.synthetic_id.tolist() == plan["little"]
    assert hand.source_id.tolist() == plan["hand"]
    assert Counter(little.sentiment) == Counter(hand.sentiment)
    assert len(hand) == 180 and len(big) == (20000 if fid == -1 else 16000)
    return val, {
        "base": [full],
        "manual": [full, hand],
        "little": [full, little],
        "all_joint": [full, hand, big],
        "all_synth": [full, big],
        "joint": [full, hand, little],
        "base_eq": [full],
    }


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    real, hand, gen = data()
    vec = HashingVectorizer(
        analyzer="char", ngram_range=(3, 4), n_features=2**17, dtype=np.float32
    )
    text = pd.concat([d.review for d in (real, hand, gen)])
    assert list(text.index) == list(range(len(text)))
    x = vec.transform(text)
    stats = dict(
        seed=42,
        epochs=6,
        cv={k: [] for k in CASES},
        test={},
        corruptions={},
        hashes={
            str(p): f.data.file_hash(p)
            for p in [
                SOURCE / "split.csv",
                ROOT / "synthetic_20k.jsonl",
                CLEAN,
                Path("experiments/ru20/full.py"),
                Path("experiments/ru20/train.py"),
                *[SMALL / f"fold_{i}.json" for i in FOLDS],
            ]
        },
    )
    for fid in FOLDS:
        val, plan = split(real, hand, gen, fid)
        pred = val[["source_id", "sentiment"]].copy()
        noisy_text = f.mix.typo_validation(val)
        noisy = vec.transform(noisy_text)
        stats["corruptions"][str(fid)] = int((noisy_text != val.review).sum())
        matched_steps = sum(map(len, plan["all_synth"])) * 6
        for name, frames in plan.items():
            train = pd.concat(frames)
            assert train.index.is_unique and train.index.intersection(val.index).empty
            model, m, plain, dirty = fit(
                x,
                train,
                val,
                noisy,
                fid,
                True,
                matched_steps if name == "base_eq" else 0,
            )
            pred[name] = plain
            pred[name + "_noisy"] = dirty
            if fid == -1:
                stats["test"][name] = m
                joblib.dump((vec, model), OUT / (name + ".joblib"), compress=3)
            else:
                stats["cv"][name].append(m)
            print(fid, name, len(train), len(val), round(m["macro_f1"], 6), flush=True)
        pred.to_csv(OUT / f"predictions_{fid}.csv", index=False)
        common = pd.read_csv(SMALL / f"predictions_{fid}.csv")
        aligned = pred.set_index("source_id").loc[common.source_id].reset_index()
        np.testing.assert_array_equal(aligned.base, common.original)
        np.testing.assert_array_equal(aligned.sentiment, common.sentiment)
        if fid == -1:
            stats["paired"] = [compare(pred, a, b) for a, b in PAIRS]
            stats["common"] = {
                name: float(f1_score(aligned.sentiment, aligned[name], average="macro"))
                for name in CASES
            }
            stats["different"] = {
                name: int((pred[name] != pred.base).sum()) for name in CASES
            }
    save(OUT / "metrics.json", stats)
    scores = []
    for k, m in stats["test"].items():
        vals = [i["macro_f1"] for i in stats["cv"][k]]
        scores.append(
            dict(
                experiment=k,
                train=m["train_rows"],
                steps=m["steps"],
                test=m["n_eval"],
                cv_mean=np.mean(vals),
                cv_sd=np.std(vals, ddof=1),
                macro_f1=m["macro_f1"],
                noisy_macro_f1=m["noisy_macro_f1"],
                common_4000=stats["common"][k],
                predictions_changed=stats["different"][k],
                **{n: m[n] for n in m if n.startswith("f1_")},
            )
        )
    pd.DataFrame(scores).to_csv(OUT / "scores.csv", index=False, float_format="%.8f")
    pd.DataFrame(stats["paired"]).to_csv(
        OUT / "comparisons.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(
        [
            {"experiment": k, "fold": m["fold"], **epoch}
            for k in CASES
            for m in stats["cv"][k]
            for epoch in m["curve"]
        ]
    ).to_csv(OUT / "losses.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
