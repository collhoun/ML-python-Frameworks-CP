"""Сравнение выравнивания классов отбором и взвешиванием при одинаковом числе шагов"""

from collections import Counter
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from threadpoolctl import threadpool_limits

from .refresh import LABELS, ROOT, OUT, CLEAN, fit, f, save


def run():
    hand = pd.read_json(CLEAN, lines=True)
    dev = pd.read_json(ROOT / "real_20k.jsonl", lines=True)
    dev = dev[dev.fold >= 0].sort_values("source_id")
    frame = pd.concat([dev, hand], ignore_index=True)
    hand = frame.iloc[len(dev) :]
    vec = HashingVectorizer(
        analyzer="char", ngram_range=(3, 4), n_features=2**17, dtype=np.float32
    )
    x = vec.transform(frame.review)
    size = int(hand.sentiment.value_counts().min())
    total_steps = 6 * (300 + len(hand))
    cv = json.loads((OUT / "metrics.json").read_text())["reduced"]["cv"]
    runs = []
    for fid in range(5):
        plan = json.loads((OUT / f"fold_{fid}.json").read_text())
        train_ids = (
            frame[frame.source_id.isin(plan["small"])]
            .reset_index()
            .set_index("source_id")
        )
        small = frame.loc[train_ids.loc[plan["small"], "index"]]
        val = frame[frame.fold == fid]
        assert (
            val.source_id.tolist() == plan["val"]
            and val.index.intersection(small.index).empty
        )
        assert set(small.fold).isdisjoint({fid, -1}) and not val.fold.eq(-1).any()
        assert Counter(small.sentiment) == dict.fromkeys(LABELS, 100)
        noisy = vec.transform(f.mix.typo_validation(val))

        def trial(label, sample, balanced, seed):
            _, m, _, _ = fit(
                x, pd.concat([small, sample]), val, noisy, fid, balanced, total_steps
            )
            assert m["steps"] == total_steps
            runs.append(
                dict(
                    variant=label,
                    fold=fid,
                    draw=seed,
                    ozon=len(sample),
                    steps=total_steps,
                    macro_f1=m["macro_f1"],
                    f1_neutral=m["f1_neutral"],
                )
            )
            return m["macro_f1"]

        original = trial("all_weighted", hand, True, None)
        assert abs(original - cv["manual"][fid]["macro_f1"]) < 1e-12
        trial("all_unweighted", hand, False, None)
        for seed in range(100, 110):
            # После отбора сохраняем порядок строк, чтобы не менять последовательность шагов SGD
            sample = f.mix.sample(hand, dict.fromkeys(LABELS, size), seed).sort_index()
            assert Counter(sample.sentiment) == dict.fromkeys(LABELS, size)
            trial("trim_equal", sample, True, seed)
    results = pd.DataFrame(runs)
    results.to_csv(OUT / "balance_runs.csv", index=False)
    by_fold = results.groupby(["variant", "fold"])[["macro_f1", "f1_neutral"]].mean()
    avg = by_fold.groupby("variant").mean()
    save(
        OUT / "balance.json",
        dict(
            steps=total_steps,
            split="development_only",
            folds=5,
            draws=10,
            retained_per_class=size,
            dropped=len(hand) - 3 * size,
            means=avg.to_dict(orient="index"),
            folds_summary=by_fold.reset_index().to_dict(orient="records"),
        ),
    )
    print(avg)
    print(by_fold["macro_f1"].unstack("variant"))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
