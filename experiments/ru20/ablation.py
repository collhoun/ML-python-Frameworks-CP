"""Сравнение способов генерации при одинаковом числе шагов SGD на проверочных разбиениях"""

import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from threadpoolctl import threadpool_limits
from .train import fit, OUT, METHODS, f
from .generate import ROOT


def main():
    real = pd.read_json(ROOT / "real_20k.jsonl", lines=True)
    real.fold = real.fold.astype(int)
    added = pd.read_json(ROOT / "synthetic_20k.jsonl", lines=True)
    info = json.loads((OUT / "metrics.json").read_text())["reduced"]
    real = real[real.fold >= 0].sort_values("source_id")
    data = pd.concat([real, added], ignore_index=True)
    vec = HashingVectorizer(
        analyzer="char", ngram_range=(3, 4), n_features=2**17, dtype=np.float32
    )
    x = vec.transform(data.review)
    results = {}
    for fid in range(5):
        train = data[data.fold != fid]
        base = train[train.synthetic_id.isna()]
        val = data[(data.fold == fid) & data.synthetic_id.isna()]
        assert len(val) == 3200 and len(base) == 12800 and len(train) == 28800
        assert set(train.source_id.dropna()).isdisjoint(val.source_id)
        noisy = vec.transform(f.mix.typo_validation(val))
        quota = (
            train[train.method.eq("back_translation")]
            .sentiment.value_counts()
            .to_dict()
        )
        assert sum(quota.values()) == 1600
        for name in (
            *METHODS,
            "both_transforms",
            "real_eq",
            "real_synth",
            "qwen_1600",
            "synonym_1600",
        ):
            if name in ("real_eq", "real_synth"):
                stats = info["cv"][name][fid]
            elif name.endswith("_1600"):
                group = train[train.method.eq(name.removesuffix("_1600"))]
                selected = f.mix.sample(group, quota, 42 + fid)
                dataset = train[
                    train.synthetic_id.isna() | train.index.isin(selected.index)
                ]
                assert len(dataset) == 14400
                _, stats, _, _ = fit(x, dataset, val, noisy, fid, True, 172800)
            else:
                subset = METHODS[1:] if name == "both_transforms" else [name]
                dataset = train[train.synthetic_id.isna() | train.method.isin(subset)]
                _, stats, _, _ = fit(x, dataset, val, noisy, fid, True, 172800)
            assert stats["steps"] == 172800
            results.setdefault(name, []).append(
                {
                    k: stats[k]
                    for k in (
                        "fold",
                        "train_rows",
                        "steps",
                        "macro_f1",
                        "f1_negative",
                        "f1_neutral",
                        "f1_positive",
                    )
                }
            )
        print(
            fid,
            {k: round(g[-1]["macro_f1"], 4) for k, g in results.items()},
            flush=True,
        )
    out = {
        name: {
            "folds": rows,
            "mean": {
                k: float(np.mean([x[k] for x in rows]))
                for k in ["macro_f1", "f1_negative", "f1_neutral", "f1_positive"]
            },
        }
        for name, rows in results.items()
    }
    print({k: v["mean"] for k, v in out.items()})
    (OUT / "ablation.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
