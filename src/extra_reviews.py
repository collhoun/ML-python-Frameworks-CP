"""Опыты с полной синтетической добавкой к малой базе и обучением генератора на каждом разбиении"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from threadpoolctl import threadpool_limits

from . import final_reviews as f


def run():
    work = f.WORK
    real, manual, legacy, provenance = f.mix.load_inputs(work, f.MIX)
    old = json.loads((f.OUT / "reviews.json").read_text())
    assert old["provenance"] == provenance
    assert old["full_sha256"] == f.data.file_hash(work / "full.jsonl")
    forbidden = (
        set(real.normalized)
        | set(manual.normalized)
        | set(legacy.review.map(f.data.normalize))
    )
    vectorizer = HashingVectorizer(
        analyzer="char", ngram_range=(3, 4), n_features=2**17, dtype=np.float32
    )
    out = dict(
        cv={},
        test={},
        seed=f.SEED,
        epochs=f.mix.EPOCHS,
        script=f.data.file_hash(Path(__file__)),
        splits={},
        generated={},
        full_sha256=old["full_sha256"],
    )
    for fid in [0, 1, 2, 3, 4, -1]:
        path = work / f"split_{fid}.json"
        ids = json.loads(path.read_text())
        out["splits"][str(fid)] = f.data.file_hash(path)
        pool = f.data.training_rows(real, None if fid == -1 else fid)
        val = real[real.fold == fid]
        assert (
            list(pool.source_id) == ids["pool"] and list(val.source_id) == ids["valid"]
        )
        assert list(manual.source_id) == ids["manual"]
        base = pool.set_index("source_id", drop=False).loc[ids["small"]]
        assert len(base) == 300 and set(base.source_id).isdisjoint(val.source_id)
        allowed = legacy[legacy.source_id.isin(pool.source_id)]
        assert list(allowed.synthetic_id) == ids["inherited_full"]
        if fid == -1:
            big = pd.read_json(work / "full.jsonl", lines=True)
        else:
            big, details = f.synthesize(
                pool,
                allowed,
                forbidden,
                dict.fromkeys(f.LABELS, 30000),
                f.SEED + fid + 1,
            )
            assert details == old["generation"][str(fid)]["full"]
        assert len(big) == 90000 and set(big.review.map(f.data.normalize)).isdisjoint(
            val.normalized
        )
        out["generated"][str(fid)] = hashlib.sha256(
            "\n".join(big.review).encode()
        ).hexdigest()
        frame = pd.concat([base, manual, big, val], ignore_index=True)
        valid = frame.iloc[-len(val) :]
        features = vectorizer.transform(frame.review)
        noisy = vectorizer.transform(f.mix.typo_validation(valid))
        preds = valid[["source_id", "sentiment"]].copy()
        for case, hand in [("small_all_joint", True), ("small_all_syn", False)]:
            train = frame.iloc[: -len(val)]
            if not hand:
                train = train.drop(index=range(len(base), len(base) + len(manual)))
            estimator, metrics, curve, clean, bad = f.mix.fit(
                features, noisy, frame, train, valid
            )
            metrics.update(curve=curve, fold=fid)
            if fid == -1:
                out["test"][case] = metrics
                preds[case], preds[case + "_noisy"] = clean, bad
                joblib.dump(
                    (vectorizer, estimator), work / (case + ".joblib"), compress=3
                )
            else:
                out["cv"].setdefault(case, []).append(metrics)
            print(
                fid,
                case,
                len(train),
                metrics["macro_f1"],
                metrics["noisy_macro_f1"],
                flush=True,
            )
        del features
    preds.to_json(work / "extra_predictions.jsonl", lines=True, orient="records")
    f.data.write_json(f.OUT / "extra_reviews.json", out)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
