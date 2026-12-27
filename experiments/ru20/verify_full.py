"""Проверка результатов на полном тесте и сравнение прогнозов на общих примерах"""

from collections import Counter
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from threadpoolctl import threadpool_limits
from .full import OUT, SMALL, LABELS, CASES, PAIRS, FOLDS, data, split, f, read, compare
from pathlib import Path
from src.run_sources import verify_input


def verify():
    meta = read(OUT / "metrics.json")
    assert meta["seed"] == 42 and meta["epochs"] == 6
    for filename, digest in meta["hashes"].items():
        verify_input(Path(filename), digest)
    real, hand, gen = data()
    visited = []
    scores = pd.read_csv(OUT / "scores.csv").set_index("experiment")
    assert list(scores.index) == list(CASES)
    for fid in FOLDS:
        val, plan = split(real, hand, gen, fid)
        if fid != -1:
            visited.extend(val.source_id)
        pred = pd.read_csv(OUT / f"predictions_{fid}.csv")
        assert pred.source_id.tolist() == val.source_id.tolist()
        np.testing.assert_array_equal(pred.sentiment, val.sentiment)
        old = pd.read_csv(SMALL / f"predictions_{fid}.csv")
        aligned = pred.set_index("source_id").loc[old.source_id]
        np.testing.assert_array_equal(aligned.base, old.original)
        if fid == -1:
            assert [compare(pred, a, b) for a, b in PAIRS] == meta["paired"]
            mat = damaged = None
            noisy = f.mix.typo_validation(val)
            assert (noisy != val.review).sum() == meta["corruptions"]["-1"]
        for key in CASES:
            item = meta["test"][key] if fid == -1 else meta["cv"][key][fid]
            assert item["fold"] == fid and item["n_eval"] == len(val)
            assert item["train_by_class"] == dict(
                Counter(pd.concat(plan[key]).sentiment)
            )
            assert item["train_rows"] == sum(map(len, plan[key]))
            budget = plan["all_synth"] if key == "base_eq" else plan[key]
            assert item["steps"] == 6 * sum(map(len, budget))
            assert (
                item["confusion"]
                == confusion_matrix(pred.sentiment, pred[key], labels=LABELS).tolist()
            )
            scores_k = f1_score(pred.sentiment, pred[key], labels=LABELS, average=None)
            np.testing.assert_allclose(
                scores_k, [item["f1_" + c] for c in LABELS], atol=1e-12
            )
            for suffix, metric in [("", "macro_f1"), ("_noisy", "noisy_macro_f1")]:
                assert (
                    abs(
                        f1_score(pred.sentiment, pred[key + suffix], average="macro")
                        - item[metric]
                    )
                    < 1e-12
                )
            if fid != -1:
                curve = item["curve"]
                assert len(curve) == (8 if key == "base_eq" else 6)
                assert np.isfinite(
                    [[v["val_loss"], v["train_loss"]] for v in curve]
                ).all()
                assert abs(curve[-1]["macro_f1"] - item["macro_f1"]) < 1e-12
                continue
            assert (
                abs(
                    f1_score(old.sentiment, aligned[key], average="macro")
                    - meta["common"][key]
                )
                < 1e-12
            )
            assert int((pred[key] != pred.base).sum()) == meta["different"][key]
            assert abs(scores.loc[key, "macro_f1"] - item["macro_f1"]) < 1e-8
            assert (
                abs(
                    scores.loc[key, "cv_mean"]
                    - np.mean([r["macro_f1"] for r in meta["cv"][key]])
                )
                < 1e-8
            )
            vec, model = joblib.load(OUT / (key + ".joblib"))
            assert model.t_ == 1 + item["steps"]
            if mat is None:
                mat, damaged = vec.transform(val.review), vec.transform(noisy)
                params = vec.get_params()
            assert params == vec.get_params()
            np.testing.assert_array_equal(model.predict(mat), pred[key])
            np.testing.assert_array_equal(model.predict(damaged), pred[key + "_noisy"])
    assert len(set(visited)) == len(visited) == 67712 and set(visited) == set(
        real[real.fold >= 0].source_id
    )
    print(
        "Verified all 67712 out-of-fold rows, 16928 test rows, 7 estimators, clean/noisy metrics, shared baseline and paired intervals."
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()
