"""Сравнение моделей на фиксированных разбиениях с построением кривых по проверочным данным"""

import json
import platform
import time
from pathlib import Path
from collections import Counter
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from src import final_reviews as f
from .generate import LABELS, ROOT, SOURCE
from .assemble import verify

OUT = ROOT / "results"
OLD = Path("reports/final/reviews.json")
METHODS = ("qwen", "synonym", "back_translation")


def save(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def small_mix(big, small, manual, seed):
    # В раннем опыте на 150 примерах преобразуем только отзывы из базы в 300 строк
    quota = manual.sentiment.value_counts().to_dict()
    eligible = big[big.source_id.isin(small.source_id)]
    parts = []
    for method, n in zip(METHODS[1:], (22, 15)):
        p = eligible[eligible.method.eq(method)].sample(n=n, random_state=seed)
        parts.append(p)
        for k, v in Counter(p.sentiment).items():
            quota[k] -= v
    parts.append(f.mix.sample(big[big.method.eq("qwen")], quota, seed))
    result = pd.concat(parts).sample(frac=1, random_state=seed)
    assert Counter(result.sentiment) == Counter(manual.sentiment)
    assert len(result) == 150 and result.synthetic_id.is_unique
    return result


def fit(x, train, val, noisy, fold, balanced, budget):
    estimator = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        learning_rate="constant",
        eta0=0.1,
        average=True,
        random_state=42,
    )
    rng = np.random.default_rng(42)
    y = train.sentiment.to_numpy()
    truth = val.sentiment.to_numpy()
    w = compute_sample_weight("balanced", y).astype(np.float32) if balanced else None
    index = train.index.to_numpy()
    steps = budget if budget else 6 * len(train)
    done = 0
    curve = []
    duration = 0.0
    xv = x[val.index]
    while done < steps:
        ix = rng.permutation(len(y))[: steps - done]
        start = time.perf_counter()
        estimator.partial_fit(
            x[index[ix]],
            y[ix],
            classes=LABELS,
            sample_weight=w[ix] if balanced else None,
        )
        duration += time.perf_counter() - start
        done += len(ix)
        if fold != -1:
            # Для сравнения считаем потери без весов классов, даже если веса заданы при обучении
            curve.append(
                dict(
                    steps=done,
                    epoch=done / len(y),
                    train_loss=float(
                        log_loss(y, estimator.predict_proba(x[index]), labels=LABELS)
                    ),
                    val_loss=float(
                        log_loss(truth, estimator.predict_proba(xv), labels=LABELS)
                    ),
                    macro_f1=f.mix.sentiment_scores(truth, estimator.predict(xv))[
                        "macro_f1"
                    ],
                )
            )
    assert estimator.t_ == done + 1
    clean = estimator.predict(xv)
    dirty = estimator.predict(noisy)
    score = f.mix.sentiment_scores(truth, clean)
    damaged = f.mix.sentiment_scores(truth, dirty)["macro_f1"]
    stats = dict(
        fold=fold,
        train_rows=len(train),
        n_eval=len(truth),
        balanced=balanced,
        train_by_class=dict(Counter(y)),
        steps=done,
        epochs=done / len(y),
        fit_seconds=duration,
        peak_memory_mib=f.mix.peak_memory_mib(),
        curve=curve,
        **score,
        noisy_macro_f1=damaged,
        drop_with_typos=score["macro_f1"] - damaged,
        confusion=confusion_matrix(truth, clean, labels=LABELS).tolist(),
    )
    return estimator, stats, clean, dirty


def compare(preds, reference, treatment):
    truth = preds.sentiment
    diff = (
        f.mix.sentiment_scores(truth, preds[treatment])["macro_f1"]
        - f.mix.sentiment_scores(truth, preds[reference])["macro_f1"]
    )
    return dict(
        reference=reference,
        treatment=treatment,
        delta=diff,
        **f.mix.paired_interval(truth, preds[reference], preds[treatment]),
    )


def run_fold(real, manual, synth, ids, fid, old, stats):
    seed = 43 + fid
    # Хеширование позволяет получить общую матрицу признаков без меток и частот корпуса
    pool = real.loc[(real.fold >= 0) & (real.fold != fid)]
    validation = real.loc[real.fold == fid]
    added = synth[synth.fold != fid]
    frames = (pool, manual, added, validation)
    data = pd.concat(frames, ignore_index=True)
    b = np.cumsum([0] + [len(v) for v in frames])
    full, hand, big, full_val = [data.iloc[i:j] for i, j in zip(b, b[1:])]
    base = full[full.source_id.isin(ids)]
    val = full_val[full_val.source_id.isin(ids)]
    small = f.mix.sample(base, dict.fromkeys(LABELS, 100), seed)
    little = small_mix(big, small, hand, seed)
    assert set(big.source_id.dropna()) <= set(base.source_id)
    assert set(full.source_id).isdisjoint(full_val.source_id)
    assert set(hand.source_id).isdisjoint(full_val.source_id)
    assert len(big) == len(base) * 5 // 4
    assert len(val) == (4000 if fid == -1 else 3200)
    save(
        f"fold_{fid}.json",
        dict(
            small=small.source_id.tolist(),
            hand=hand.source_id.tolist(),
            little=little.synthetic_id.tolist(),
            base=base.source_id.tolist(),
            val=val.source_id.tolist(),
            big=big.synthetic_id.tolist(),
        ),
    )
    vec = HashingVectorizer(
        analyzer="char", ngram_range=(3, 4), n_features=2**17, dtype=np.float32
    )
    x = vec.transform(data.review)
    controls = {}
    for size, evaluation, balanced in [
        ("reduced", val, True),
        ("full", full_val, False),
    ]:
        if size == "reduced":
            # Дополнительно к шести составам проверяем число шагов и совместный эффект добавок
            jobs = {
                "base": ([small], 0),
                "manual": ([small, hand], 0),
                "little": ([small, little], 0),
                "all_joint": ([small, hand, big], 0),
                "all_synth": ([small, big], 0),
                "real": ([base], 0),
                "original": ([full], 0),
                "real_synth": ([base, big], 0),
                "joint": ([small, hand, little], 0),
                "base_eq": ([small], 3600),
                "manual_eq": ([small, hand], 3600),
                "little_eq": ([small, little], 3600),
                "real_eq": ([base], 6 * (len(base) + len(big))),
                "all_eq": ([small, big], 6 * (len(small) + len(hand) + len(big))),
            }
            contrasts = [
                ("base", "manual"),
                ("base", "little"),
                ("manual", "little"),
                ("all_synth", "all_joint"),
                ("all_eq", "all_joint"),
                ("base_eq", "manual_eq"),
                ("base_eq", "little_eq"),
                ("base_eq", "joint"),
                ("real", "real_synth"),
                ("real", "original"),
                ("real_eq", "real_synth"),
            ]
        else:
            matched = 6 * (len(full) + 90000)
            jobs = {
                "real": ([full], 0),
                "real_synth": ([full, big], 0),
                "real_eq": ([full], 6 * (len(full) + len(big))),
                "real_long": ([full], matched),
                "synth_long": ([full, big], matched),
            }
            contrasts = [
                ("real", "real_synth"),
                ("real_eq", "real_synth"),
                ("real_long", "synth_long"),
                ("real_long", "legacy"),
                ("legacy", "synth_long"),
            ]
        res = stats[size]
        predicted = evaluation[["source_id", "sentiment"]].copy()
        noisy = vec.transform(f.mix.typo_validation(evaluation))
        res["corruptions"][str(fid)] = int(
            (f.mix.typo_validation(evaluation) != evaluation.review).sum()
        )
        for name, (parts, budget) in jobs.items():
            train = pd.concat(parts)
            assert (
                train.index.is_unique
                and not train.index.intersection(evaluation.index).size
            )
            model, metrics, clean, dirty = fit(
                x, train, evaluation, noisy, fid, balanced, budget
            )
            if size == "full" and name == "real":
                frozen = (
                    old["test"]["full_base"]
                    if fid == -1
                    else old["cv"]["full_base"][fid]
                )
                assert abs(metrics["macro_f1"] - frozen["macro_f1"]) < 1e-10
            predicted[name] = clean
            predicted[name + "_noisy"] = dirty
            if fid == -1:
                res["test"][name] = metrics
                joblib.dump((vec, model), OUT / f"{size}_{name}.joblib", compress=3)
            else:
                res["cv"].setdefault(name, []).append(metrics)
            controls[size + "_" + name] = round(metrics["macro_f1"], 5)
        if size == "full":
            if fid == -1:
                legacy = (
                    pd.read_json(SOURCE / "predictions.jsonl", lines=True)
                    .set_index("source_id")
                    .loc[predicted.source_id]
                )
                assert list(legacy.sentiment) == list(predicted.sentiment) and list(
                    legacy.full_base
                ) == list(predicted.real)
                predicted["legacy"] = legacy.full_synthetic.to_numpy()
                predicted["legacy_noisy"] = legacy.full_synthetic_noisy.to_numpy()
                frozen = old["test"]["full_synthetic"]
                assert (
                    abs(
                        f.mix.sentiment_scores(predicted.sentiment, predicted.legacy)[
                            "macro_f1"
                        ]
                        - frozen["macro_f1"]
                    )
                    < 1e-10
                )
                res["test"]["legacy"] = dict(
                    macro_f1=frozen["macro_f1"],
                    steps=frozen["train_rows"] * 6,
                    train_rows=frozen["train_rows"],
                    frozen=True,
                )
            else:
                frozen = old["cv"]["full_synthetic"][fid]
                assert (
                    frozen["fold"] == fid and frozen["train_rows"] == len(full) + 90000
                )
                res["cv"].setdefault("legacy", []).append(
                    dict(
                        fold=fid,
                        macro_f1=frozen["macro_f1"],
                        steps=frozen["train_rows"] * 6,
                        frozen=True,
                    )
                )
        predicted.to_csv(OUT / f"{size}_predictions_{fid}.csv", index=False)
        if fid == -1:
            res["paired"] = [compare(predicted, a, b) for a, b in contrasts]
            res["perplexity"] = f.mix.perplexities(
                base if balanced else full, evaluation, hand, big, methods=METHODS
            )
            res["cv_mean"] = {
                k: float(np.mean([v["macro_f1"] for v in vals]))
                for k, vals in res["cv"].items()
            }
    print(fid, controls, flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    real, manual, _, provenance = f.mix.load_inputs(SOURCE, f.MIX)
    old = json.loads(OLD.read_text())
    assert old["provenance"] == provenance and old["epochs"] == 6 and old["seed"] == 42
    ids = set(json.loads((ROOT / "real_ids.json").read_text()))
    path = ROOT / "synthetic_20k.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    verify(rows)
    synth = pd.DataFrame(rows)
    stats = dict(
        seed=42,
        packages={
            p: version(p)
            for p in (
                "numpy",
                "scipy",
                "pandas",
                "scikit-learn",
                "joblib",
                "threadpoolctl",
            )
        },
        python=platform.python_version(),
        provenance=provenance,
        hashes={
            p.name: f.data.file_hash(p)
            for p in [
                path,
                ROOT / "real_ids.json",
                OLD,
                SOURCE / "predictions.jsonl",
                Path(__file__),
            ]
        },
    )
    for size in ["reduced", "full"]:
        stats[size] = dict(cv={}, test={}, corruptions={})
    with threadpool_limits(limits=1):
        for fid in (0, 1, 2, 3, 4, -1):
            run_fold(real, manual, synth, ids, fid, old, stats)
            save("metrics.json", stats)


if __name__ == "__main__":
    run()
