"""Пилотное сравнение RuReviews с ручным пополнением и генерацией по цепям Маркова"""

from pathlib import Path
from collections import Counter
import hashlib
import json
import platform
import time

from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from . import rureviews_data as data
from . import rureviews_mix_experiment as mix
from .review_generation import generate

WORK = Path("data/final/text")
OUT = Path("reports/final")
MIX = WORK / "rureviews_mix.zip"
OZON = Path("data/annotation/reviews/ozon_snapshot.json")
SEED = 42
LABELS = data.CLASSES


def prepare():
    # Храним согласованные метки отдельно от исходных ответов разметчиков
    labels = dict(zip(("Отрицательный", "Нейтральный", "Положительный"), LABELS))
    rows = json.loads(OZON.read_text(encoding="utf8"))
    if any(r["annotator_1"] != r["annotator_2"] for r in rows):
        raise ValueError("This archive requires the reconciled Ozon snapshot")
    records = [
        {
            "source_id": f"ozon-{int(x['review_id']):03}",
            "review": x["review_text"],
            "sentiment": labels[x["annotator_1"]],
        }
        for x in rows
    ]
    # Проверяем, что состав исходного архива не изменился
    hashes = json.loads(Path("reports/rureviews_mix_20k/results.json").read_text())[
        "provenance"
    ]
    if data.file_hash(MIX) != hashes["archive_sha256"]:
        raise ValueError("Wrong RuReviews source archive")
    # Для сверки хеша сохраняем порядок полей, кодировку UTF-8 и переносы строк
    payload = "".join(
        json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in records
    ).encode("utf8")
    if hashlib.sha256(payload).hexdigest() != hashes["manual_sha256"]:
        raise ValueError("Ozon snapshot differs from experiment input")
    (WORK / "ozon_annotated.jsonl").write_bytes(payload)
    data.prepare(data.DATASET, WORK)
    return mix.load_inputs(WORK, MIX)


def synthesize(train, old, forbidden, quota, seed):
    remaining = {k: int(quota[k]) - int(old.sentiment.eq(k).sum()) for k in LABELS}
    rows, rejects = generate(train, remaining, forbidden, seed)
    result = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    keys = result.review.map(data.normalize)
    assert keys.is_unique and result.synthetic_id.is_unique
    assert result.sentiment.value_counts().to_dict() == dict(quota)
    assert result.method.isin(["synonym", "back_translation"]).mean() <= 0.25
    assert set(old.source_id) <= set(train.source_id)
    return result, dict(methods=dict(Counter(result.method)), rejects=rejects)


def export_reviews(small, full):
    # При пропусках pandas может преобразовать целочисленный seed в дробное число
    # Копируем записи напрямую, чтобы сохранить запрос и все 64 бита seed
    with ZipFile(MIX) as archive, archive.open("synthetic_reviews.jsonl") as source:
        originals = {x["synthetic_id"]: x for x in map(json.loads, source)}
    for frame, label in [(small, "small"), (full, "full")]:
        with (WORK / (label + ".jsonl")).open(
            "w", encoding="utf8", newline="\n"
        ) as out:
            for row in frame.itertuples():
                if row.method == "trigram":
                    item = dict(
                        synthetic_id=row.synthetic_id,
                        method=row.method,
                        source_id=None,
                        sentiment=row.sentiment,
                        review=row.review,
                        seed=int(row.synthetic_id.split("-")[1]),
                    )
                else:
                    item = originals[row.synthetic_id]
                    assert (item["review"], item["sentiment"]) == (
                        row.review,
                        row.sentiment,
                    )
                out.write(
                    json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
                )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    real, manual, legacy, provenance = prepare()
    mix.score_audit(MIX, Path("reports/rureviews_mix_20k/audit_labels.json"), WORK)
    (OUT / "audit_summary.json").write_bytes((WORK / "audit_summary.json").read_bytes())
    forbidden = (
        set(real.normalized)
        | set(manual.normalized)
        | set(legacy.review.map(data.normalize))
    )
    vectorizer = HashingVectorizer(
        analyzer="char", ngram_range=(3, 4), n_features=2**17, dtype=np.float32
    )
    stats = dict(
        seed=SEED,
        epochs=mix.EPOCHS,
        provenance=provenance,
        cv={},
        test={},
        generation={},
        packages=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
        ),
        script=data.file_hash(Path(__file__)),
        generator=data.file_hash(Path(__file__).with_name("review_generation.py")),
    )
    for fold in [0, 1, 2, 3, 4, None]:
        fid = -1 if fold is None else fold
        seed = SEED + fid + 1
        pool = data.training_rows(real, fold)
        valid = real.loc[real.fold.eq(fid)]
        small = mix.sample(pool, dict.fromkeys(LABELS, 100), seed)
        quota = manual.sentiment.value_counts().to_dict()
        available = legacy[legacy.source_id.isin(small.source_id)]
        # Преобразуем только отзывы из базы в 300 строк, долю преобразований ограничиваем 20 %
        transforms = available[available.method.isin(["synonym", "back_translation"])]
        picked = pd.concat(
            [
                transforms.sample(n=min(30, len(transforms)), random_state=seed),
                available[available.method.eq("llm")].head(3),
            ]
        )
        picked = (
            pd.concat([p.head(quota[k] - 1) for k, p in picked.groupby("sentiment")])
            if len(picked)
            else picked
        )
        started = time.perf_counter()
        little, details = synthesize(small, picked, forbidden, quota, seed + 1000)
        stats["generation"][str(fid)] = dict(small=details)
        # На каждом разбиении заново обучаем генератор только на обучающей части
        allowed = legacy[legacy.source_id.isin(pool.source_id)]
        big, details = synthesize(
            pool, allowed, forbidden, dict.fromkeys(LABELS, 30000), seed
        )
        stats["generation"][str(fid)].update(
            full=details, seconds=time.perf_counter() - started
        )
        assert not set(big.review.map(data.normalize)) & (
            set(real.normalized) | set(manual.normalized)
        )
        print("Generated", fid, details, flush=True)
        sets = [pool, manual, little, big, valid]
        all_data = pd.concat(sets, ignore_index=True)
        start = np.cumsum([0] + [len(d) for d in sets])
        base, hand, syn, full_syn, val = [
            all_data.iloc[a:b] for a, b in zip(start, start[1:])
        ]
        short = base.iloc[pd.Index(base.source_id).get_indexer(small.source_id)]
        assert len(short) == 300 and list(short.source_id) == list(small.source_id)
        assert not set(val.source_id) & set(base.source_id)
        ids = dict(
            small=short.source_id.tolist(),
            manual=hand.source_id.tolist(),
            pool=base.source_id.tolist(),
            valid=val.source_id.tolist(),
            inherited_small=picked.synthetic_id.tolist(),
            inherited_full=allowed.synthetic_id.tolist(),
        )
        data.write_json(WORK / f"split_{fid}.json", ids)
        features = vectorizer.transform(all_data.review)
        noisy = vectorizer.transform(mix.typo_validation(val))
        preds = val[["source_id", "sentiment"]].copy()
        for prefix, orig, addition in [("small", short, syn), ("full", base, full_syn)]:
            for suffix, parts in [
                ("base", [orig]),
                ("manual", [orig, hand]),
                ("synthetic", [orig, addition]),
                ("joint", [orig, hand, addition]),
            ]:
                name = prefix + "_" + suffix
                train = pd.concat(parts)
                estimator, numbers, curve, clean, damaged = mix.fit(
                    features, noisy, all_data, train, val
                )
                numbers.update(curve=curve, fold=fid)
                if fold is None:
                    preds[name] = clean
                    preds[name + "_noisy"] = damaged
                    numbers.update(
                        mix.paired_interval(
                            val.sentiment, preds[prefix + "_base"], preds[name]
                        )
                    )
                    numbers["confusion"] = confusion_matrix(
                        val.sentiment, clean, labels=LABELS
                    ).tolist()
                    stats["test"][name] = numbers
                    joblib.dump(
                        (vectorizer, estimator), WORK / (name + ".joblib"), compress=3
                    )
                else:
                    stats["cv"].setdefault(name, []).append(numbers)
                print(fid, name, round(numbers["macro_f1"], 5), flush=True)
        del features
        if fold is None:
            export_reviews(little, big)
            stats["full_sha256"] = data.file_hash(WORK / "full.jsonl")
            stats["perplexity"] = mix.perplexities(
                pool,
                valid,
                manual,
                big,
                methods=["synonym", "back_translation", "llm", "trigram"],
            )
            stats["typos"] = int(mix.typo_validation(val).ne(val.review).sum())
            preds.to_json(WORK / "predictions.jsonl", orient="records", lines=True)
        data.write_json(OUT / "reviews.json", stats)
    stats["complete"] = True
    data.write_json(OUT / "reviews.json", stats)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
