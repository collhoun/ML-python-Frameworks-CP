"""Обновление сравнения на подвыборке из 20 000 отзывов с учётом согласованных меток Ozon"""

from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from threadpoolctl import threadpool_limits

from .train import LABELS, ROOT, SOURCE, METHODS, f, fit, compare

CURRENT = Path("data/ru20_final")
OUT = CURRENT / "results"
SHEET = CURRENT / "sheet.json"
CLEAN = CURRENT / "ozon_clean.jsonl"
MAPPING = dict(zip(("Отрицательный", "Нейтральный", "Положительный"), LABELS))
MAIN = ("base", "manual", "little", "all_joint", "all_synth", "original")
CONTRASTS = [
    ("base", "manual"),
    ("base", "little"),
    ("little", "manual"),
    ("base", "all_synth"),
    ("base", "all_joint"),
    ("all_synth", "all_joint"),
    ("all_eq", "all_joint"),
    ("base_eq", "manual_eq"),
    ("base_eq", "little_eq"),
    ("base_eq", "joint"),
    ("real", "real_synth"),
    ("real", "original"),
    ("real_eq", "real_synth"),
]


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def agreed():
    sheet = json.loads(SHEET.read_text())
    entries = []
    seen = set()
    listings = sheet.get("listing_only", {})
    observed = set()
    for row in sheet["rows"]:
        uid = row["review_id"]
        url = urlsplit(row["source_url"])
        ids = parse_qs(url.query, keep_blank_values=True).get("ruuid", [])
        if url.scheme != "https" or url.hostname not in {"ozon.ru", "www.ozon.ru"}:
            raise ValueError(f"Check source URL for row {uid}")
        if len(ids) == 1:
            key = ("review", str(UUID(ids[0])))
        elif (
            not url.query
            and not url.fragment
            and re.fullmatch(r"/product/[^/]*[0-9]+/reviews/?", url.path)
            and listings.get(str(uid)) == row["source_url"]
        ):
            # Ссылки на карточку товара сохраняем без подстановки номера отзыва
            key = (
                "listing",
                url.path.rstrip("/"),
                f.data.normalize(row["review_text"]),
            )
            observed.add(str(uid))
        else:
            raise ValueError(f"Missing or ambiguous review reference for row {uid}")
        if key in seen:
            raise ValueError(f"Duplicate source for row {uid}")
        seen.add(key)
        labels = [row[k] for k in ("annotator_1", "annotator_2", "final_label")]
        if any(x not in MAPPING for x in labels) or (
            labels[0] == labels[1] != labels[2]
        ):
            raise ValueError(f"Check consensus for row {uid}")
        entries.append(
            dict(
                source_id=f"ozon-{int(uid):03}",
                review=row["review_text"],
                sentiment=MAPPING[labels[2]],
            )
        )
    if observed != set(listings):
        raise ValueError("The list of source limitations is out of date")
    annotated = pd.DataFrame(entries).sort_values("source_id")
    return annotated, sheet["modified_time"]


def load_inputs():
    real = f.data.read_manifest(SOURCE)
    synth = pd.read_json(ROOT / "synthetic_20k.jsonl", lines=True)
    sub = set(json.loads((ROOT / "real_ids.json").read_text()))
    assert len(sub) == len(synth) == 20000 and len(real) == 84640
    assert synth.synthetic_id.is_unique
    assert Counter(synth.method) == dict(
        qwen=15000, synonym=3000, back_translation=2000
    )
    assert set(synth.fold) == set(range(5))
    raw, modified = agreed()
    annotated = CURRENT / "ozon_annotated.jsonl"
    raw.to_json(annotated, orient="records", lines=True, force_ascii=False)
    clean, excluded = f.mix.prepare_manual(annotated, set(real.normalized))
    keys = synth.review.map(f.data.normalize)
    assert keys.is_unique and "" not in keys.values
    assert set(keys).isdisjoint(real.normalized) and set(keys).isdisjoint(
        clean.normalized
    )
    clean[["source_id", "review", "sentiment"]].to_json(
        CLEAN, orient="records", lines=True, force_ascii=False
    )
    snapshot = json.loads(SHEET.read_text())
    audit = dict(
        sheet_modified=modified,
        listing_only_ids=sorted(int(k) for k in snapshot.get("listing_only", {})),
        missing_rating_ids=[
            r["review_id"] for r in snapshot["rows"] if r["rating"] is None
        ],
        raw=dict(Counter(raw.sentiment)),
        clean=dict(Counter(clean.sentiment)),
        usable=len(clean),
        excluded=excluded,
        deficit_to_50={
            s: max(0, 50 - int((clean.sentiment == s).sum())) for s in LABELS
        },
        final_labels_only=True,
        independent_agreement_estimated=False,
    )
    save(CURRENT / "selection.json", audit)
    print(audit, flush=True)
    clean = clean.reset_index(drop=True)
    clean.index += len(real)
    synth.index += len(real) + len(clean)
    return real, clean, synth, sub, audit


def matched(big, small, manual, seed):
    # Проверяем, что исходники преобразованных отзывов входят в 300 обучающих примеров
    n = len(manual)
    remaining = Counter(manual.sentiment)
    eligible = big[big.source_id.isin(small.source_id)]
    parts = []
    for method, k in zip(METHODS[1:], (3 * n // 20, n // 10)):
        rows = eligible[eligible.method == method].sample(n=k, random_state=seed)
        parts.append(rows)
        remaining.subtract(rows.sentiment)
    if min(remaining.values()) < 0:
        raise ValueError("Cannot match the agreed class counts under these quotas")
    parts.append(f.mix.sample(big[big.method == "qwen"], remaining, seed))
    result = pd.concat(parts).sample(frac=1, random_state=seed)
    assert Counter(result.sentiment) == Counter(manual.sentiment)
    assert result.synthetic_id.is_unique and result.method.ne("qwen").sum() * 4 <= n
    return result


def run_fold(real, hand, synth, ids, fid, x, vec, stats):
    seed = 43 + fid
    full = f.data.training_rows(real, fid)
    base = full[full.source_id.isin(ids)]
    val = real[(real.fold == fid) & real.source_id.isin(ids)]
    big = synth[synth.fold != fid]
    small = f.mix.sample(base, dict.fromkeys(LABELS, 100), seed)
    little = matched(big, small, hand, seed)
    assert len(val) == (4000 if fid == -1 else 3200)
    assert set(big.source_id.dropna()) <= set(base.source_id)
    assert len(big) == len(base) * 5 // 4
    plan = dict(
        small=small.source_id.tolist(),
        hand=hand.source_id.tolist(),
        little=little.synthetic_id.tolist(),
        big=big.synthetic_id.tolist(),
        base=base.source_id.tolist(),
        val=val.source_id.tolist(),
    )
    save(OUT / f"fold_{fid}.json", plan)
    common_steps = 6 * (len(small) + 2 * len(hand))
    jobs = {
        "base": ([small], 0),
        "manual": ([small, hand], 0),
        "little": ([small, little], 0),
        "all_joint": ([small, hand, big], 0),
        "all_synth": ([small, big], 0),
        "original": ([full], 0),
        "real": ([base], 0),
        "real_synth": ([base, big], 0),
        "joint": ([small, hand, little], 0),
        "base_eq": ([small], common_steps),
        "manual_eq": ([small, hand], common_steps),
        "little_eq": ([small, little], common_steps),
        "real_eq": ([base], 6 * (len(base) + len(big))),
        "all_eq": ([small, big], 6 * (len(small) + len(hand) + len(big))),
    }
    preds = val[["source_id", "sentiment"]].copy()
    damaged = f.mix.typo_validation(val)
    noisy = vec.transform(damaged)
    res = stats["reduced"]
    res["corruptions"][str(fid)] = int((damaged != val.review).sum())
    for name, (pieces, budget) in jobs.items():
        train = pd.concat(pieces)
        assert train.index.is_unique and train.index.intersection(val.index).empty
        model, m, clean, dirty = fit(x, train, val, noisy, fid, True, budget)
        preds[name] = clean
        preds[name + "_noisy"] = dirty
        if fid == -1:
            res["test"][name] = m
            joblib.dump((vec, model), OUT / f"{name}.joblib", compress=3)
        else:
            res["cv"].setdefault(name, []).append(m)
    preds.to_csv(OUT / f"predictions_{fid}.csv", index=False)
    if fid == -1:
        res["paired"] = [compare(preds, a, b) for a, b in CONTRASTS]
        res["perplexity"] = f.mix.perplexities(base, val, hand, big, methods=METHODS)
        res["cv_mean"] = {
            name: float(np.mean([r["macro_f1"] for r in runs]))
            for name, runs in res["cv"].items()
        }
        res["little_methods"] = dict(Counter(little.method))
    print(
        "Fold",
        fid,
        {
            k: round((res["test"][k] if fid == -1 else res["cv"][k][-1])["macro_f1"], 5)
            for k in MAIN
        },
        flush=True,
    )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    real, hand, synth, ids, audit = load_inputs()
    paths = [
        SHEET,
        CLEAN,
        ROOT / "real_ids.json",
        ROOT / "synthetic_20k.jsonl",
        SOURCE / "split.csv",
        Path("experiments/ru20/train.py"),
        Path("experiments/ru20/refresh.py"),
    ]
    stats = dict(
        seed=42,
        epochs=6,
        python=platform.python_version(),
        packages={
            k: version(k)
            for k in (
                "numpy",
                "scipy",
                "pandas",
                "scikit-learn",
                "joblib",
                "threadpoolctl",
            )
        },
        hashes={str(p): f.data.file_hash(p) for p in paths},
        selection=audit,
        reduced=dict(test={}, cv={}, corruptions={}),
    )
    with threadpool_limits(limits=1):
        vec = HashingVectorizer(
            analyzer="char", ngram_range=(3, 4), n_features=2**17, dtype=np.float32
        )
        texts = pd.concat([v.review for v in (real, hand, synth)])
        assert list(texts.index) == list(range(len(texts)))
        x = vec.transform(texts)
        for fid in (0, 1, 2, 3, 4, -1):
            run_fold(real, hand, synth, ids, fid, x, vec, stats)
    save(OUT / "metrics.json", stats)
    res = stats["reduced"]
    rows = []
    for name, m in res["test"].items():
        vals = [v["macro_f1"] for v in res["cv"][name]]
        rows.append(
            dict(
                experiment=name,
                train=m["train_rows"],
                steps=m["steps"],
                test=m["n_eval"],
                cv_mean=res["cv_mean"][name],
                cv_sd=np.std(vals, ddof=1),
                **{
                    k: v
                    for k, v in m.items()
                    if k.startswith("f1_")
                    or k in ("macro_f1", "noisy_macro_f1", "drop_with_typos")
                },
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False, float_format="%.8f")
    pd.DataFrame(res["paired"]).to_csv(
        OUT / "comparisons.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(
        [
            {"experiment": k, "fold": m["fold"], **epoch}
            for k, vs in res["cv"].items()
            for m in vs
            for epoch in m["curve"]
        ]
    ).to_csv(OUT / "losses.csv", index=False)


if __name__ == "__main__":
    run()
