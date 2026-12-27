"""Сравнение ручной разметки и синонимических замен при малом объёме RuReviews"""

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from .rureviews_data import CLASSES, FOLDS, SEED, WORKDIR, file_hash, normalize, read_manifest, training_rows, write_json
from .rureviews_generators import Generator
from .rureviews_synthetic import accepted_rows, checkpoint_path, generation_seed, measure, positive, reject_reason


def prepare_manual(path, originals):
    manual = pd.read_json(path, lines=True)
    if (manual["source_id"].isna().any() or not manual["source_id"].is_unique
            or not manual["sentiment"].isin(CLASSES).all()):
        raise ValueError("Each manual review needs a unique source ID and a valid sentiment")
    manual["normalized"] = manual["review"].map(normalize)
    blank = manual["normalized"].eq("")
    overlap = manual["normalized"].isin(originals)
    excluded = manual.loc[blank | overlap, ["source_id"]].assign(
        reason=lambda rows: blank.loc[rows.index].map({True: "empty_normalized", False: "original_overlap"})
    )
    eligible = manual.loc[~(blank | overlap)].copy()
    if not eligible["normalized"].is_unique:
        raise ValueError("Resolve duplicate texts in the manual input before comparing enrichment")
    return eligible, excluded.to_dict(orient="records")


def select_synonyms(train, quota, reserved, cache, generator):
    selected = []
    seen = set()
    counts = Counter()
    for row in train.itertuples(index=False):
        if counts[row.sentiment] >= quota[row.sentiment]:
            continue
        seed = generation_seed("synonym", row.source_id, 0)
        cached = row.source_id in cache
        review = cache[row.source_id] if cached else generator.generate([row.review], [row.sentiment], [seed])[0]
        if reject_reason(review, reserved, seen, "synonym"):
            continue
        seen.add(normalize(review))
        counts[row.sentiment] += 1
        selected.append({
            "source_id": row.source_id, "review": review, "sentiment": row.sentiment,
            "generation_seed": seed, "reused": cached,
        })
    if counts != quota:
        raise ValueError(f"Insufficient synonym variants. Expected {dict(quota)}, found {dict(counts)}")
    return pd.DataFrame(selected)


def run(args):
    frame = read_manifest(args.workdir)
    split_sha = file_hash(args.workdir / "split.csv")
    originals = set(frame["normalized"])
    train_pool = training_rows(frame, args.fold)
    validation = frame.loc[frame["fold"] == args.fold]
    manual_path = args.manual or args.workdir / "ozon_annotated.jsonl"
    manual, excluded = prepare_manual(manual_path, originals)
    quota = Counter(manual["sentiment"])
    if any(quota[label] == 0 or quota[label] > args.per_class for label in CLASSES):
        raise ValueError("Each class needs at least one review and enough original sources to match the manual count")
    reserved = originals | set(manual["normalized"])
    cache = {}
    if checkpoint_path(args.workdir, "synonym", args.fold).exists():
        existing = accepted_rows(args.workdir, "synonym", args.fold, split_sha)
        cache = existing.loc[existing["round"].eq(0)].set_index("source_id")["review"].to_dict()
    generator = Generator("synonym", "cpu")

    runs = []
    scores = []
    n_base = len(CLASSES) * args.per_class
    destination = args.workdir / f"low-data-fold-{args.fold}-n{n_base}"
    destination.mkdir(exist_ok=True)
    for seed in range(SEED, SEED + args.repeats):
        train = train_pool.groupby("sentiment", group_keys=False).sample(
            n=args.per_class, replace=False, random_state=seed
        )
        synthetic = select_synonyms(train, quota, reserved, cache, generator)
        assert set(synthetic["source_id"]).issubset(train["source_id"])
        runs.append({
            "seed": seed, "base_source_ids": train["source_id"].tolist(),
            "synthetic": synthetic.to_dict(orient="records"),
        })
        print(f"Seed {seed}: {len(train)} original, {len(manual)} manual, "
              f"{len(synthetic)} synthetic ({int(synthetic['reused'].sum())} reused)", flush=True)
        variants = {
            "baseline": train,
            "manual": pd.concat([train, manual], ignore_index=True),
            "synthetic": pd.concat([train, synthetic], ignore_index=True),
            "combined": pd.concat([train, manual, synthetic], ignore_index=True),
        }
        baseline = None
        for variant, reviews in variants.items():
            metrics, _ = measure(reviews, validation)
            if baseline is None:
                baseline = metrics["macro_f1"]
            scores.append({"seed": seed, "variant": variant, "train_rows": len(reviews),
                           **metrics, "delta_macro_f1": metrics["macro_f1"] - baseline})

    result = pd.DataFrame(scores)
    result.to_csv(destination / "scores.csv", index=False)
    summary = result.groupby("variant", sort=False).agg(
        train_rows=("train_rows", "first"), macro_f1=("macro_f1", "mean"),
        delta_mean=("delta_macro_f1", "mean"), delta_std=("delta_macro_f1", "std"),
        delta_min=("delta_macro_f1", "min"), delta_max=("delta_macro_f1", "max"),
        **{f"f1_{label}": (f"f1_{label}", "mean") for label in CLASSES},
    )
    summary.to_csv(destination / "summary.csv")
    write_json(destination / "inputs.json", {
        "split_sha256": split_sha, "manual_sha256": file_hash(manual_path),
        "generator_sha256": file_hash(Path(__file__).with_name("rureviews_generators.py")),
        "wordnet_sha256": file_hash(generator.wordnet_path),
        "fold": args.fold, "validation_rows": len(validation), "base_per_class": args.per_class,
        "manual_per_class": dict(quota), "manual_source_ids": manual["source_id"].tolist(),
        "manual_excluded": excluded, "runs": runs,
    })
    print(summary.to_string(float_format=lambda value: f"{value:.5f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=WORKDIR)
    parser.add_argument("--manual", type=Path)
    parser.add_argument("--fold", type=int, choices=range(FOLDS), default=0)
    parser.add_argument("--per-class", type=positive, default=200)
    parser.add_argument("--repeats", type=positive, default=5)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
