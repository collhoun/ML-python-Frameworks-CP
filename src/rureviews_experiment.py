"""Compare four enrichment strategies and an equal-volume control on RuReviews."""

import argparse
import platform
import random
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .rureviews_data import (
    CLASSES, DATASET, FOLDS, SEED, WORKDIR, file_hash, normalize, read_manifest, read_reviews,
    repair_text, training_rows, write_json,
)
from .rureviews_generators import METHODS, WORD, Generator
from .rureviews_low_data import prepare_manual
from .rureviews_synthetic import classifier, generation_seed, positive, reject_reason, sentiment_scores

VARIANTS = ("baseline", "manual", "synthetic", "combined", "volume_control")
NOISE_SHARE = 0.20
FULL_ORIGINAL_ROWS = 90_000
FULL_PER_CLASS = FULL_ORIGINAL_ROWS // len(CLASSES)


def synthesize(base, quotas, reserved, generators, cache, rounds, batch_size, *, progress=False):
    selected = []
    seen = set()
    for label in CLASSES:
        group = base.loc[base["sentiment"].eq(label), ["source_id", "review"]]
        sources = [row for row in group.itertuples(index=False) if len(WORD.findall(row.review)) >= 3]
        for method, quota in quotas.items():
            remaining = quota
            generator = generators[method]
            passes = 1 if method == "back_translation" else rounds
            for attempt in range(passes):
                if not remaining:
                    break
                for start in range(0, len(sources), batch_size):
                    if not remaining:
                        break
                    batch = sources[start:start + batch_size]
                    keys = [(method, row.source_id, attempt) for row in batch]
                    missing = [(key, row) for key, row in zip(keys, batch, strict=True) if key not in cache]
                    if missing:
                        reviews = generator.generate(
                            [row.review for _, row in missing], [label] * len(missing),
                            [generation_seed(*key) for key, _ in missing],
                        )
                        cache.update(zip((key for key, _ in missing), reviews, strict=True))
                    for key in keys:
                        review = cache[key]
                        if reject_reason(review, reserved, seen, method):
                            continue
                        seen.add(normalize(review))
                        synthetic_id = ":".join(map(str, key))
                        selected.append({
                            "synthetic_id": synthetic_id, "source_id": key[1],
                            "sentiment": label, "review": review, "method": method,
                            "round": attempt, "seed": generation_seed(*key),
                        })
                        remaining -= 1
                        if not remaining:
                            break
            if remaining:
                raise ValueError(f"{method}/{label}: accepted {quota - remaining} of {quota} candidates")
            if progress:
                print(f"{method}/{label}: accepted {quota}", flush=True)
    return pd.DataFrame(selected)


def load_synonym_index(path):
    index = defaultdict(set)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT source.lemma, alternative.lemma
            FROM sense AS source
            JOIN sense AS alternative ON alternative.synset_id = source.synset_id
            WHERE source.lemma <> alternative.lemma
        """)
        for lemma, synonym in rows:
            if WORD.fullmatch(synonym):
                index[lemma].add(synonym.lower())
    return index


def synonym_lookup(index, lemma):
    return frozenset(index.get(lemma.upper(), ())) - {lemma}


def build_corpus(args):
    frame = read_manifest(args.workdir)
    split_path = args.workdir / "split.csv"
    split_hash = file_hash(split_path)
    split_info = pd.read_json(args.workdir / "split_summary.json", typ="series")
    if (split_info["source_sha256"] != file_hash(args.dataset) or split_info["split_sha256"] != split_hash
            or split_info["source_rows"] != FULL_ORIGINAL_ROWS):
        raise ValueError("The original dataset and split must match split_summary.json")
    originals = {normalize(repair_text(review)) for _, review, _ in read_reviews(args.dataset)}
    manual_path = args.manual or args.workdir / "ozon_annotated.jsonl"
    manual, excluded = prepare_manual(manual_path, set(frame["normalized"]))
    if set(manual["sentiment"]) != set(CLASSES):
        raise ValueError("The manual corpus must include all three sentiment classes")

    training = training_rows(frame, None).sample(frac=1, random_state=SEED)
    quotas = secondary_quotas(args.extra, FULL_PER_CLASS)
    generators = {method: Generator(method, args.device) for method in quotas}
    synonym_index = load_synonym_index(generators["synonym"].wordnet_path)
    for generator in generators.values():
        if hasattr(generator, "morph"):
            generator.morph = SimpleNamespace(parse=lru_cache(maxsize=32_768)(generator.morph.parse))
        if generator.wordnet is not None:
            generator.synonyms = lru_cache(maxsize=32_768)(
                lambda lemma: synonym_lookup(synonym_index, lemma)
            )
    destination = args.workdir / "full_corpus"
    destination.mkdir(exist_ok=True)
    started = perf_counter()
    print(f"Generating {FULL_ORIGINAL_ROWS} reviews from {len(training)} development originals", flush=True)
    synthetic = synthesize(training, quotas, originals | set(manual["normalized"]), generators, {},
                           args.rounds, args.batch_size, progress=True)
    synthetic.insert(2, "source_fold", synthetic["source_id"].map(frame.set_index("source_id")["fold"]))
    path = destination / "synthetic.jsonl"
    temporary = path.with_suffix(".tmp")
    synthetic.to_json(temporary, orient="records", lines=True, force_ascii=False)
    temporary.replace(path)
    manual_counts = manual["sentiment"].value_counts()
    control = select_control(synthetic, manual_counts)
    control.to_json(destination / "volume_control.jsonl", orient="records", lines=True, force_ascii=False)
    pd.DataFrame([
        ("baseline", FULL_ORIGINAL_ROWS, 0, 0),
        ("manual", FULL_ORIGINAL_ROWS, len(manual), 0),
        ("synthetic", FULL_ORIGINAL_ROWS, 0, len(synthetic)),
        ("combined", FULL_ORIGINAL_ROWS, len(manual), len(synthetic)),
        ("volume_control", FULL_ORIGINAL_ROWS, 0, len(control)),
    ], columns=["variant", "original_rows", "manual_rows", "synthetic_rows"]).assign(
        total_rows=lambda rows: rows["original_rows"] + rows["manual_rows"] + rows["synthetic_rows"]
    ).to_csv(destination / "corpus_sizes.csv", index=False)
    write_json(destination / "corpus.json", {
        "original_rows": FULL_ORIGINAL_ROWS, "eligible_original_rows": len(frame),
        "development_rows": len(training), "holdout_rows": int(frame["fold"].eq(-1).sum()),
        "manual_per_class": manual_counts.to_dict(), "manual_excluded": excluded,
        "manual_ids": manual["source_id"].tolist(),
        "synthetic_rows": len(synthetic), "synthetic_per_class": synthetic["sentiment"].value_counts().to_dict(),
        "synthetic_per_class_by_method": quotas, "control_per_class": control["sentiment"].value_counts().to_dict(),
        "original_sha256": split_info["source_sha256"], "split_sha256": split_hash,
        "manual_sha256": file_hash(manual_path), "synthetic_sha256": file_hash(path),
        "wordnet_sha256": file_hash(generators["synonym"].wordnet_path),
        "generator_sha256": file_hash(Path(__file__).with_name("rureviews_generators.py")),
        "model_revisions": {method: generator.model_versions for method, generator in generators.items()},
        "seed": SEED, "generation_rounds": args.rounds,
        "elapsed_generation_seconds": round(perf_counter() - started, 2),
    })
    print(f"Saved {len(synthetic)} synthetic reviews to {path}", flush=True)


def read_corpus(workdir, frame, manual_path):
    directory = workdir / "full_corpus"
    metadata = pd.read_json(directory / "corpus.json", typ="series")
    path = directory / "synthetic.jsonl"
    for source, field in ((workdir / "split.csv", "split_sha256"), (manual_path, "manual_sha256"),
                          (path, "synthetic_sha256")):
        if file_hash(source) != metadata[field]:
            raise ValueError(f"{source} differs from the corpus metadata")
    synthetic = pd.read_json(path, lines=True)
    lineage = frame.set_index("source_id").loc[synthetic["source_id"]]
    if (len(synthetic) != FULL_ORIGINAL_ROWS
            or synthetic["sentiment"].value_counts().to_dict() != dict.fromkeys(CLASSES, FULL_PER_CLASS)
            or not synthetic["review"].map(normalize).is_unique
            or not synthetic["synthetic_id"].is_unique
            or not np.array_equal(lineage["fold"], synthetic["source_fold"])
            or lineage["fold"].lt(0).any()
            or not np.array_equal(lineage["sentiment"], synthetic["sentiment"])):
        raise ValueError("Unexpected synthetic volume, labels or lineage")
    return synthetic, metadata


def bundle_full(args):
    source = Path(__file__).parent
    workdir = args.workdir
    manual = args.manual or workdir / "ozon_annotated.jsonl"
    read_corpus(workdir, read_manifest(workdir), manual)
    destination = workdir / "rureviews_full_colab.zip"
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for name in ("rureviews_data.py", "rureviews_generators.py", "rureviews_synthetic.py",
                     "rureviews_low_data.py", "rureviews_experiment.py"):
            archive.write(source / name, f"src/{name}")
        archive.write(manual, "data/ozon_annotated.jsonl")
        for name in ("split.csv", "full_corpus/corpus.json", "full_corpus/synthetic.jsonl"):
            archive.write(workdir / name, f"data/{name}")
    print(destination, flush=True)


def typo_validation(validation):
    noisy = validation["review"].copy()
    rng = random.Random(SEED)
    for row in validation.itertuples():
        if rng.random() >= NOISE_SHARE:
            continue
        positions = [
            index
            for match in re.finditer(r"[а-яё]{5,}", row.review, re.IGNORECASE)
            for index in range(match.start() + 1, match.end() - 2)
            if row.review[index].lower() != row.review[index + 1].lower()
        ]
        if positions:
            index = rng.choice(positions)
            noisy.at[row.Index] = row.review[:index] + row.review[index:index + 2][::-1] + row.review[index + 2:]
    return noisy


def paired_interval(truth, reference, candidate, simulations=2_000):
    # Each retained original review represents one distinct normalized-text group.
    labels = {label: index for index, label in enumerate(CLASSES)}
    y = truth.map(labels).to_numpy()
    left = reference.map(labels).to_numpy()
    right = candidate.map(labels).to_numpy()
    n = len(labels)
    counts = np.bincount(y * n**2 + left * n + right, minlength=n**3)
    draws = np.random.default_rng(SEED).multinomial(len(y), counts / len(y), size=simulations)
    tables = draws.reshape(-1, n, n, n)

    def macro_f1(matrix):
        hits = matrix.diagonal(axis1=1, axis2=2)
        total = matrix.sum(axis=1) + matrix.sum(axis=2)
        return np.divide(2 * hits, total, out=np.zeros_like(total, dtype=float), where=total > 0).mean(axis=1)

    delta = macro_f1(tables.sum(axis=2)) - macro_f1(tables.sum(axis=3))
    low, high = np.quantile(delta, [0.025, 0.975])
    return {"ci_95_low": float(low), "ci_95_high": float(high)}


def select_control(synthetic, manual_counts):
    return pd.concat([
        synthetic.loc[synthetic["sentiment"].eq(label)].sample(n=manual_counts[label], random_state=SEED)
        for label in CLASSES
    ])


def transform_in_batches(vectorizer, reviews, batch_size):
    matrices = [
        vectorizer.transform(reviews.iloc[start:start + batch_size])
        for start in range(0, len(reviews), batch_size)
    ]
    return vstack(matrices, format="csr")


def peak_memory_mib():
    if platform.system() == "Windows":
        try:
            import psutil
        except ImportError:
            return None
        return psutil.Process().memory_info().peak_wset / (1024 ** 2)
    if platform.system() in ("Linux", "Darwin"):
        import resource

        unit = 1024 ** 2 if platform.system() == "Darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit
    return None


def run_fold(base, manual, synthetic, validation, fold, feature_batch_size=None):
    control = select_control(synthetic, manual["sentiment"].value_counts())
    datasets = {
        "baseline": (base, 0, 0),
        "manual": (pd.concat([base, manual], ignore_index=True), len(manual), 0),
        "synthetic": (pd.concat([base, synthetic], ignore_index=True), 0, len(synthetic)),
        "combined": (pd.concat([base, manual, synthetic], ignore_index=True), len(manual), len(synthetic)),
        "volume_control": (pd.concat([base, control], ignore_index=True), 0, len(control)),
    }
    predictions = validation[["source_id", "sentiment"]].copy()
    predictions.insert(0, "fold", fold)
    truth = validation["sentiment"]
    noisy = typo_validation(validation)
    typo_mask = noisy.ne(validation["review"]).to_numpy()
    feature_seconds = 0.0
    if feature_batch_size:
        feature_union, estimator = (component for _, component in classifier().steps)
        started = perf_counter()
        original_features = feature_union.fit_transform(base["review"])
        manual_features = transform_in_batches(feature_union, manual["review"], feature_batch_size)
        synthetic_features = transform_in_batches(feature_union, synthetic["review"], feature_batch_size)
        control_features = synthetic_features[synthetic.index.get_indexer(control.index)]
        clean_features = transform_in_batches(feature_union, validation["review"], feature_batch_size)
        typo_features = (transform_in_batches(feature_union, noisy.loc[typo_mask], feature_batch_size)
                         if typo_mask.any() else None)
        feature_seconds = perf_counter() - started
        feature_parts = {
            "baseline": [original_features],
            "manual": [original_features, manual_features],
            "synthetic": [original_features, synthetic_features],
            "combined": [original_features, manual_features, synthetic_features],
            "volume_control": [original_features, control_features],
        }
    results = []
    for variant, (train, manual_rows, synthetic_rows) in datasets.items():
        started = perf_counter()
        if feature_batch_size:
            model = clone(estimator)
            parts = feature_parts[variant]
            matrix = parts[0] if len(parts) == 1 else vstack(parts, format="csr")
            model.fit(matrix, train["sentiment"])
            del matrix
            fit_seconds = perf_counter() - started
            clean_predictions = model.predict(clean_features)
            noisy_predictions = clean_predictions.copy()
            if typo_features is not None:
                noisy_predictions[typo_mask] = model.predict(typo_features)
        else:
            model = classifier()
            model.fit(train["review"], train["sentiment"])
            fit_seconds = perf_counter() - started
            clean_predictions = model.predict(validation["review"])
            noisy_predictions = clean_predictions.copy()
            if typo_mask.any():
                noisy_predictions[typo_mask] = model.predict(noisy.loc[typo_mask])
        clean = sentiment_scores(truth, clean_predictions)
        noisy_f1 = sentiment_scores(truth, noisy_predictions)["macro_f1"]
        predictions[variant] = clean_predictions
        results.append({
            "fold": fold, "variant": variant, "original_rows": len(base),
            "manual_rows": manual_rows, "synthetic_rows": synthetic_rows, "train_rows": len(train),
            "train_groups": len(base) + manual_rows, "evaluation_rows": len(validation),
            "typo_rows": int(typo_mask.sum()), **clean,
            "delta_vs_baseline": clean["macro_f1"] - results[0]["macro_f1"] if results else 0.0,
            "noisy_macro_f1": noisy_f1, "drop_with_typos": clean["macro_f1"] - noisy_f1,
            "fit_seconds": fit_seconds, "shared_feature_seconds": feature_seconds,
            "process_peak_memory_mib": peak_memory_mib(),
        })
        if feature_batch_size:
            print(f"Fold {fold} {variant}: macro-F1={clean['macro_f1']:.5f}; fit={fit_seconds:.1f}s", flush=True)
    return results, predictions, control["synthetic_id"].tolist()


def secondary_quotas(values, target):
    quotas = {}
    for value in values:
        method, _, amount = value.partition("=")
        if method not in METHODS or method == "synonym" or method in quotas or not amount.isdecimal():
            raise ValueError(f"Expected a distinct secondary method and a positive quota, got {value!r}")
        quotas[method] = positive(amount)
    remaining = target - sum(quotas.values())
    if remaining < 1:
        raise ValueError("Secondary quotas must leave at least one synonym example per class")
    return {**quotas, "synonym": remaining}


def run(args):
    run_started = perf_counter()
    frame = read_manifest(args.workdir)
    frame = frame.sample(frac=1, random_state=SEED)
    originals = set(frame["normalized"])
    manual_path = args.manual or args.workdir / "ozon_annotated.jsonl"
    manual, excluded = prepare_manual(manual_path, originals)
    counts = Counter(manual["sentiment"])
    if args.full:
        target = FULL_PER_CLASS
        corpus, corpus_info = read_corpus(args.workdir, frame, manual_path)
        quotas = dict(corpus_info["synthetic_per_class_by_method"])
        if manual["source_id"].tolist() != corpus_info["manual_ids"]:
            raise ValueError("The selected manual reviews differ from the corpus metadata")
    else:
        target = args.synthetic_per_class or args.base_per_class
        quotas = secondary_quotas(args.extra, target)
    if any(not counts[label] or counts[label] > target for label in CLASSES):
        raise ValueError("Each class needs manual examples and enough synthetic examples for the volume control")

    method_suffix = "-".join(f"{key}{count}" for key, count in sorted(quotas.items()))
    scope = "holdout" if args.holdout else "cv" if args.fold is None else f"fold-{args.fold}"
    real_size = f"full-r{FULL_ORIGINAL_ROWS}" if args.full else f"r{3 * args.base_per_class}"
    destination = args.workdir / f"enrichment-{scope}-{real_size}-{method_suffix}"
    destination.mkdir(exist_ok=True)
    generators = {} if args.full else {method: Generator(method, args.device) for method in quotas}
    cache = {}
    splits = []
    rows = []
    all_predictions = []
    folds = [None] if args.holdout else range(FOLDS) if args.fold is None else [args.fold]
    reserved = originals | set(manual["normalized"])
    for fold in folds:
        fold_id = -1 if fold is None else fold
        base = training_rows(frame, fold)
        validation = frame.loc[frame["fold"].eq(fold_id)]
        started = perf_counter()
        if args.full:
            synthetic = corpus.loc[corpus["source_id"].isin(base["source_id"])]
        else:
            base = base.groupby("sentiment", sort=False).head(args.base_per_class)
            if len(base) != len(CLASSES) * args.base_per_class:
                raise ValueError(f"Fold {fold_id} has insufficient original examples")
            synthetic = synthesize(base, quotas, reserved, generators, cache, args.rounds, args.batch_size)
        generation_seconds = perf_counter() - started
        if not args.full:
            synthetic.to_json(destination / f"synthetic_fold_{fold_id}.jsonl", orient="records",
                              lines=True, force_ascii=False)
        print(f"Fold {fold_id}: R={len(base)}, H={len(manual)}, S={len(synthetic)}, "
              f"control={len(manual)}, validation={len(validation)}", flush=True)
        fold_scores, fold_predictions, control_ids = run_fold(
            base, manual, synthetic, validation, fold_id, args.feature_batch_size if args.full else None
        )
        rows.extend(fold_scores)
        all_predictions.append(fold_predictions)
        if args.full:
            pd.DataFrame(fold_scores).to_csv(destination / f"scores_fold_{fold_id}.csv", index=False)
        splits.append({
            "fold": fold_id, "base_ids": base["source_id"].tolist(),
            "control_ids": control_ids, "generation_seconds_including_cache_hits": generation_seconds,
        })

    results = pd.DataFrame(rows)
    predictions = pd.concat(all_predictions, ignore_index=True)
    results.to_csv(destination / "scores.csv", index=False)
    predictions.to_csv(destination / "predictions.csv", index=False)
    summary = results.groupby("variant", sort=False).agg(
        original_rows=("original_rows", "first"), manual_rows=("manual_rows", "first"),
        synthetic_rows=("synthetic_rows", "first"), train_rows=("train_rows", "first"),
        train_groups=("train_groups", "first"), macro_f1=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"), delta_vs_baseline=("delta_vs_baseline", "mean"),
        delta_sd=("delta_vs_baseline", "std"), drop_with_typos=("drop_with_typos", "mean"),
        fit_seconds_mean=("fit_seconds", "mean"),
        train_rows_min=("train_rows", "min"), train_rows_max=("train_rows", "max"),
        process_peak_memory_mib=("process_peak_memory_mib", "max"),
    ).reindex(VARIANTS)
    summary.to_csv(destination / "summary.csv")
    if args.holdout:
        comparisons = [("baseline", variant) for variant in VARIANTS[1:]]
        comparisons.append(("volume_control", "manual"))
        write_json(destination / "paired_intervals.json", [
            {"reference": reference, "candidate": candidate,
             **paired_interval(predictions["sentiment"], predictions[reference], predictions[candidate])}
            for reference, candidate in comparisons
        ])
    write_json(destination / "inputs.json", {
        "seed": SEED, "split_sha256": file_hash(args.workdir / "split.csv"),
        "manual_sha256": file_hash(manual_path), "manual_per_class": dict(counts),
        "manual_ids": manual["source_id"].tolist(), "manual_excluded": excluded,
        "synthetic_per_class_by_method": quotas, "generation_rounds": args.rounds,
        "generation_batch_size": args.batch_size, "generation_device": args.device,
        "model_revisions": {method: generator.model_versions for method, generator in generators.items()},
        "wordnet_sha256": file_hash(generators["synonym"].wordnet_path) if generators else None,
        "corpus_metadata_sha256": (file_hash(args.workdir / "full_corpus" / "corpus.json")
                                   if args.full else None),
        "generator_sha256": file_hash(Path(__file__).with_name("rureviews_generators.py")),
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {package: version(package) for package in ("numpy", "pandas", "scikit-learn", "pymorphy3", "ruwordnet")},
        "noise_target_share": NOISE_SHARE, "splits": splits,
        "feature_fit_scope": "original_train" if args.full else "train_variant",
        "feature_batch_size": args.feature_batch_size if args.full else None,
        "cpu_threads": args.threads,
        "elapsed_run_seconds": round(perf_counter() - run_started, 2),
    })
    print(summary.to_string(float_format=lambda value: f"{value:.5f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=WORKDIR)
    parser.add_argument("--manual", type=Path)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="evaluate the prepared 90,000-review corpus")
    mode.add_argument("--build-corpus", action="store_true", help="create the 90,000 synthetic reviews")
    mode.add_argument("--bundle-full", action="store_true", help="package the full experiment for Colab")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--fold", type=int, choices=range(FOLDS))
    scope.add_argument("--holdout", action="store_true")
    parser.add_argument("--base-per-class", type=positive)
    parser.add_argument("--synthetic-per-class", type=positive)
    parser.add_argument("--extra", action="append", default=[], metavar="METHOD=N")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--rounds", type=positive, default=8)
    parser.add_argument("--batch-size", type=positive, default=8)
    parser.add_argument("--feature-batch-size", type=positive, default=2_048)
    parser.add_argument("--threads", type=positive, default=4)
    args = parser.parse_args()
    if (args.full or args.build_corpus) and (args.base_per_class or args.synthetic_per_class):
        parser.error("Full corpus size is fixed, omit --base-per-class and --synthetic-per-class")
    if args.build_corpus and (args.fold is not None or args.holdout):
        parser.error("--build-corpus operates on the whole development split")
    if args.full and args.extra:
        parser.error("Specify the method mix with --build-corpus")
    args.base_per_class = args.base_per_class or 1_000
    with threadpool_limits(limits=args.threads):
        if args.build_corpus:
            build_corpus(args)
        elif args.bundle_full:
            bundle_full(args)
        else:
            run(args)


if __name__ == "__main__":
    main()
