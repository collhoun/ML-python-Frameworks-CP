"""Проверка отзывов из Colab и оценка моделей на одних и тех же реальных данных"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, log_loss
from threadpoolctl import threadpool_limits

from .rureviews_data import CLASSES, FOLDS, SEED, WORKDIR, file_hash, normalize, read_manifest, training_rows, write_json
from .rureviews_experiment import paired_interval, peak_memory_mib, typo_validation
from .rureviews_low_data import prepare_manual
from .rureviews_synthetic import sentiment_scores


METHODS = ("synonym", "back_translation", "llm")
EPOCHS = 6
SMALL_PER_CLASS = 100
ABLATION_PER_CLASS = 400


def load_inputs(workdir, archive_path):
    real = read_manifest(workdir)
    split_hash = file_hash(workdir / "split.csv")
    manual_path = workdir / "ozon_annotated.jsonl"
    original_labels = real.set_index("source_id")["sentiment"]
    manual, excluded = prepare_manual(manual_path, set(real["normalized"]))
    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("summary.json"))
        config = manifest["provenance"]["config"]
        if not manifest["complete"] or config["fold"] is not None or config["input_hashes"]["split.csv"] != split_hash:
            raise ValueError("A complete development archive generated from the same split.csv is required.")
        with archive.open("synthetic_reviews.jsonl") as stream:
            synthetic = pd.read_json(stream, lines=True)
    counts = synthetic.groupby(["method", "sentiment"]).size().to_dict()
    expected = {(method, label): quota for method, quotas in config["quotas"].items() for label, quota in quotas.items()}
    normalized = synthetic["review"].map(normalize)
    if (len(synthetic) != manifest["total"] or len(synthetic) != 20_000 or set(synthetic["method"]) != set(METHODS)
            or counts != expected or not synthetic["synthetic_id"].is_unique or not synthetic["source_id"].is_unique
            or not normalized.is_unique or normalized.eq("").any()
            or normalized.isin(set(real["normalized"]) | set(manual["normalized"])).any()
            or not synthetic["source_id"].isin(real.loc[real["fold"].ge(0), "source_id"]).all()
            or not synthetic["source_id"].map(original_labels).eq(synthetic["sentiment"]).all()):
        raise ValueError("The synthetic manifest, normalization or source lineage is inconsistent.")
    provenance = {
        "archive_sha256": file_hash(archive_path), "split_sha256": split_hash,
        "manual_sha256": file_hash(manual_path), "manual_excluded": excluded,
        "manual_by_class": {str(k): int(v) for k, v in manual["sentiment"].value_counts().items()},
        "synthetic_by_method_class": manifest["quotas"],
    }
    return real, manual, synthetic, provenance


def score_audit(archive_path, labels_path, output):
    marks = pd.DataFrame.from_dict(json.loads(labels_path.read_text(encoding="utf-8")), orient="index")
    marks = marks.rename(columns={"sentiment": "audited_sentiment"}).rename_axis("audit_id").reset_index()
    with ZipFile(archive_path) as archive, archive.open("audit_key.csv") as rating_key, archive.open("blind_audit.csv") as blind:
        key = pd.read_csv(rating_key).drop(columns="source_review")
        texts = pd.read_csv(blind, usecols=["audit_id", "review"])
    if (set(key["audit_id"]) != set(marks["audit_id"]) or len(key) != 180
            or not marks["audited_sentiment"].isin((*CLASSES, "unclear")).all()
            or not pd.api.types.is_bool_dtype(marks["naturalness"])):
        raise ValueError("A valid blind annotation is required for every audit ID.")
    rated = key.merge(marks, on="audit_id", validate="one_to_one").merge(texts, on="audit_id", validate="one_to_one")
    rated["sentiment_match"] = rated["audited_sentiment"].eq(rated["sentiment"])
    rated["unclear"] = rated["audited_sentiment"].eq("unclear")
    rated.to_json(output / "audit_reviews.jsonl", orient="records", lines=True, force_ascii=False)
    by_method = {}
    for method, group in rated.groupby("method"):
        by_method[method] = {
            "audited": len(group), "matches": int(group["sentiment_match"].sum()),
            "natural": int(group["naturalness"].sum()), "unclear": int(group["unclear"].sum()),
            "matches_by_target_class": {label: int(part["sentiment_match"].sum())
                                        for label, part in group.groupby("sentiment")},
            "audited_by_target_class": {label: len(part) for label, part in group.groupby("sentiment")},
        }
    write_json(output / "audit_summary.json", {
        "assessment": "Single blind assessment by Codex. No inter-annotator agreement estimated.",
        "rubric": "Dominant sentiment; neutral for objective or balanced text. Unclear for unreadable intent. "
                  "Natural if plausible as a Russian buyer review; isolated conventional typos allowed.",
        "archive_sha256": file_hash(archive_path), "by_method": by_method,
    })


def sample(frame, counts, seed):
    return pd.concat([frame.loc[frame["sentiment"].eq(label)].sample(n=counts[label], random_state=seed)
                      for label in CLASSES])


def variants(base, manual, synthetic, seed):
    manual_quota = manual["sentiment"].value_counts()
    small = sample(base, dict.fromkeys(CLASSES, SMALL_PER_CLASS), seed)
    matched = sample(synthetic, manual_quota, seed)
    yield "small_baseline", small
    yield "small_manual", pd.concat([small, manual])
    yield "small_synthetic", pd.concat([small, matched])
    yield "small_combined", pd.concat([small, manual, matched])
    yield "full_baseline", base
    yield "full_manual", pd.concat([base, manual])
    yield "full_synthetic", pd.concat([base, synthetic])
    yield "full_combined", pd.concat([base, manual, synthetic])
    quota = dict.fromkeys(CLASSES, ABLATION_PER_CLASS)
    for method in METHODS:
        addon = sample(synthetic.loc[synthetic["method"].eq(method)], quota, seed)
        yield f"equal_{method}", pd.concat([base, addon])
    mix = pd.concat([sample(synthetic.loc[synthetic["method"].eq(method)],
                            dict.fromkeys(CLASSES, ABLATION_PER_CLASS // len(METHODS) + (i == 0)), seed)
                     for i, method in enumerate(METHODS)])
    yield "equal_mix", pd.concat([base, mix])


def fit(features, noisy, data, train, validation):
    estimator = SGDClassifier(loss="log_loss", alpha=1e-5, learning_rate="constant", eta0=0.1,
                              average=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    truth = validation["sentiment"].to_numpy()
    curve = []
    train_seconds = 0.0
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(train.index)
        started = perf_counter()
        estimator.partial_fit(features[order], data.loc[order, "sentiment"], classes=CLASSES)
        train_seconds += perf_counter() - started
        scores = sentiment_scores(truth, estimator.predict(features[validation.index]))
        curve.append({"epoch": epoch, **scores,
                      "loss": log_loss(truth, estimator.predict_proba(features[validation.index]), labels=CLASSES)})
    clean = estimator.predict(features[validation.index])
    damaged = estimator.predict(noisy)
    score = sentiment_scores(truth, clean)
    noisy_score = sentiment_scores(truth, damaged)["macro_f1"]
    numbers = {"train_rows": len(train), "validation_rows": len(validation), **score,
               "noisy_macro_f1": noisy_score, "drop_with_typos": score["macro_f1"] - noisy_score,
               "fit_seconds": train_seconds, "peak_process_memory_mib": peak_memory_mib()}
    return estimator, numbers, curve, clean, damaged


def perplexities(base, test, manual, synthetic, methods=METHODS):
    table = defaultdict(Counter)
    vocabulary = set()
    for text in base["review"]:
        sequence = "\x02" + text.casefold() + "\x03"
        table_update = zip(sequence, sequence[1:])
        for previous, char in table_update:
            table[previous][char] += 1
            vocabulary.add(char)
    alpha = 0.1
    totals = {previous: sum(counts.values()) for previous, counts in table.items()}
    vocabulary_size = len(vocabulary) + 1
    sets = {"real_test": test["review"], "manual": manual["review"],
            **{method: synthetic.loc[synthetic["method"].eq(method), "review"] for method in methods}}
    perplexity = {}
    for name, reviews in sets.items():
        loss = length = 0
        for text in reviews:
            sequence = "\x02" + text.casefold() + "\x03"
            for previous, char in zip(sequence, sequence[1:]):
                count = table[previous][char] if previous in table else 0
                loss -= math.log((count + alpha) / (totals.get(previous, 0) + alpha * vocabulary_size))
                length += 1
        perplexity[name] = math.exp(loss / length)
    return perplexity


def write_figures(output, real, manual, synthetic):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import TruncatedSVD
    from sklearn.manifold import TSNE

    captions = {"baseline": "Оригиналы", "manual": "+ реальные Ozon",
                "synthetic": "+ синтетика", "combined": "+ Ozon и синтетика"}
    curves = pd.read_json(output / "cv_curves.jsonl", lines=True)
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for row, (prefix, title) in enumerate((("small", "300 исходных"), ("full", "Все исходные из train"))):
        for variant, caption in captions.items():
            subset = curves.loc[curves["variant"].eq(f"{prefix}_{variant}")]
            epoch_means = subset.groupby("epoch")[["macro_f1", "loss"]].mean()
            for col, metric in enumerate(("macro_f1", "loss")):
                axes[row, col].plot(epoch_means.index, epoch_means[metric], "o-", label=caption)
        for col, label in enumerate(("Macro-F1", "Log loss")):
            axis = axes[row, col]
            axis.set(title=title, xlabel="Эпоха", ylabel=label, xticks=range(1, EPOCHS + 1))
            axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    figure.savefig(output / "learning_curves.png", dpi=170)
    plt.close(figure)

    datasets = {"RuReviews train": training_rows(real, None), "Ozon": manual,
                "RuWordNet": synthetic.loc[synthetic["method"].eq("synonym")],
                "Обратный перевод": synthetic.loc[synthetic["method"].eq("back_translation")],
                "Qwen": synthetic.loc[synthetic["method"].eq("llm")]}
    sample_quota = dict.fromkeys(CLASSES, min(30, int(manual["sentiment"].value_counts().min())))
    points = pd.concat([sample(group, sample_quota, SEED).assign(corpus=caption)
                        for caption, group in datasets.items()], ignore_index=True)
    vectorizer = HashingVectorizer(analyzer="char", ngram_range=(3, 4), n_features=2**17, dtype=np.float32)
    features = TruncatedSVD(n_components=40, random_state=SEED).fit_transform(vectorizer.transform(points["review"]))
    embedding = TSNE(n_components=2, perplexity=25, random_state=SEED).fit_transform(features)
    figure, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    for caption, indices in points.groupby("corpus", sort=False).indices.items():
        coords = embedding[indices]
        axis.scatter(coords[:, 0], coords[:, 1], s=18, alpha=0.65, label=caption)
    axis.set(title=f"Символьные признаки отзывов · t-SNE · {sum(sample_quota.values())} на корпус",
             xlabel="t-SNE 1", ylabel="t-SNE 2")
    axis.legend(fontsize=8)
    figure.savefig(output / "corpus_tsne.png", dpi=170)
    plt.close(figure)


def run(args):
    real, manual, synthetic, provenance = load_inputs(args.workdir, args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    score_audit(args.archive, args.audit_labels, args.output)
    real_end = len(real)
    manual_end = real_end + len(manual)
    data = pd.concat([real, manual, synthetic], ignore_index=True)
    real, manual, synthetic = data.iloc[:real_end], data.iloc[real_end:manual_end], data.iloc[manual_end:]
    vectorizer = HashingVectorizer(analyzer="char", ngram_range=(3, 4), n_features=2**17, dtype=np.float32)
    features = vectorizer.transform(data["review"])
    print(f"Features ready: {features.shape}, {features.nnz:,} nonzero values", flush=True)
    cv_scores = []
    cv_curves = []
    composition = {}
    test_metrics = {}
    for fold in [*range(FOLDS), None]:
        fold_id = -1 if fold is None else fold
        base = training_rows(real, fold)
        validation = real.loc[real["fold"].eq(fold_id)]
        fold_synthetic = synthetic.loc[synthetic["source_id"].isin(base["source_id"])]
        corrupted = typo_validation(validation)
        noisy = vectorizer.transform(corrupted)
        predictions = validation[["source_id", "sentiment"]].copy()
        print(f"fold={fold_id}: real train={len(base)}, synthetic allowed={len(fold_synthetic)}, "
              f"real evaluation={len(validation)}, typo reviews={corrupted.ne(validation['review']).sum()}", flush=True)
        compositions = {}
        for name, reviews in variants(base, manual, fold_synthetic, SEED + fold_id + 1):
            estimator, numbers, curve, clean, damaged = fit(features, noisy, data, reviews, validation)
            numbers.update({"fold": fold_id, "variant": name})
            split_name = "holdout" if fold is None else f"fold-{fold}"
            print(f"{split_name}/{name}: F1={numbers['macro_f1']:.5f}, "
                  f"noise F1={numbers['noisy_macro_f1']:.5f}, fit={numbers['fit_seconds']:.2f}s", flush=True)
            compositions[name] = {
                "original_or_manual_ids": reviews.loc[reviews["method"].isna(), "source_id"].tolist(),
                "synthetic_ids": reviews.loc[reviews["method"].notna(), "synthetic_id"].tolist(),
            }
            if fold is None:
                test_metrics[name] = {**numbers, "curve": curve,
                                      "confusion_matrix": confusion_matrix(validation["sentiment"], clean,
                                                                           labels=CLASSES).tolist()}
                predictions[name] = clean
                predictions[name + "_noisy"] = damaged
                models = args.output / "models"
                models.mkdir(exist_ok=True)
                joblib.dump({"vectorizer": vectorizer, "model": estimator}, models / (name + ".joblib"), compress=3)
            else:
                cv_scores.append(numbers)
                cv_curves.extend({"fold": fold, "variant": name, **row} for row in curve)
        composition[str(fold_id)] = {"evaluation_ids": validation["source_id"].tolist(), "variants": compositions}
        pd.DataFrame(cv_scores).to_json(args.output / "cv_scores.jsonl", orient="records", lines=True)
        if fold is None:
            for name in test_metrics:
                reference = "small_baseline" if name.startswith("small_") else "full_baseline"
                test_metrics[name].update(paired_interval(validation["sentiment"], predictions[reference],
                                                          predictions[name]))
            predictions.to_json(args.output / "holdout_predictions.jsonl", orient="records", lines=True)
    cv_metrics = pd.DataFrame(cv_scores).groupby("variant", sort=False).agg(
        mean_macro_f1=("macro_f1", "mean"), sd_macro_f1=("macro_f1", "std"),
        mean_noisy_macro_f1=("noisy_macro_f1", "mean"), mean_typo_drop=("drop_with_typos", "mean"),
        mean_fit_seconds=("fit_seconds", "mean"),
    )
    pd.DataFrame(cv_curves).to_json(args.output / "cv_curves.jsonl", orient="records", lines=True)
    write_json(args.output / "splits.json", composition)
    write_json(args.output / "results.json", {"provenance": provenance, "classes": CLASSES, "seed": SEED,
                                             "cv": cv_metrics.to_dict(orient="index"), "holdout": test_metrics,
                                             "perplexity": perplexities(base, validation, manual, synthetic)})
    write_figures(args.output, real, manual, synthetic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=WORKDIR)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--audit-labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args)


if __name__ == "__main__":
    main()
