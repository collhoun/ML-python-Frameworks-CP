"""Prepare, generate and compare the RuReviews synthesis pilot."""

import argparse
import hashlib
import json
import random
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline

from .rureviews_data import (
    CLASSES, DATASET, FOLDS, SEED, WORKDIR, file_hash, normalize, prepare, read_manifest,
    training_rows, write_json,
)
from .rureviews_generators import METHODS, WORD, Generator


def checkpoint_path(workdir, method, fold):
    scope = "development" if fold is None else f"fold-{fold}"
    return workdir / f"{scope}-{method}.sqlite3"


def verify_checkpoint(db, split_hash, expected=None):
    db.execute("CREATE TABLE IF NOT EXISTS settings (config TEXT NOT NULL)")
    saved = db.execute("SELECT config FROM settings").fetchone()
    if saved is None:
        if expected is None:
            raise ValueError("The generator checkpoint has no configuration")
        db.execute("INSERT INTO settings VALUES (?)", (json.dumps(expected, sort_keys=True),))
        return
    actual = json.loads(saved[0])
    if actual["split_sha256"] != split_hash or (expected is not None and actual != expected):
        raise ValueError("Checkpoint configuration changed. Use a separate working directory for a new run.")


def generation_seed(method, source_id, round_number):
    token = f"{SEED}:{method}:{source_id}:{round_number}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:4], "big")


def reject_reason(review, original_hashes, seen, method):
    if len(WORD.findall(review)) < 3:
        return "empty_or_short"
    if re.search(r"https?://|[\w.+-]+@[\w-]+\.[\w.]+", review):
        return "link_or_email"
    if method == "llm" and re.match(r"^(?:отзыв|тональность|ответ)\s*:", review, re.IGNORECASE):
        return "instruction_format"
    normalized = normalize(review)
    if normalized in original_hashes:
        return "original_copy"
    if normalized in seen:
        return "synthetic_duplicate"
    return ""


def generate(args):
    frame = read_manifest(args.workdir)
    pool = training_rows(frame, args.fold)
    originals = set(frame["normalized"])
    generator = Generator(args.method, args.device, args.wordnet)
    split_hash = file_hash(args.workdir / "split.csv")
    path = checkpoint_path(args.workdir, args.method, args.fold)
    began = perf_counter()
    with closing(sqlite3.connect(path)) as db:
        with db:
            verify_checkpoint(db, split_hash, {
                "split_sha256": split_hash,
                "seed": SEED,
                "model_revisions": generator.model_versions,
                "generator_sha256": file_hash(Path(__file__).with_name("rureviews_generators.py")),
                "wordnet_sha256": file_hash(generator.wordnet_path) if generator.wordnet_path else None,
            })
            db.execute("""
                CREATE TABLE IF NOT EXISTS attempts (
                    source_id TEXT, round INTEGER, seed INTEGER, sentiment TEXT, review TEXT,
                    normalized TEXT UNIQUE, reason TEXT, prompt TEXT,
                    PRIMARY KEY (source_id, round)
                )
            """)
        counts = Counter(dict(db.execute(
            "SELECT sentiment, COUNT(*) FROM attempts WHERE reason = '' GROUP BY sentiment"
        )))
        seen = {value for value, in db.execute("SELECT normalized FROM attempts WHERE reason = ''")}
        for label in CLASSES:
            if counts[label] >= args.per_class:
                continue
            group = pool.loc[pool["sentiment"] == label, ["source_id", "review"]]
            rows = [row for row in group.itertuples(index=False, name=None) if len(WORD.findall(row[1])) >= 3]
            random.Random(SEED).shuffle(rows)
            attempted = set(db.execute("SELECT source_id, round FROM attempts WHERE sentiment = ?", (label,)))
            for round_number in range(args.rounds):
                pending = [row for row in rows if (row[0], round_number) not in attempted]
                for start in range(0, len(pending), args.batch_size):
                    if counts[label] >= args.per_class:
                        break
                    size = min(args.batch_size, args.per_class - counts[label])
                    # Preserve candidate order when the last batch needs only a few successes.
                    batch = pending[start:start + args.batch_size]
                    source_ids, texts = zip(*batch, strict=True)
                    seeds = [generation_seed(args.method, source_id, round_number) for source_id in source_ids]
                    reviews = generator.generate(list(texts), [label] * len(batch), seeds)
                    if len(reviews) != len(batch):
                        raise RuntimeError("Generator returned a different number of candidates than requested")
                    entries = []
                    accepted = 0
                    for source_id, text, review, seed in zip(source_ids, texts, reviews, seeds, strict=True):
                        reason = reject_reason(review, originals, seen, args.method)
                        normalized = None
                        if not reason:
                            normalized = normalize(review)
                            seen.add(normalized)
                            accepted += 1
                        prompt = generator.prompt(text, label, random.Random(seed)) if args.method == "llm" else None
                        entries.append((source_id, round_number, seed, label, review, normalized, reason,
                                        json.dumps(prompt, ensure_ascii=False) if prompt else None))
                        if accepted == size:
                            break
                    with db:
                        db.executemany("INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?)", entries)
                    counts[label] += accepted
                if counts[label] >= args.per_class:
                    break

        result = dict(db.execute("SELECT reason, COUNT(*) FROM attempts GROUP BY reason"))
    summary = {
        "accepted": {label: counts[label] for label in CLASSES},
        "attempts_by_result": {key or "accepted": value for key, value in result.items()},
        "target_per_class": args.per_class,
        "fold": args.fold,
        "elapsed_seconds_this_run": round(perf_counter() - began, 2),
    }
    write_json(path.with_suffix(".json"), summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if all(counts[label] >= args.per_class for label in CLASSES) else 2


def accepted_rows(workdir, method, fold, split_hash):
    path = checkpoint_path(workdir, method, fold)
    if not path.exists():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(path)) as db:
        verify_checkpoint(db, split_hash)
        return pd.read_sql_query(
            "SELECT source_id, sentiment, review, normalized, round, seed FROM attempts "
            "WHERE reason = '' ORDER BY rowid", db
        )


def audit(args):
    split_hash = file_hash(args.workdir / "split.csv")
    frame = read_manifest(args.workdir).set_index("source_id")
    rows = []
    key = []
    for method in args.methods:
        examples = accepted_rows(args.workdir, method, args.fold, split_hash)
        for label in CLASSES:
            group = examples.loc[examples["sentiment"] == label]
            if len(group) < args.per_class:
                raise ValueError(f"{method}/{label} has only {len(group)} accepted examples")
            for row in group.sample(n=args.per_class, random_state=SEED).itertuples():
                audit_id = hashlib.sha256(f"{method}:{row.source_id}:{row.round}".encode()).hexdigest()[:16]
                rows.append((audit_id, row.review, "", ""))
                key.append((audit_id, method, row.sentiment, row.source_id, frame.at[row.source_id, "review"]))
    random.Random(SEED).shuffle(rows)
    pd.DataFrame(rows, columns=["audit_id", "review", "sentiment", "natural"]).to_csv(
        args.workdir / "blind_audit.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(key, columns=["audit_id", "method", "sentiment", "source_id", "source_review"]).to_csv(
        args.workdir / "audit_key.csv", index=False, encoding="utf-8-sig"
    )


def read_ratings(path, ids, with_naturalness=False):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("audit_id")
    if not frame.index.is_unique or set(frame.index) != set(ids):
        raise ValueError(f"{path} must contain each expected audit ID exactly once")
    frame["sentiment"] = frame["sentiment"].str.strip().str.lower()
    if not frame["sentiment"].isin(CLASSES).all():
        raise ValueError(f"{path} contains an empty or invalid sentiment")
    if with_naturalness:
        if not frame["natural"].isin(["0", "1"]).all():
            raise ValueError(f"{path}: natural must be 0 or 1 for each review")
        frame["natural"] = frame["natural"].astype(int)
    return frame.reindex(ids)


def score_audit(args):
    key = pd.read_csv(args.workdir / "audit_key.csv", dtype=str).set_index("audit_id")
    first = read_ratings(args.first, key.index, with_naturalness=True)
    second = read_ratings(args.second, key.index, with_naturalness=True)
    agreed = first["sentiment"].eq(second["sentiment"])
    consensus = first["sentiment"].copy()
    if not agreed.all():
        if args.resolved is None:
            raise ValueError(f"{int((~agreed).sum())} disagreements need --resolved")
        resolved = read_ratings(args.resolved, key.index[~agreed])
        consensus.loc[~agreed] = resolved["sentiment"]
    rows = []
    for method, part in key.groupby("method", sort=False):
        match = part["sentiment"].eq(consensus.loc[part.index])
        class_rates = match.groupby(part["sentiment"]).mean().reindex(CLASSES)
        naturalness = (first.loc[part.index, "natural"] + second.loc[part.index, "natural"]) / 2
        rows.append({
            "method": method,
            "audited": len(part),
            "agreement": agreed.loc[part.index].mean(),
            "cohen_kappa": cohen_kappa_score(first.loc[part.index, "sentiment"],
                                            second.loc[part.index, "sentiment"], labels=list(CLASSES)),
            "naturalness": naturalness.mean(),
            "sentiment_match": match.mean(),
            **{f"sentiment_match_{label}": class_rates[label] for label in CLASSES},
            "passes_sentiment": bool(match.mean() >= 0.9 and class_rates.ge(0.8).all()),
        })
    pd.DataFrame(rows).to_csv(args.workdir / "audit_scores.csv", index=False)


def bundle(workdir):
    manifest = workdir / "split.csv"
    summary_path = workdir / "split_summary.json"
    with summary_path.open(encoding="utf-8") as stream:
        summary = json.load(stream)
    if file_hash(manifest) != summary["split_sha256"]:
        raise ValueError("Split checksum does not match split_summary.json")
    destination = workdir / "rureviews_colab.zip"
    source = Path(__file__).parent
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in (source / "rureviews_data.py", source / "rureviews_generators.py", Path(__file__)):
            archive.write(path, f"src/{path.name}")
        archive.write(source.parent / "requirements-rureviews.txt", "requirements-rureviews.txt")
        archive.write(manifest, "split.csv")
        archive.write(summary_path, "split_summary.json")
    print(destination)


def classifier():
    return make_pipeline(
        FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60_000)),
            ("characters", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                                           max_features=60_000)),
        ]),
        LogisticRegression(C=1, max_iter=400, random_state=SEED),
    )


def sentiment_scores(labels, predictions):
    per_class = f1_score(labels, predictions, labels=CLASSES, average=None)
    return {"macro_f1": float(per_class.mean()),
            **{f"f1_{label}": score for label, score in zip(CLASSES, per_class, strict=True)}}


def measure(train, validation):
    model = classifier()
    model.fit(train["review"], train["sentiment"])
    predictions = model.predict(validation["review"])
    return sentiment_scores(validation["sentiment"], predictions), predictions


def evaluate(args):
    frame = read_manifest(args.workdir)
    originals = set(frame["normalized"])
    split_hash = file_hash(args.workdir / "split.csv")
    folds = [None] if args.holdout else [args.fold] if args.fold is not None else range(FOLDS)
    candidates = {}
    cap = args.per_class
    for fold in folds:
        train = training_rows(frame, fold)
        for method in args.methods:
            examples = accepted_rows(args.workdir, method, fold, split_hash)
            labels = examples["source_id"].map(train.set_index("source_id")["sentiment"])
            if not labels.eq(examples["sentiment"]).all() or examples["normalized"].isin(originals).any():
                raise ValueError(f"{method} contains invalid labels or overlap in split {fold}")
            cap = min(cap, *(examples["sentiment"].value_counts().get(label, 0) for label in CLASSES))
            candidates[fold, method] = examples
    if args.methods and cap == 0:
        raise ValueError("At least one group has no accepted examples in a class")

    results = []
    predictions = None
    for fold in folds:
        train = training_rows(frame, fold)
        validation = frame.loc[frame["fold"] == (-1 if fold is None else fold)]
        print(f"Evaluating fold {fold} on {len(validation)} original reviews", flush=True)
        baseline, baseline_predictions = measure(train, validation)
        if args.fold is not None:
            predictions = validation[["source_id", "sentiment"]].copy()
            predictions["baseline"] = baseline_predictions
        results.append({"fold": fold, "method": "baseline", "added": 0, **baseline, "delta_macro_f1": 0.0})
        for method in args.methods:
            examples = candidates[fold, method].groupby("sentiment", sort=False).head(cap)
            print(f"Training {method} with {len(examples)} synthetic reviews", flush=True)
            scores, method_predictions = measure(pd.concat([train, examples], ignore_index=True), validation)
            if predictions is not None:
                predictions[method] = method_predictions
            results.append({"fold": fold, "method": method, "added": len(examples), **scores,
                            "delta_macro_f1": scores["macro_f1"] - baseline["macro_f1"]})
    scores = pd.DataFrame(results)
    suffix = "holdout" if args.holdout else "cv"
    if predictions is not None:
        methods = "-".join(args.methods) or "baseline"
        suffix = f"fold-{args.fold}-n{cap if args.methods else 0}-{methods}"
        predictions.to_csv(args.workdir / f"predictions_{suffix}.csv", index=False)
    scores.to_csv(args.workdir / f"scores_{suffix}.csv", index=False)
    summary = scores.groupby("method", sort=False).agg(
        added=("added", "first"), macro_f1=("macro_f1", "mean"),
        delta_macro_f1=("delta_macro_f1", "mean"), delta_std=("delta_macro_f1", "std"),
    ).sort_values("delta_macro_f1", ascending=False)
    summary.to_csv(args.workdir / f"summary_{suffix}.csv")
    print(summary.to_string())


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=WORKDIR)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--dataset", type=Path, default=DATASET)
    commands.add_parser("bundle")
    generation = commands.add_parser("generate")
    generation.add_argument("--method", choices=METHODS, required=True)
    generation.add_argument("--fold", type=int, choices=range(FOLDS))
    generation.add_argument("--per-class", type=positive, default=1_000)
    generation.add_argument("--rounds", type=positive, default=1)
    generation.add_argument("--batch-size", type=positive, default=8)
    generation.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    generation.add_argument("--wordnet", type=Path)
    audit_command = commands.add_parser("audit")
    audit_command.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    audit_command.add_argument("--fold", type=int, choices=range(FOLDS))
    audit_command.add_argument("--per-class", type=positive, default=20)
    scoring = commands.add_parser("score-audit")
    scoring.add_argument("first", type=Path)
    scoring.add_argument("second", type=Path)
    scoring.add_argument("--resolved", type=Path)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--methods", choices=METHODS, nargs="*", default=METHODS)
    evaluation.add_argument("--per-class", type=positive, default=1_000)
    scope = evaluation.add_mutually_exclusive_group()
    scope.add_argument("--holdout", action="store_true")
    scope.add_argument("--fold", type=int, choices=range(FOLDS))
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.dataset, args.workdir))
    elif args.command == "bundle":
        bundle(args.workdir)
    elif args.command == "generate":
        return generate(args)
    elif args.command == "audit":
        audit(args)
    elif args.command == "score-audit":
        score_audit(args)
    else:
        evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
