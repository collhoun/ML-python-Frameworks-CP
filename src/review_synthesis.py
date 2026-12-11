"""Compose new Russian product reviews and export a balanced TSV dataset."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from statistics import median
from tempfile import TemporaryDirectory
import unicodedata

from review_language import ASPECTS, CLOSERS, CONTEXT, NEUTRAL_MIXED, OPENERS, PRODUCTS


LABELS = ("negative", "neutral", "positive")
FIELDS = ("review_id", "review", "sentiment")
WORDS = re.compile(r"[а-яa-z0-9]+")
SHORT_OPENERS = ("Заказала {item}", "Взяла {item}", "Купила {item}", "Примерила {item}", "Получила {item}")


def normalized(text):
    folded = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(WORDS.findall(folded))


def load_reference(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        if not rows.fieldnames or "review" not in rows.fieldnames:
            raise ValueError("Reference must contain a tab-separated review column")
        return {normalized(row["review"]) for row in rows}


def review(rng, label):
    product = rng.choice(PRODUCTS)
    primary, secondary = rng.sample(tuple(ASPECTS), 2)
    focus = rng.choice(ASPECTS[primary][label])
    if label == "neutral" and rng.random() < 0.27:
        focus = rng.choice(NEUTRAL_MIXED)
    companion_label = label if rng.random() < 0.47 else "neutral"
    detail = rng.choice(ASPECTS[secondary][companion_label])
    short_lead = rng.choice(SHORT_OPENERS).format(item=product)
    lead = rng.choice(OPENERS).format(item=product)
    context = rng.choice(CONTEXT)
    ending = rng.choice(CLOSERS[label])
    layout = rng.randrange(100)
    if layout < 23:
        sentences = [short_lead, focus]
    elif layout < 47:
        sentences = [focus, detail]
    elif layout < 62:
        sentences = [lead, focus, detail]
    elif layout < 73:
        sentences = [context, focus, detail]
    elif layout < 84:
        sentences = [lead, focus, ending]
    elif layout < 93:
        sentences = [context, detail, focus, ending]
    else:
        sentences = [lead, focus, detail, ending]
    return ". ".join(sentences) + "."


def generate(per_class, seed, reference):
    rng = random.Random(seed)
    used = set()
    rejections = Counter()
    output = []
    for label in LABELS:
        for within_class in range(per_class):
            for _ in range(200):
                text = review(rng, label)
                key = normalized(text)
                if key in used:
                    rejections["duplicate_synthetic"] += 1
                elif key in reference:
                    rejections["duplicate_reference"] += 1
                else:
                    used.add(key)
                    output.append({"review_id": f"syn-{label}-{within_class + 1:05d}", "review": text, "sentiment": label})
                    break
            else:
                raise RuntimeError(f"Could not generate enough distinct {label} reviews")
    rng.shuffle(output)
    return output, rejections


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify(path, per_class, reference):
    counts = Counter()
    lengths = defaultdict(list)
    normalized_texts, ids = set(), set()
    sentences = Counter()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected columns in output TSV")
        for row in reader:
            text, label, identifier = (row[field] for field in ("review", "sentiment", "review_id"))
            key = normalized(text)
            if not key or key in normalized_texts or key in reference or identifier in ids or label not in LABELS:
                raise ValueError(f"Invalid or duplicate exported review: {identifier}")
            counts[label] += 1
            lengths[label].append(len(text))
            normalized_texts.add(key)
            ids.add(identifier)
            sentences.update(normalized(sentence) for sentence in text.split(". "))
    if counts != {label: per_class for label in LABELS}:
        raise ValueError(f"Wrong class counts: {counts}")
    return {
        "reviews": sum(counts.values()), "class_counts": dict(sorted(counts.items())),
        "normalized_duplicates": 0, "normalized_reference_matches": 0,
        "unique_normalized_sentences": len(sentences),
        "most_frequent_sentence_count": max(sentences.values()),
        "length_chars_median_by_class": {label: median(lengths[label]) for label in LABELS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Original RuReviews TSV for overlap checking")
    parser.add_argument("--output", type=Path, required=True, help="New destination directory")
    parser.add_argument("--per-class", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    if args.per_class < 1 or args.output.exists():
        parser.error("per-class must be positive and output must not exist")
    reference = load_reference(args.reference)
    rows, rejected = generate(args.per_class, args.seed, reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        dataset = staged / "reviews.tsv"
        write_rows(dataset, rows)
        checks = verify(dataset, args.per_class, reference)
        pilot = []
        for label in LABELS:
            labeled = [row for row in rows if row["sentiment"] == label]
            pilot.extend(labeled[:50])
        random.Random(args.seed).shuffle(pilot)
        write_rows(staged / "review_sample.tsv", pilot)
        manifest = {
            "method": "rule_based_scenario_composition", "seed": args.seed, "usage": "training_only",
            "language_model_used_for_per_review_inference": False,
            "augmentations_of_existing_reviews": 0,
            "labels": "Assigned by construction from the sentiment of the scenario. Manual agreement has not been measured.",
            "reference_file": args.reference.name, "reference_sha256": sha256(args.reference.read_bytes()).hexdigest(),
            "reference_use": "Normalized comparison only. No keywords or examples sampled for generation.",
            "scope": {"product_variants": len(PRODUCTS), "aspects": list(ASPECTS)},
            "checks": checks, "rejected_attempts": dict(rejected), "review_sample_size": len(pilot),
            "dataset_sha256": sha256(dataset.read_bytes()).hexdigest(),
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(args.output)
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
