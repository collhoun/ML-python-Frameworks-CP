"""Упаковка проверенных данных, кода и результатов без кэша моделей и пилотных партий"""

from pathlib import Path
import hashlib
import zipfile
from .generate import ROOT, SOURCE

HERE = Path(__file__).parent.relative_to(Path.cwd())


def bundle(name, files, flat=False):
    destination = ROOT / name
    entries = {}
    for path in files:
        assert path.is_file(), path
        key = path.name if flat else path.as_posix()
        assert key not in entries
        entries[key] = path
    sums = []
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for key, path in sorted(entries.items()):
            z.write(path, key)
            with path.open("rb") as stream:
                sums.append(
                    hashlib.file_digest(stream, "sha256").hexdigest() + "  " + key
                )
        z.writestr("SHA256SUMS", "\n".join(sums) + "\n")
    with zipfile.ZipFile(destination) as z:
        assert z.testzip() is None
        for row in sums:
            digest, key = row.split("  ", 1)
            with z.open(key) as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    with destination.open("rb") as f:
        destination.with_suffix(".zip.sha256").write_text(
            hashlib.file_digest(f, "sha256").hexdigest() + "  " + name + "\n"
        )
    print(destination, len(sums), destination.stat().st_size)


if __name__ == "__main__":
    compact = [
        ROOT / x
        for x in [
            "synthetic_20k.jsonl",
            "real_20k.jsonl",
            "screen_counts.json",
            "similarity.json",
            "dataset.md",
        ]
    ]
    bundle("RuReviews_20000.zip", compact, True)
    files = compact + [
        HERE / "audit.xml",
        *HERE.glob("*.py"),
        *HERE.glob("*.md"),
        *HERE.glob("*.txt"),
        *HERE.glob("analysis/*.png"),
        *HERE.glob("analysis/*.json"),
    ]
    files.extend(
        ROOT / x
        for x in [
            "real_ids.json",
            "semantic.json",
            "projection.npz",
            "transformations.jsonl",
            "audit_A.json",
            "audit_B.json",
            "audit_key.jsonl",
        ]
    )
    files.extend((ROOT / "generation").glob("batch*.json"))
    files.extend(
        p
        for p in (ROOT / "results").iterdir()
        if p.suffix in {".joblib", ".json", ".csv"}
    )
    files.extend(
        SOURCE / x
        for x in [
            "predictions.jsonl",
            "split.csv",
            "ozon_annotated.jsonl",
            "full.jsonl",
            "rureviews_mix.zip",
        ]
    )
    files.extend(
        Path(x)
        for x in [
            "requirements-final-text.txt",
            "reports/final/reviews.json",
            "reports/final/sources.zip",
            "docs/annotation/reviews_with_rating.xml",
            "data/annotation/reviews/independent/extra_blind_A.json",
            "data/annotation/reviews/independent/extra_blind_B.json",
        ]
    )
    files.extend(
        Path("src") / (x + ".py")
        for x in [
            "run_sources",
            "rureviews_data",
            "rureviews_experiment",
            "rureviews_synthetic",
            "rureviews_mix_experiment",
            "rureviews_low_data",
            "rureviews_generators",
            "review_generation",
            "final_reviews",
        ]
    )
    bundle("RuReviews_20000_experiment.zip", files)
